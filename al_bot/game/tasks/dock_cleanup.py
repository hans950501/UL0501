"""船塢滿載自動整理模組：
1. 優先將白色（普通 N）艦船送至船塢篩選「可強化」強化掉；若第一艘強化達上限仍有剩餘素材，自動切第二、第三艘接力強化。
2. 其餘多餘艦船進入退役介面，嚴格套用不退役保護條件（鎖定、彩/金/紫布里、彩/金/紫/藍稀有度、META、等級上限、自訂名稱）與確認彈窗緊急煞車。
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.screen import Screen, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.game.tasks.daily_routine import extract_level_from_text
from al_bot.logger import get_logger
from al_bot.vision.ocr import OCRBox
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.dock_cleanup")

# 船塢 / 退役介面 7 欄卡片（ADB 截圖 1280x720 實測；不是帶視窗外框的錄影座標）
DOCK_GRID_COLS = [162, 327, 491, 656, 820, 985, 1150]
DOCK_CARD_TOPS = [75, 302]  # 卡片上緣；第三列會被退役頁底部按鈕列遮住，不使用
CARD_CENTER_DY = 105
MAX_RETIRE_SELECTION = 10
RETIRE_DIALOG_ROI = (120, 40, 1130, 690)
_DIALOG_OK_ROI = (520, 440, 1130, 700)
_CAPACITY_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclass(frozen=True)
class DockShipInfo:
    """單張船塢/退役艦船卡片的辨識資訊."""

    name: str
    rarity: str  # "rainbow" | "gold" | "purple" | "blue" | "common" | "unknown"
    level: int | None
    is_locked: bool
    cx: int
    cy: int


def classify_card_frame(image: np.ndarray, cx: int, top: int) -> str:
    """
    以卡片上緣邊框的顏色判斷稀有度（實測：金 H25、紫 H124、藍 H100 左右皆為單一色相；白船為灰框；彩船為多色漸層）。
    只看邊框、不看立繪，避免白髮角色被當成白船。回傳 rainbow/gold/purple/blue/common/empty/unknown。
    """
    strip = image[top + 1:top + 6, max(0, cx - 60):cx + 60]
    if strip.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat, val = float(np.median(hsv[:, 1])), float(np.median(hsv[:, 2]))
    if val < 120:
        return "empty"
    hues = hsv[:, 0][hsv[:, 1] > 60].astype(float)
    if len(hues) < 0.3 * len(hsv):
        # 灰框亮度約 184；接近純白的是特殊彩框（如誓約/海上傳奇），不可當成白船
        return "common" if sat <= 45 and 140 <= val <= 225 else "unknown"
    if float(np.std(hues)) > 12:
        return "rainbow"
    hue = float(np.median(hues))
    if 15 <= hue <= 35:
        return "gold"
    if 117 <= hue <= 150:
        return "purple"
    if 90 <= hue < 117:
        return "blue"
    return "unknown"


def read_dock_capacity(boxes: list[OCRBox]) -> int | None:
    """讀取頂部「船塢容量: 307/310」的目前艘數，用來驗證船是否真的少了."""
    hit = find_text(boxes, "船塢容量", (370, 5, 650, 60))
    match = _CAPACITY_RE.search(hit.text) if hit else None
    return int(match.group(1)) if match else None


def read_selected_count(boxes: list[OCRBox]) -> int | None:
    """讀取退役頁底部「已選中: N」."""
    hit = find_text(boxes, "已選中", (90, 645, 620, 705))
    match = re.search(r"(\d+)\s*$", hit.text) if hit else None
    return int(match.group(1)) if match else None


def read_enhance_state(boxes: list[OCRBox]) -> tuple[bool, int]:
    """讀取強化頁四項屬性：回傳 (是否全部已滿, 本次填入素材可增加的點數總和)."""
    exps = [b.norm_text for b in boxes if b.cx >= 1160 and 125 <= b.cy <= 300 and "exp" in b.norm_text]
    gains = [
        int(m.group(1))
        for b in boxes
        if 740 <= b.cx <= 880 and 125 <= b.cy <= 300 and (m := re.search(r"\+\s*(\d+)\s*$", b.text))
    ]
    return len(exps) >= 3 and all("max" in e for e in exps), sum(gains)


def high_rarity_equipment_selected(image: np.ndarray, boxes: list[OCRBox]) -> bool:
    """拆解視窗底部的 SSR / SR 篩選是否被勾選（勾選時文字左側菱形為亮藍白色，未勾選為暗灰）."""
    for b in boxes:
        if b.norm_text not in ("ssr", "sr") or not (560 <= b.cy <= 650 and b.cx <= 560):
            continue
        box = image[max(0, b.cy - 12):b.cy + 12, max(0, b.x1 - 34):max(1, b.x1 - 4)]
        if box.size and float(np.mean(cv2.cvtColor(box, cv2.COLOR_BGR2HSV)[:, :, 2] > 200)) > 0.15:
            return True
    return False


PLAIN_RARITIES = ("common", "blue")
PURPLE_BULIN = "泛用型布里"
_CONFIRM_NAME_ROWS = (309, 552)  # 退役確認視窗兩排卡片的船名高度


def is_purple_bulin(ship: DockShipInfo) -> bool:
    """紫布里；金布里是「試作型布里MKII」、彩布里是「特裝型布里MKIII」，名字不同."""
    return ship.rarity in ("purple", *PLAIN_RARITIES) and text_matches(ship.name or "", (PURPLE_BULIN,))


def confirm_lists_only_bulins(boxes: list[OCRBox], count: int) -> bool:
    """退役確認視窗上的船名是不是剛好 count 個紫布里、沒有別的船."""
    names = [b.text for b in boxes if any(abs(b.cy - y) <= 16 for y in _CONFIRM_NAME_ROWS) and 200 <= b.cx <= 1090]
    return count > 0 and len(names) == count and all(text_matches(n, (PURPLE_BULIN,)) for n in names)


def should_retire_ship(ship: DockShipInfo, keep_rules: dict[str, Any]) -> tuple[bool, str]:
    """
    嚴格判斷單艘艦船是否允許退役（保守原則：命中任一保護條件或資訊不明絕不退役！）：
    回傳 (allow_retire, reason)
    """
    name = ship.name or ""

    # 1. 已鎖定保護
    if keep_rules.get("keep_locked", True) and ship.is_locked:
        return False, "已鎖定艦船保護"

    # 2. 布里專屬保護（彩布里 / 金布里 / 紫布里各自獨立開關）
    if text_matches(name, ("特裝型布里", "MKIII", "MK3", "彩布里")):
        if keep_rules.get("keep_bulin_ur", True):
            return False, "彩布里保護"
    elif text_matches(name, ("試作型布里", "MKII", "MK2", "金布里")):
        if keep_rules.get("keep_bulin_ssr", True):
            return False, "金布里保護"
    elif text_matches(name, ("泛用型布里", "布里")):
        if keep_rules.get("keep_bulin_sr", True):
            return False, "紫布里保護"

    # 3. META 艦船保護
    if keep_rules.get("keep_meta", True) and text_matches(name, ("META",)):
        return False, "META艦船保護"

    # 4. 自訂船名關鍵字保護
    custom_kws = [str(k).strip() for k in (keep_rules.get("keep_keywords") or []) if str(k).strip()]
    if custom_kws and text_matches(name, custom_kws):
        return False, "自訂船名保護"

    # 5. 稀有度保護
    if ship.rarity == "rainbow" and keep_rules.get("keep_rarity_ur", True):
        return False, "彩色(UR)稀有度保護"
    if ship.rarity == "gold" and keep_rules.get("keep_rarity_ssr", True):
        return False, "金色(SSR)稀有度保護"
    if ship.rarity == "purple" and keep_rules.get("keep_rarity_sr", False):
        return False, "紫色(SR)稀有度保護"
    if ship.rarity == "blue" and keep_rules.get("keep_rarity_r", False):
        return False, "藍色(R)稀有度保護"
    if ship.rarity == "unknown":
        return False, "稀有度未知保守略過"

    # 6. 等級保護（預設 Lv.2 以上不退役，僅退 Lv.1 剛撈到的重複船）
    keep_lv = int(keep_rules.get("keep_level_min", 2))
    if keep_lv > 0 and ship.level is not None and ship.level >= keep_lv:
        return False, f"等級Lv.{ship.level}保護"

    return True, "通過所有保護檢查，允許退役"


def should_abort_retire_confirm_dialog(dialog_text: str, keep_rules: dict[str, Any]) -> bool:
    """
    二次確認防呆緊急煞車：
    實機退役確認彈窗直接顯示艦船名稱卡片（如『泛用型布里』）而非僅顯示文字警告；
    若彈窗出現受保護的布里/META/自訂名稱/高稀有度/突破或鎖定警告，立刻中止取消！
    """
    if keep_rules.get("keep_bulin_ur", True) and text_matches(dialog_text, ("特裝型布里", "MKIII", "MK3", "彩布里")):
        return True
    if keep_rules.get("keep_bulin_ssr", True) and text_matches(dialog_text, ("試作型布里", "MKII", "MK2", "金布里")):
        return True
    if keep_rules.get("keep_bulin_sr", True) and text_matches(dialog_text, ("泛用型布里", "紫布里")):
        return True
    if keep_rules.get("keep_meta", True) and text_matches(dialog_text, ("META",)):
        return True
    custom_kws = [str(k).strip() for k in (keep_rules.get("keep_keywords") or []) if str(k).strip()]
    if custom_kws and text_matches(dialog_text, custom_kws):
        return True
    if keep_rules.get("keep_rarity_ur", True) and text_matches(dialog_text, ("海上傳奇", "決戰方案", "UR")):
        return True
    if keep_rules.get("keep_rarity_ssr", True) and text_matches(dialog_text, ("超稀有", "SSR")):
        return True
    if keep_rules.get("keep_rarity_sr", False) and text_matches(dialog_text, ("精銳", "SR")):
        return True
    if text_matches(dialog_text, ("已突破", "已鎖定", "裝備")):
        return True
    return False


class DockCleanupTask(BaseTask):
    """船塢滿載自動整理（白色優先可強化多船接力強化 -> 其餘依保護條件安全退役）."""

    task_id = "dock_cleanup"
    display_name = "整理船塢（強化與退役）"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("dock_cleanup", {})
        enhance_first = bool(cfg.get("enhance_common_first", True))
        max_enhance_ships = max(1, int(cfg.get("max_enhance_ships", 5)))
        do_retire = bool(cfg.get("retire_after_enhance", True))
        max_retire_batches = max(1, int(cfg.get("max_retire_batches", 3)))
        keep_rules: dict[str, Any] = cfg.get("keep_rules", {})

        self._stuck = False
        self._blocked = False
        logger.info(
            "開始執行【整理船塢】：白色優先強化=%s（最多接力 %d 艘）、安全退役=%s",
            enhance_first,
            max_enhance_ships,
            do_retire,
        )

        enhanced_times = 0
        enhanced_ships = 0
        retired_ships = 0

        # 階段一：白色優先去船塢篩選「可強化」強化掉（支援單船上限換下一艘）
        if enhance_first:
            enhanced_ships, enhanced_times = self._enhance_with_common_ships(
                max_ships=max_enhance_ships, keep_rules=keep_rules
            )

        # 階段二：其餘符合條件的多餘艦船安全退役
        if do_retire:
            retired_ships = self._retire_surplus_ships(keep_rules=keep_rules, max_batches=max_retire_batches)

        self.nav.return_to_main()
        summary = f"船塢整理完成：強化 {enhanced_ships} 艘船（共 {enhanced_times} 次）、安全退役 {retired_ships} 艘"
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=not self._stuck,
            summary=summary + ("（流程中有步驟沒完成，見日誌）" if self._stuck else ""),
            actions=enhanced_times + retired_ships,
            details={
                "enhanced_ships": enhanced_ships,
                "enhanced_times": enhanced_times,
                "retired_ships": retired_ships,
            },
        )

    # ------------------------------------------------------------------
    # 階段一：船塢篩選「可強化」多船接力強化白色素材
    # ------------------------------------------------------------------
    def _enhance_with_common_ships(self, *, max_ships: int, keep_rules: dict[str, Any]) -> tuple[int, int]:
        logger.info("【整理船塢-階段1】進入船塢篩選『可強化』，優先消耗白色艦船強化...")
        if not self._open_dock_and_filter_enhanceable():
            logger.warning("無法進入船塢或套用『可強化』篩選，直接進入退役階段")
            return 0, 0

        slots = [(cx, top) for top in DOCK_CARD_TOPS for cx in DOCK_GRID_COLS]
        ships_used = 0
        total_enhances = 0
        dry_streak = 0  # 每艘船缺的屬性不同，這艘沒有合適素材不代表下一艘也沒有
        for idx, (cx, top) in enumerate(slots[:max_ships]):
            img, _, state = self.nav.look()
            if state.screen is not Screen.DOCK:
                logger.warning("不在船塢列表（目前是 %s），結束強化階段", state)
                self._stuck = True
                break
            if classify_card_frame(img, cx, top) == "empty":
                logger.info("可強化的艦船已輪完，強化階段結束")
                break
            opened = self.nav.tap_and_expect(
                (cx, top + CARD_CENTER_DY), {Screen.SHIP_DETAIL}, label=f"選取第{idx + 1}艘可強化船"
            )
            if opened is None:
                self._stuck = True
                break

            times, no_material = self._enhance_current_ship(keep_rules)
            total_enhances += times
            ships_used += 1 if times else 0
            dry_streak = dry_streak + 1 if no_material and not times else 0
            if self._stuck or self._blocked:
                break
            if dry_streak >= 3:
                logger.info("連續 %d 艘都沒有可用素材，強化階段結束", dry_streak)
                break
            if self.nav.tap_and_expect(POS["top_back"], {Screen.DOCK}, label="返回可強化船塢列表") is None:
                self._stuck = True
                break
        return ships_used, total_enhances

    def _enhance_current_ship(self, keep_rules: dict[str, Any]) -> tuple[int, bool]:
        """強化目前這艘船直到屬性全滿或沒素材；回傳 (強化次數, 這艘船是否已沒有合適素材)."""
        img, boxes, _ = self.nav.look()
        tab = find_text(boxes, "強化", (0, 100, 110, 620))
        if tab is None:
            logger.info("這艘船沒有強化頁籤，換下一艘")
            return 0, False
        self.device.tap(tab.cx, tab.cy, label="切換強化分頁")
        self.device.sleep(1.2)

        times = 0
        for _ in range(8):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.SHIP_DETAIL:
                if self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(0.8)
                    continue
                logger.warning("強化時跑到非預期畫面：%s", state)
                self._stuck = True
                break
            maxed, _ = read_enhance_state(boxes)
            if maxed:
                logger.info("這艘船屬性已全滿，換下一艘")
                break
            fill = find_text(boxes, "推薦", (930, 590, 1110, 660))
            if fill is None:
                logger.info("找不到『推薦』按鈕，換下一艘")
                break
            self.device.tap(fill.cx, fill.cy, label="強化推薦填入")
            self.device.sleep(0.9)

            _, boxes, state = self.nav.look()
            _, gain = read_enhance_state(boxes)
            if state.screen is Screen.SHIP_DETAIL and gain <= 0:
                logger.info("這艘船按推薦後沒有合適素材（屬性增加 0），換下一艘")
                return times, True
            do_enh = find_text(boxes, "強化", (1110, 590, 1270, 660))
            if do_enh is None:
                break
            self.device.tap(do_enh.cx, do_enh.cy, label=f"執行艦船強化(+{gain})")
            self.device.sleep(1.2)
            outcome = self._settle_dialogs({Screen.SHIP_DETAIL}, keep_rules=keep_rules, what="強化")
            if outcome == "blocked":
                self._blocked = True
                break
            if outcome == "stuck":
                self._stuck = True
                break
            _, boxes, _ = self.nav.look()
            if outcome == "nothing" and read_enhance_state(boxes)[1] == gain:
                logger.warning("按下強化後素材仍在原位，這次強化沒有生效")
                self._stuck = True
                break
            times += 1
            logger.info("第 %d 次強化完成（屬性 +%d）", times, gain)
        return times, False

    # ------------------------------------------------------------------
    # 強化 / 退役共用：把後續一連串視窗處理完
    # ------------------------------------------------------------------
    def _settle_dialogs(
        self,
        home: set[Screen],
        *,
        keep_rules: dict[str, Any],
        what: str,
        max_steps: int = 16,
        bulins: int = 0,
    ) -> str:
        """
        依畫面處理「確認 -> 拆解裝備選擇 -> 將獲得材料 -> 獲得道具」，直到回到 home 畫面。
        回傳 done（有處理視窗且已回原頁）、nothing（沒有跳任何視窗）、blocked（煞車取消）、stuck（卡住）。
        bulins：這批全是紫布里時的艘數；確認視窗核對無誤後，才放行遊戲的「精銳以上」警告。
        """
        bulins_verified = False
        handled = 0
        home_seen = 0
        taps_on_same = 0
        last: Screen | None = None
        for _ in range(max_steps):
            img, boxes, state = self.nav.look()
            danger = detect_dialog_gem_danger(img, boxes, self.vision)
            if danger is not None:
                logger.error("%s視窗觸發零鑽石防護（%s），取消", what, danger)
                self.nav.cancel_dialog(img, boxes)
                self.device.sleep(1.0)
                return "blocked"

            if state.screen in home:
                home_seen += 1
                if handled or home_seen >= 2:
                    return "done" if handled else "nothing"
                self.device.sleep(0.8)
                continue

            if not state.is_dialog:
                if not self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(0.8)
                continue

            taps_on_same = taps_on_same + 1 if state.screen is last else 1
            last = state.screen
            if taps_on_same > 3:
                logger.error("%s：在「%s」點了 3 次都沒反應", what, state)
                self.nav.save_debug_screenshot("dock_dialog_stuck", img)
                return "stuck"

            if state.screen is Screen.REWARD:
                self.device.tap(*POS["safe_blank"], label="關閉獲得道具")
                handled += 1
                self.device.sleep(1.0)
                continue

            if state.screen in (Screen.RETIRE_CONFIRM, Screen.DIALOG):
                dx1, dy1, dx2, dy2 = RETIRE_DIALOG_ROI
                text = " ".join(b.text for b in boxes if dx1 <= b.cx <= dx2 and dy1 <= b.cy <= dy2)
                if state.screen is Screen.RETIRE_CONFIRM and bulins:
                    bulins_verified = confirm_lists_only_bulins(boxes, bulins)
                    if not bulins_verified:
                        logger.error("確認視窗上不是剛好 %d 艘紫布里（%s），取消", bulins, text[:50])
                        self.nav.cancel_dialog(img, boxes)
                        self.device.sleep(1.0)
                        return "blocked"
                warnings = [k for k in KW["retire_warn_high_rarity"] if not (bulins_verified and k == "精銳")]
                risky = state.screen is Screen.DIALOG and text_matches(text, warnings)
                if risky or should_abort_retire_confirm_dialog(text, keep_rules):
                    logger.error("%s確認視窗含受保護內容（%s），取消", what, text[:50])
                    self.nav.cancel_dialog(img, boxes)
                    self.device.sleep(1.0)
                    return "blocked"
            elif state.screen is Screen.DISMANTLE_SELECT and high_rarity_equipment_selected(img, boxes):
                logger.warning("拆解視窗勾選了 SSR/SR 裝備，取消拆解（裝備會放進倉庫）")
                self.nav.cancel_dialog(img, boxes)
                handled += 1
                self.device.sleep(1.0)
                continue

            ok = find_text(boxes, KW["confirm"], _DIALOG_OK_ROI)
            if ok is None:
                self.device.sleep(0.8)
                continue
            self.device.tap(ok.cx, ok.cy, label=f"{what}-{state.screen.value}-確定")
            handled += 1
            self.device.sleep(1.2)

        self.nav.save_debug_screenshot("dock_settle_timeout")
        return "stuck"

    def _open_dock_and_filter_enhanceable(self) -> bool:
        if not self.nav.return_to_main():
            return False
        dock = self.nav.find_and_tap(
            template_name="btn_main_dock",
            keywords=KW["dock_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_dock"],
            timeout=5.0,
            label="進入船塢",
        )
        if dock is None:
            return False
        self.device.sleep(1.8)
        dock_img = self.nav.capture()
        dock_boxes = self.vision.ocr.scan(dock_img)
        if self.nav.is_main_page(dock_img, dock_boxes):
            logger.warning("點擊船塢後仍停留在母港，中止篩選")
            return False

        # 點擊右上「篩選」按鈕（實測座標 1127, 30）
        flt = self.nav.find_and_tap(
            template_name="btn_dock_filter",
            keywords=KW["dock_filter"],
            roi=(1020, 0, 1215, 75),
            fallback_pos=POS["dock_filter_btn"],
            timeout=4.0,
            label="開啟船塢篩選",
        )
        if flt is None:
            return False
        self.device.sleep(1.2)

        # 先點附加索引「無限制」清除可能殘留的舊條件，再穩定點選「可強化」（731, 519）
        none_opt = self.vision.ocr.find_first(self.nav.capture(), ("無限制",), roi=(200, 485, 380, 560))
        if none_opt:
            self.device.tap(none_opt.cx, none_opt.cy, label="重置附加索引為無限制")
            self.device.sleep(0.45)

        enh_opt = self.nav.find_and_tap(
            keywords=KW["dock_can_enhance"],
            roi=(200, 460, 1240, 610),
            fallback_pos=POS["dock_filter_enh"],
            timeout=3.5,
            label="勾選可強化篩選",
        )
        if enh_opt is None:
            self.device.tap(*POS["safe_blank"], label="關閉篩選")
            return False
        self.device.sleep(0.6)

        self.nav.find_and_tap(
            keywords=KW["confirm"],
            roi=(650, 620, 960, 715),
            fallback_pos=POS["dock_filter_ok"],
            timeout=3.5,
            label="套用可強化篩選",
        )
        self.device.sleep(1.5)
        return True

    # ------------------------------------------------------------------
    # 階段二：依保護條件安全退役多餘艦船
    # ------------------------------------------------------------------
    def _retire_surplus_ships(self, *, keep_rules: dict[str, Any], max_batches: int = 3) -> int:
        logger.info("【整理船塢-階段2】進入退役介面，依不退役保護條件安全清理多餘艦船...")
        if not self._enter_retire_page():
            logger.warning("無法進入建造/退役介面")
            return 0

        total_retired = 0
        for batch_idx in range(max_batches):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.RETIRE_SELECT:
                if self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(0.9)
                    continue
                logger.warning("不在退役選船頁（目前是 %s），結束退役", state)
                self._stuck = True
                break
            before = read_dock_capacity(boxes)

            # 實測：遊戲內建「一鍵退役」不會自動選取布里，因此一律逐張依保護條件手動選取
            plain: list[tuple[int, int, DockShipInfo]] = []
            bulins: list[tuple[int, int, DockShipInfo]] = []
            for top in DOCK_CARD_TOPS:
                for cx in DOCK_GRID_COLS:
                    ship = self._read_card(img, boxes, cx, top, need_level=int(keep_rules.get("keep_level_min", 2)) > 0)
                    if ship is None:
                        continue
                    allow, reason = should_retire_ship(ship, keep_rules)
                    if allow and is_purple_bulin(ship):
                        bulins.append((cx, top + CARD_CENTER_DY, ship))
                    elif allow and ship.rarity in PLAIN_RARITIES:
                        plain.append((cx, top + CARD_CENTER_DY, ship))
                    else:
                        reason = "紫色以上只退役紫布里" if allow else reason
                        logger.info("保留（%s）：%s", reason, ship.name or "（船名讀不到）")

            # 紫布里會多跳「精銳以上」警告，單獨一批才能確認警告說的只有它們
            batch = (plain or bulins)[:MAX_RETIRE_SELECTION]
            if not batch:
                logger.info("目前頁面已無符合安全退役條件的艦船，退役階段結束")
                break
            for cx, cy, ship in batch:
                logger.info("勾選退役（品質=%s，等級=%s）：%s", ship.rarity, ship.level, ship.name)
                self.device.tap(cx, cy, label="勾選安全退役艦船")
                self.device.sleep(0.35)

            shown, outcome = self._submit_retire_batch(batch_idx, len(batch), keep_rules, bulins_only=not plain)
            if outcome == "mismatch":
                self._stuck = True
                break
            if outcome == "blocked":
                logger.warning("觸發退役安全煞車，已取消本批退役並中止後續退役")
                break
            _, boxes, state = self.nav.look()
            after = read_dock_capacity(boxes)
            freed = before - after if before is not None and after is not None else (shown if outcome == "done" else 0)
            total_retired += max(0, freed)
            if outcome != "done" or freed <= 0:
                logger.error("第 %d 批退役沒有完成（視窗結果=%s，船塢 %s -> %s）", batch_idx + 1, outcome, before, after)
                self._stuck = True
                break
            logger.info("第 %d 批退役完成：%d 艘（船塢 %s -> %s）", batch_idx + 1, freed, before, after)

        return total_retired

    def _submit_retire_batch(
        self, batch_idx: int, expected: int, keep_rules: dict[str, Any], *, bulins_only: bool = False
    ) -> tuple[int, str]:
        """核對「已選中」數量後按確定；回傳 (選中數, 結果)，數量不對或找不到按鈕時結果是 mismatch、什麼都不按."""
        self.device.sleep(0.5)
        _, boxes, _ = self.nav.look()
        shown = read_selected_count(boxes)
        if shown is None or not (expected if bulins_only else 1) <= shown <= expected:
            logger.warning("畫面顯示已選中 %s 艘，與預期 %d 艘不符，放棄本批", shown, expected)
            return shown or 0, "mismatch"
        submit = find_text(boxes, "確定", (1060, 640, 1250, 700))
        if submit is None:
            return shown, "mismatch"
        self.device.tap(submit.cx, submit.cy, label=f"提交第{batch_idx + 1}批退役")
        self.device.sleep(1.3)
        return shown, self._settle_dialogs(
            {Screen.RETIRE_SELECT}, keep_rules=keep_rules, what="退役", bulins=expected if bulins_only else 0
        )

    def _read_card(
        self, img: np.ndarray, boxes: list[OCRBox], cx: int, top: int, *, need_level: bool
    ) -> DockShipInfo | None:
        """讀取一張卡片；空格回傳 None。船名或（需要時）等級讀不到時標成 unknown 以保守保留."""
        rarity = classify_card_frame(img, cx, top)
        if rarity == "empty":
            return None
        card = [b for b in boxes if abs(b.cx - cx) <= 80 and top <= b.cy <= top + 205]
        name_box = next((b for b in card if abs(b.cy - (top + 175)) <= 14), None)
        name = name_box.text if name_box else self._read_strip(img, (cx - 72, top + 160, cx + 72, top + 190))
        level: int | None = None
        if need_level and name:
            level = extract_level_from_text(self._read_strip(img, (cx + 2, top + 3, cx + 72, top + 30)))
        if not name or (need_level and level is None):
            rarity = "unknown"
        locked = self._detect_card_locked(img, cx - 74, top, cx + 74, top + 205)
        return DockShipInfo(name=name, rarity=rarity, level=level, is_locked=locked, cx=cx, cy=top + CARD_CENTER_DY)

    def _read_strip(self, img: np.ndarray, roi: tuple[int, int, int, int]) -> str:
        """放大小字區塊再辨識（卡片上的等級與船名在整頁 OCR 時常漏讀）."""
        x1, y1, x2, y2 = roi
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            return ""
        big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        big = cv2.copyMakeBorder(big, 40, 40, 60, 60, cv2.BORDER_REPLICATE)
        return " ".join(b.text for b in self.vision.ocr.scan(big, min_confidence=0.5)).strip()

    def _enter_retire_page(self) -> bool:
        if not self.nav.return_to_main():
            return False
        build = self.nav.find_and_tap(
            template_name="btn_main_build",
            keywords=KW["build_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_build"],
            timeout=5.0,
            label="進入建造介面",
        )
        if build is None:
            return False
        self.device.sleep(1.8)
        b_img = self.nav.capture()
        b_boxes = self.vision.ocr.scan(b_img)
        if self.nav.is_main_page(b_img, b_boxes):
            logger.warning("點擊建造後仍停留在母港，中止退役")
            return False

        retire_tab = self.nav.find_and_tap(
            template_name="btn_retire_tab",
            keywords=KW["retire_tab"],
            roi=(0, 380, 160, 580),
            fallback_pos=POS["build_retire_tab"],
            timeout=4.5,
            label="切換退役頁籤",
        )
        self.device.sleep(1.6)
        return retire_tab is not None

    def _detect_card_locked(self, img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
        """
        保守偵測卡片右上/左上角是否顯示金色鎖頭圖示（若開啟鎖定保護）。
        註：遊戲本身的退役介面預設已會灰顯/隱藏鎖定艦船，此為雙重額外防護。
        """
        # 若使用者有採樣自訂鎖頭範本 btn_ship_lock，優先比對
        if self.vision.match_template(img, "btn_ship_lock", roi=(x1, y1, x2, y2), threshold=0.78) is not None:
            return True
        return False
