"""船塢滿載自動整理模組：
1. 優先將白色（普通 N）艦船送至船塢篩選「可強化」強化掉；若第一艘強化達上限仍有剩餘素材，自動切第二、第三艘接力強化。
2. 其餘多餘艦船進入退役介面，嚴格套用不退役保護條件（鎖定、彩/金/紫布里、彩/金/紫/藍稀有度、META、等級上限、自訂名稱）與確認彈窗緊急煞車。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.game.tasks.daily_routine import extract_level_from_text
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.dock_cleanup")

# 退役介面實測標準 7 欄 × 2 列艦船卡片格位中心與區塊（1280x720 邏輯座標，20261221_1022 實機影片校準）
DOCK_GRID_COLS = [160, 320, 482, 642, 801, 962, 1122]
DOCK_GRID_ROWS = [198, 448]
CARD_HALF_W = 74
CARD_HALF_H = 100
RETIRE_DIALOG_ROI = (160, 75, 1100, 690)
RETIRE_DIALOG_BUTTONS_ROI = (660, 595, 1085, 700)


@dataclass(frozen=True)
class DockShipInfo:
    """單張船塢/退役艦船卡片的辨識資訊."""

    name: str
    rarity: str  # "rainbow" | "gold" | "purple" | "blue" | "common" | "unknown"
    level: int | None
    is_locked: bool
    cx: int
    cy: int


def classify_dock_card_rarity(vision, image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> str:
    """
    辨識船塢卡片稀有度框色：
    回傳 "rainbow"（彩） | "gold"（金） | "purple"（紫） | "blue"（藍） | "common"（白/灰） | "unknown"
    """
    color = vision.classify_rarity_color(image, (x1, y1, x2, y2))
    if color in ("rainbow", "gold", "purple", "blue"):
        return color

    # 檢查是否為白/灰普通船（低飽和度、高亮度灰白背景）
    h, w = image.shape[:2]
    xa, xb = max(0, min(w - 1, x1)), max(0, min(w, x2))
    ya, yb = max(0, min(h - 1, y1)), max(0, min(h, y2))
    crop = image[ya:yb, xa:xb]
    if crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 白色/淺灰框：飽和度低（<= 45）且明度中高（>= 135）
    gray_white = cv2.inRange(hsv, np.array([0, 0, 135]), np.array([179, 45, 255]))
    ratio = cv2.countNonZero(gray_white) / max(1, crop.shape[0] * crop.shape[1])
    if ratio >= 0.22:
        return "common"
    return "unknown"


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
            enhanced_ships, enhanced_times = self._enhance_with_common_ships(max_ships=max_enhance_ships)

        # 階段二：其餘符合條件的多餘艦船安全退役
        if do_retire:
            retired_ships = self._retire_surplus_ships(keep_rules=keep_rules, max_batches=max_retire_batches)

        self.nav.return_to_main()
        summary = f"船塢整理完成：強化 {enhanced_ships} 艘船（共 {enhanced_times} 次）、安全退役 {retired_ships} 艘"
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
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
    def _enhance_with_common_ships(self, *, max_ships: int = 5) -> tuple[int, int]:
        logger.info("【整理船塢-階段1】進入船塢篩選『可強化』，優先消耗白色艦船強化...")
        if not self._open_dock_and_filter_enhanceable():
            logger.warning("無法進入船塢或套用『可強化』篩選，直接進入退役階段")
            return 0, 0

        ships_used = 0
        total_enhances = 0
        materials_exhausted = False

        for ship_slot_idx in range(min(max_ships, len(DOCK_GRID_COLS))):
            if materials_exhausted:
                break

            # 選取第 ship_slot_idx 艘可強化艦船（從左至右依序接力，避免卡在已達上限的第 1 艘）
            cx = DOCK_GRID_COLS[ship_slot_idx]
            cy = DOCK_GRID_ROWS[0]
            logger.info("選擇第 %d 艘『可強化』艦船（%d, %d）進入強化", ship_slot_idx + 1, cx, cy)
            self.device.tap(cx, cy, label=f"選取第{ship_slot_idx + 1}艘可強化船")
            self.device.sleep(1.8)

            # 切至左側「強化」頁籤
            enh_tab = self.nav.find_and_tap(
                template_name="btn_dock_enhance_tab",
                keywords=KW["dock_enhance_tab"],
                roi=(0, 120, 260, 620),
                timeout=4.0,
                label="切換強化分頁",
            )
            if enh_tab is None:
                logger.info("此格無可強化艦船，結束強化階段")
                self.device.tap(*POS["top_back"], label="返回船塢")
                self.device.sleep(1.2)
                break
            self.device.sleep(1.2)

            ship_enh_count = 0
            for _ in range(8):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                if self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(0.8)
                    continue

                # 檢查這艘船是否已達強化上限
                if self.vision.ocr.find_first(img, KW["dock_enhance_maxed"], boxes=boxes) is not None:
                    logger.info("第 %d 艘艦船已達強化上限，準備自動換下一艘繼續強化！", ship_slot_idx + 1)
                    break

                # 點擊「推薦 (ADVICE)」（自動優先填入白色普通艦船素材，實測 986, 631）
                fill_btn = self.vision.find_button(
                    img,
                    template_name="btn_dock_enhance_fill",
                    keywords=KW["dock_enhance_fill"],
                    roi=(860, 560, 1080, 710),
                    ocr_boxes=boxes,
                )
                if fill_btn is None:
                    logger.info("未找到『推薦』按鈕，可能已達強化上限，切換下一艘")
                    break

                self.device.tap(fill_btn.cx, fill_btn.cy, label="強化推薦填入")
                self.device.sleep(1.0)

                # 檢查點擊推薦後的回饋（是否完全沒有素材，或這艘船已滿上限）
                chk_img = self.nav.capture()
                chk_boxes = self.vision.ocr.scan(chk_img)
                if self.vision.ocr.find_first(chk_img, KW["dock_no_material"], boxes=chk_boxes) is not None:
                    logger.info("已無剩餘可強化的白色艦船素材，強化階段完成！")
                    materials_exhausted = True
                    break
                if self.vision.ocr.find_first(chk_img, KW["dock_enhance_maxed"], boxes=chk_boxes) is not None:
                    logger.info("第 %d 艘艦船屬性已滿上限，自動切換下一艘強化！", ship_slot_idx + 1)
                    break

                # 點擊右下「強化 (ENHANCE)」按鈕執行強化（實測 1148, 631）
                do_enh = self.nav.find_and_tap(
                    keywords=KW["dock_enhance_confirm"],
                    roi=(1050, 550, 1265, 710),
                    timeout=3.0,
                    label="執行艦船強化",
                )
                if do_enh is None:
                    break
                self.device.sleep(1.1)

                # 若跳出強化二次確認（例如含較高稀有度素材或鑽石警示時立即取消）
                dlg = self.nav.capture()
                dlg_full_boxes = self.vision.ocr.scan(dlg)
                danger = detect_dialog_gem_danger(dlg, dlg_full_boxes, self.vision)
                if danger is not None:
                    logger.warning("強化確認彈窗觸發零鑽石防護（%s），立即取消！", danger)
                    cancel = self.vision.ocr.find_first(
                        dlg, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=dlg_full_boxes
                    )
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消危險強化彈窗")
                    materials_exhausted = True
                    break
                dlg_boxes = [b for b in dlg_full_boxes if 240 <= b.cx <= 1040 and 140 <= b.cy <= 600]
                if self.vision.ocr.find_first(dlg, KW["retire_warn_high_rarity"], boxes=dlg_boxes) is not None:
                    logger.warning("強化確認彈窗偵測到高稀有度素材提示，安全取消並結束強化！")
                    cancel = self.vision.ocr.find_first(
                        dlg, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=dlg_full_boxes
                    )
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消高稀有強化")
                    materials_exhausted = True
                    break

                conf = self.vision.ocr.find_first(
                    dlg, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=dlg_full_boxes
                )
                if conf:
                    self.device.tap(conf.cx, conf.cy, label="確認強化")
                    self.device.sleep(1.1)

                # 點掉屬性提升結算提示
                self.device.tap(*POS["safe_blank"], label="關閉強化結果")
                self.device.sleep(0.8)
                ship_enh_count += 1
                total_enhances += 1

            if ship_enh_count > 0:
                ships_used += 1

            # 返回「可強化」船塢列表，準備換下一艘船接力強化
            self.device.tap(*POS["top_back"], label="返回可強化船塢列表")
            self.device.sleep(1.5)

        return ships_used, total_enhances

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
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(60, 70, 1245, 620))
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.9)
                continue

            # 實測：遊戲內建「一鍵退役」不會自動選取布里，因此一律採逐格手動選取：
            # - 開啟布里保護時安全跳過
            # - 關閉對應布里保護時可正確手動勾選退役
            selected = 0
            for cy in DOCK_GRID_ROWS:
                for cx in DOCK_GRID_COLS:
                    if selected >= 10:
                        break
                    x1, y1 = max(0, cx - CARD_HALF_W), max(0, cy - CARD_HALF_H)
                    x2, y2 = min(1280, cx + CARD_HALF_W), min(720, cy + CARD_HALF_H)

                    card_boxes = [b for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]
                    if not card_boxes:
                        continue

                    card_text = " ".join(b.text for b in card_boxes)
                    if text_matches(card_text, ("已選中",)):
                        selected += 1
                        continue
                    lv = extract_level_from_text(card_text)
                    rarity = classify_dock_card_rarity(self.vision, img, x1, y1, x2, y1 + 48)
                    is_locked = self._detect_card_locked(img, x1, y1, x2, y2)

                    ship = DockShipInfo(
                        name=card_text,
                        rarity=rarity,
                        level=lv,
                        is_locked=is_locked,
                        cx=cx,
                        cy=cy,
                    )
                    allow, reason = should_retire_ship(ship, keep_rules)
                    if not allow:
                        logger.debug("保留艦船（%s）：%s", reason, card_text[:24])
                        continue

                    logger.info("手動勾選退役（品質=%s，等級=%s）：%s", rarity, lv, card_text[:24])
                    self.device.tap(cx, cy, label="勾選安全退役艦船")
                    self.device.sleep(0.35)
                    selected += 1

            if selected == 0:
                logger.info("目前頁面已無符合安全退役條件的艦船，退役階段結束")
                break

            # 點擊右下「確定」(1130, 672)，避開「一鍵退役」(724, 673) 與「取消」(919, 673)
            go_retire = self.nav.find_and_tap(
                keywords=KW["retire_confirm"],
                roi=(1020, 620, 1255, 715),
                timeout=3.5,
                label=f"提交第{batch_idx + 1}批退役",
            )
            if go_retire is None:
                break
            self.device.sleep(1.3)

            # 緊急煞車檢查：掃描確認彈窗，確保不會誤退高稀有度/鎖定船
            if self._confirm_retire_with_safety_brake(keep_rules):
                total_retired += selected
                logger.info("第 %d 批已安全退役 %d 艘艦船", batch_idx + 1, selected)
            else:
                logger.warning("觸發退役安全煞車，已取消本批退役並中止後續退役")
                break

        return total_retired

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

    def _confirm_retire_with_safety_brake(self, keep_rules: dict[str, Any]) -> bool:
        """處理退役確認視窗與獲得物資視窗（實測按鈕位於 y=648），偵測到違規受保護艦船或鑽石警示時立刻取消."""
        for _ in range(4):
            img = self.nav.capture()
            full_boxes = self.vision.ocr.scan(img)
            danger = detect_dialog_gem_danger(img, full_boxes, self.vision)
            if danger is not None:
                logger.error("退役確認彈窗觸發零鑽石防護（%s），立即取消！", danger)
                cancel = self.vision.ocr.find_first(
                    img, KW["cancel"], roi=RETIRE_DIALOG_BUTTONS_ROI, boxes=full_boxes
                )
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="取消危險退役彈窗")
                else:
                    self.device.tap(*POS["safe_blank"], label="取消退役")
                self.device.sleep(1.0)
                return False

            dx1, dy1, dx2, dy2 = RETIRE_DIALOG_ROI
            boxes = [b for b in full_boxes if dx1 <= b.cx <= dx2 and dy1 <= b.cy <= dy2]
            dialog_text = " ".join(b.text for b in boxes)

            if should_abort_retire_confirm_dialog(dialog_text, keep_rules):
                logger.error("退役彈窗出現受保護艦船警告（%s），立即按取消煞車！", dialog_text[:50])
                cancel = self.vision.ocr.find_first(
                    img, KW["cancel"], roi=RETIRE_DIALOG_BUTTONS_ROI, boxes=full_boxes
                )
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="緊急取消退役")
                else:
                    self.device.tap(*POS["safe_blank"], label="取消退役")
                self.device.sleep(1.0)
                return False

            conf = self.vision.ocr.find_first(
                img, KW["confirm"], roi=RETIRE_DIALOG_BUTTONS_ROI, boxes=full_boxes
            )
            if conf is not None:
                self.device.tap(conf.cx, conf.cy, label="確認安全退役")
                self.device.sleep(1.2)
                continue

            if self.nav.handle_common_popups(img, full_boxes):
                self.device.sleep(0.9)
                continue
            break

        self.device.tap(*POS["safe_blank"], label="關閉退役物資獎勵")
        self.device.sleep(0.8)
        return True
