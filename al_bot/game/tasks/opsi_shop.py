"""大世界四港自動掃貨模組（裝備強化 +13 與裝備研發素材專精）：
- 支援自訂勾選與上下拖曳排序購買清單，並內建「系統推薦（老萌新裝備強化＆研發專精）」預設方案
- 自動巡航大世界四大藍色港口（紐約港、利物浦、直布羅陀、聖彼得堡），依優先順序掃貨裝備研發素材與 T4 金菜
- 嚴格避開鑽石商品、已售罄項目，並在代幣不足時安全取消，絕不卡死
"""

from __future__ import annotations

import re
import time
from typing import Any

from al_bot.config import DEFAULT_OPSI_SHOP_ORDER, OPSI_SHOP_RECOMMENDED_ENABLED
from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.opsi_shop")

# 大世界四大藍色港口名稱與作戰總覽上的區域關鍵字
FOUR_BLUE_PORTS: list[str] = ["紐約港", "利物浦", "直布羅陀", "聖彼得堡"]

# 港口商店（PORT STORE）左側四港切換分頁實測座標（1280x720）
PORT_STORE_TABS: list[tuple[str, str, tuple[int, int]]] = [
    ("紐約港", "紐約", (158, 305)),
    ("利物浦", "利物浦", (158, 389)),
    ("直布羅陀", "直布羅陀", (160, 472)),
    ("聖彼得堡", "聖彼得堡", (158, 556)),
]
OPSI_PORT_SUPPLY_BTN = (915, 660)

# 各商品 ID 對應繁中服 OCR 精準匹配規則（群組內為 AND，tuple 內為 OR）
OPSI_SHOP_PATTERNS: dict[str, tuple[tuple[str, ...], ...]] = {
    "ur_design_plan": (("彩", "特種", "UR", "海上傳奇"), ("設計圖", "圖紙", "藍圖")),
    "ssr_design_plan": (("設計圖", "裝備設計圖", "研發設計圖", "藍圖"),),
    "t4_general": (("通用",), ("T4", "金")),
    "t4_main_gun": (("主砲", "主炮", "艦砲", "艦炮"), ("T4", "金")),
    "t4_torpedo": (("魚雷",), ("T4", "金")),
    "t4_aa_gun": (("防空",), ("T4", "金")),
    "t4_aircraft": (("艦載機", "艦載", "航空"), ("T4", "金")),
    "t3_parts": (("強化部件", "部件"), ("T3", "紫")),
    "gear_lab_gold_mat": (
        (
            "軍用電子",
            "超導",
            "實驗合金",
            "高能",
            "耐壓",
            "精密",
            "研發材料",
            "裝備研發",
            "特種合金",
            "高級電子",
            "火控",
            "金屬",
        ),
    ),
    "gear_lab_purple_mat": (("電子元件", "合金", "火藥", "鋼", "研發箱", "素材", "材料"),),
    "abyssal_logger": (("深淵",),),
    "obscure_logger": (("隱秘", "座標記錄儀", "記錄儀"),),
    "ap_box": (("行動力", "EN", "作戰補給箱"),),
    "tuning_sample": (("適性", "樣本", "效能樣本", "資訊記錄儀", "信息記錄儀"),),
    "ssr_cat_box": (("指揮喵", "喵箱"),),
    "meta_crystal": (("META", "結晶", "餘燼", "信標"),),
    "repair_kit": (("維修箱", "修理箱"),),
    "coin_clear_all": (("箱", "部件", "材料", "樣本", "幣", "圖"),),
}


def is_opsi_item_sold_out(item_text: str) -> bool:
    """判定藍港商店商品是否已售罄（含『已售罄』與『可兌換次數 0/N』）."""
    if not item_text:
        return True
    if text_matches(item_text, ("已售罄", "售罄", "售完", "已購買", "鑽石", "儲值")):
        return True
    return re.search(r"(?:^|\D)0\s*/\s*[1-9]", item_text) is not None


def classify_opsi_shop_item(item_text: str) -> str | None:
    """將港口商店卡片文字對應至標準掃貨項目 ID."""
    if is_opsi_item_sold_out(item_text):
        return None
    # 依精準度高到低依序判斷（先彩設計圖 / 細分 T4 部位，再一般設計圖 / 研發材料）
    ordered_ids = [
        "ur_design_plan",
        "t4_general",
        "t4_aircraft",
        "t4_main_gun",
        "t4_torpedo",
        "t4_aa_gun",
        "abyssal_logger",
        "obscure_logger",
        "ap_box",
        "tuning_sample",
        "ssr_cat_box",
        "meta_crystal",
        "repair_kit",
        "gear_lab_gold_mat",
        "ssr_design_plan",
        "t3_parts",
        "gear_lab_purple_mat",
        "coin_clear_all",
    ]
    for item_id in ordered_ids:
        groups = OPSI_SHOP_PATTERNS[item_id]
        if all(text_matches(item_text, grp) for grp in groups):
            return item_id
    return None


def score_opsi_shop_item(item_text: str, shop_cfg: dict[str, Any]) -> tuple[int, str]:
    """
    依玩家自訂（或系統推薦）的掃貨清單計算商品分數。
    回傳 (score, matched_id_or_custom)：score > 0 代表應該購買，分數越高越優先！
    """
    if is_opsi_item_sold_out(item_text):
        return 0, ""

    # 1. 玩家額外手填的自訂關鍵字最優先
    custom_kws = [str(k).strip() for k in (shop_cfg.get("custom_buy_keywords") or []) if str(k).strip()]
    if custom_kws and text_matches(item_text, custom_kws):
        return 12000, "custom_keyword"

    # 2. 標準裝備研發與強化掃貨清單（依 priority_order 順序 + enabled_items 勾選）
    order: list[str] = list(shop_cfg.get("priority_order") or DEFAULT_OPSI_SHOP_ORDER)
    enabled_set: set[str] = set(shop_cfg.get("enabled_items") if shop_cfg.get("enabled_items") is not None else OPSI_SHOP_RECOMMENDED_ENABLED)

    item_id = classify_opsi_shop_item(item_text)
    if item_id is None or item_id not in enabled_set:
        return 0, ""

    rank = order.index(item_id) if item_id in order else len(order)
    return 10000 - rank * 200, item_id


class OpsiShopTask(BaseTask):
    """大世界四港自動掃貨（專攻裝備強化 +13 金菜與裝備研發素材）."""

    task_id = "opsi_shop"
    display_name = "大世界裝備研發掃貨"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("opsi_shop", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過大世界掃貨")

        enabled_items = cfg.get("enabled_items")
        custom_kws = cfg.get("custom_buy_keywords") or []
        if enabled_items is not None and len(enabled_items) == 0 and len(custom_kws) == 0:
            return TaskResult(self.display_name, True, "未勾選任何掃貨項目，略過大世界掃貨")

        logger.info(
            "開始執行【大世界裝備研發掃貨】（已啟用 %d 類裝備強化/研發項目，四港巡航=%s）",
            len(enabled_items) if enabled_items is not None else len(OPSI_SHOP_RECOMMENDED_ENABLED),
            bool(cfg.get("visit_all_four_ports", True)),
        )

        if not self._enter_opsi():
            return TaskResult(self.display_name, False, "無法進入大型作戰介面")

        max_per_port = max(1, int(cfg.get("max_purchases_per_port", 16)))
        visit_all = bool(cfg.get("visit_all_four_ports", True))

        total_bought = 0
        ports_visited: list[str] = []

        # 1. 若目前已經在某個藍港海域（右下有『進入港口』），直接先掃這個港口
        cur_port = self._detect_current_port_name()
        if cur_port:
            bought = self._shop_at_current_port(cur_port, cfg, max_per_port)
            total_bought += bought
            ports_visited.append(cur_port)

        # 2. 若開啟四港巡航，透過『作戰總覽』依序前往其餘藍港掃光裝備研發素材
        if visit_all:
            for port_name in FOUR_BLUE_PORTS:
                if port_name in ports_visited:
                    continue
                if self._travel_to_port(port_name):
                    bought = self._shop_at_current_port(port_name, cfg, max_per_port)
                    total_bought += bought
                    ports_visited.append(port_name)

        self.nav.return_to_main()
        summary = (
            f"大世界裝備研發掃貨完成：巡訪 {len(ports_visited)} 個港口（{'、'.join(ports_visited) or '無'}），"
            f"共採購 {total_bought} 項素材"
        )
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=total_bought,
            details={"ports_visited": ports_visited, "total_bought": total_bought},
        )

    def _enter_opsi(self) -> bool:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self._is_in_opsi_hud(img, boxes):
            return True
        if not self.nav.open_battle_menu():
            return False
        hit = self.nav.find_and_tap(
            template_name="btn_battle_opsi",
            keywords=KW["opsi_entry"],
            fallback_pos=POS["battle_opsi"],
            timeout=6.0,
            label="進入大型作戰掃貨",
        )
        if hit is None:
            return False
        deadline = time.time() + 30
        while time.time() < deadline:
            self.device.sleep(2.0)
            img = self.nav.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)
            if self._is_in_opsi_hud(img, boxes):
                return True
            self.nav.handle_common_popups(img, boxes)
        return False

    def _is_in_opsi_hud(self, img, boxes) -> bool:
        markers = 0
        for kw_key in ("opsi_overview", "opsi_storage", "opsi_info", "opsi_auto_search", "opsi_strategic"):
            if self.vision.ocr.find_first(img, KW[kw_key], boxes=boxes) is not None:
                markers += 1
                if markers >= 2:
                    return True
        return False

    def _ensure_opsi_hud(self, max_steps: int = 6) -> bool:
        for _ in range(max_steps):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self._is_in_opsi_hud(img, boxes):
                return True
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue
            leave = self.vision.ocr.find_first(img, ("離開港口", "退出港口"), boxes=boxes)
            if leave:
                self.device.tap(leave.cx, leave.cy, label="離開港口")
            else:
                self.device.tap(*POS["top_back"], label="返回大世界HUD")
            self.device.sleep(1.3)
        return self._is_in_opsi_hud(self.nav.capture(), None)

    def _detect_current_port_name(self) -> str:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["opsi_enter_port"], boxes=boxes) is None:
            return ""
        for p in FOUR_BLUE_PORTS:
            if self.vision.ocr.find_first(img, p, roi=ROI_REGIONS["opsi_zone_title"], boxes=None) is not None:
                return p
        return "目前港口"

    def _travel_to_port(self, port_name: str) -> bool:
        if not self._ensure_opsi_hud():
            return False
        logger.info("【大世界掃貨】透過作戰總覽前往『%s』...", port_name)
        self.nav.find_and_tap(
            template_name="btn_opsi_overview",
            keywords=KW["opsi_overview"],
            roi=ROI_REGIONS["opsi_bottom_menu"],
            fallback_pos=POS["opsi_overview"],
            timeout=4.5,
            label="開啟作戰總覽找港口",
        )
        self.device.sleep(2.0)

        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        hit = self.vision.find_button(
            img,
            template_name=f"opsi_port_{port_name}",
            keywords=(port_name, port_name.replace("港", "")),
            ocr_boxes=boxes,
        )
        if hit is None:
            logger.info("作戰總覽未偵測到『%s』，略過此港口", port_name)
            self._ensure_opsi_hud()
            return False

        self.device.tap(hit.cx, hit.cy, label=f"選取{port_name}")
        self.device.sleep(1.3)

        # 點擊右側「移動 / 進入海域」傳送到該港口
        moved = self.nav.find_and_tap(
            keywords=("進入海域", "移動", "前往海域", "進入"),
            timeout=3.5,
            label=f"傳送至{port_name}",
        )
        if moved is None:
            self._ensure_opsi_hud()
            return False
        self.device.sleep(3.0)
        return self._ensure_opsi_hud()

    def _shop_at_current_port(self, port_name: str, shop_cfg: dict[str, Any], max_purchases: int) -> int:
        if not self._ensure_opsi_hud():
            return 0
        enter = self.nav.find_and_tap(
            keywords=KW["opsi_enter_port"],
            roi=ROI_REGIONS["opsi_bottom_right"],
            fallback_pos=POS["opsi_enter_port"],
            timeout=3.5,
            label=f"進入{port_name}",
        )
        if enter is None:
            return 0
        self.device.sleep(1.8)

        shop_btn = self.nav.find_and_tap(
            keywords=("補給商店", "補給", "SUPPLY", "商店"),
            roi=(760, 580, 1080, 715),
            fallback_pos=OPSI_PORT_SUPPLY_BTN,
            timeout=4.0,
            label=f"開啟{port_name}補給商店",
        )
        if shop_btn is None:
            logger.info("%s 未發現港口補給商店按鈕，返回地圖", port_name)
            self._ensure_opsi_hud()
            return 0
        self.device.sleep(1.6)

        # 實測：進入任一藍港的 PORT STORE 後，左側分頁可直接切換四大港口（免重複航行）
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        in_port_store = self.vision.ocr.find_first(
            chk_img, ("PORT STORE", "特別兌換憑證", "可兌換次數", "批量購買"), boxes=chk_boxes
        ) is not None
        bought = 0
        if in_port_store and bool(shop_cfg.get("visit_all_four_ports", True)):
            for full_name, tab_kw, fallback_xy in PORT_STORE_TABS:
                tab_hit = self.vision.ocr.find_first(
                    self.nav.capture(), (tab_kw,), roi=(20, 240, 260, 610)
                )
                tx, ty = (tab_hit.cx, tab_hit.cy) if tab_hit is not None else fallback_xy
                self.device.tap(tx, ty, label=f"切換PORT STORE-{full_name}")
                self.device.sleep(0.9)
                bought += self._buy_items_in_open_port_store(full_name, shop_cfg, max_purchases)
        else:
            bought += self._buy_items_in_open_port_store(port_name, shop_cfg, max_purchases)

        self._ensure_opsi_hud()
        logger.info("【%s】掃貨結束，共購買 %d 項", port_name, bought)
        return bought

    def _buy_items_in_open_port_store(
        self,
        port_name: str,
        shop_cfg: dict[str, Any],
        max_purchases: int,
    ) -> int:
        bought = 0
        skipped_positions: set[tuple[int, int]] = set()
        for _ in range(max_purchases):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(280, 140, 1180, 680))
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue

            scored: list[tuple[int, str, Any]] = []
            for b in boxes:
                pos_key = (b.cx // 40, b.cy // 40)
                if pos_key in skipped_positions:
                    continue
                # 結合該商品周邊文字（品名 + 下方價格 + 可兌換次數 X/Y）一起評分
                nearby = " ".join(
                    x.text for x in boxes if abs(x.cx - b.cx) <= 80 and -20 <= (x.cy - b.cy) <= 95
                )
                sc, matched_id = score_opsi_shop_item(nearby, shop_cfg)
                if sc > 0 and score_opsi_shop_item(b.text, shop_cfg)[0] > 0:
                    scored.append((sc, matched_id, b))

            if not scored:
                logger.info("【%s】已無符合掃貨清單之可購裝備研發/強化商品", port_name)
                break

            scored.sort(key=lambda x: x[0], reverse=True)
            best_sc, matched_id, best_box = scored[0]
            logger.info("【%s】掃貨命中（類別=%s，權重=%d）：%s", port_name, matched_id, best_sc, best_box.text)

            self.device.tap(best_box.cx, max(150, best_box.cy - 25), label=f"選購-{best_box.text}")
            self.device.sleep(1.1)

            dlg = self.nav.capture()
            dlg_full = self.vision.ocr.scan(dlg)
            danger = detect_dialog_gem_danger(dlg, dlg_full, self.vision)
            if danger is not None:
                logger.warning("大世界掃貨彈窗觸發零鑽石防護（%s），立即取消！", danger)
                skipped_positions.add((best_box.cx // 40, best_box.cy // 40))
                cancel = self.vision.ocr.find_first(dlg, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=dlg_full)
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="取消危險購買")
                else:
                    self.device.tap(*POS["safe_blank"], label="關閉危險購買")
                self.device.sleep(0.8)
                continue

            dlg_boxes = [b for b in dlg_full if 240 <= b.cx <= 1040 and 140 <= b.cy <= 600]
            # 若代幣不足或出現鑽石提示，安全取消並將該格標記略過避免死循環
            if self.vision.ocr.find_first(dlg, ("不足", "鑽石", "儲值", "無法購買"), boxes=dlg_boxes):
                logger.info("代幣不足或非大世界代幣商品，略過：%s", best_box.text)
                skipped_positions.add((best_box.cx // 40, best_box.cy // 40))
                self.device.tap(*POS["safe_blank"], label="取消購買彈窗")
                self.device.sleep(0.8)
                continue

            buy_btn = self.nav.find_and_tap(
                keywords=KW["opsi_buy"],
                roi=ROI_REGIONS["center_dialog"],
                timeout=2.5,
                label=f"確認掃貨-{best_box.text}",
            )
            if buy_btn:
                self.device.sleep(1.1)
                self.device.tap(*POS["safe_blank"], label="關閉掃貨獎勵提示")
                self.device.sleep(0.8)
                bought += 1
            else:
                skipped_positions.add((best_box.cx // 40, best_box.cy // 40))
                self.device.tap(*POS["safe_blank"], label="關閉商品視窗")
                self.device.sleep(0.7)
        return bought
