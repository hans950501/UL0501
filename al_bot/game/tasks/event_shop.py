"""普通補給商店（軍火商店）模組：
- 部分活動期間「普通補給商店（軍火）」會隨機刷新外觀裝備箱 / 外觀科技箱
- 支援獨立開關控制是否購買外觀箱，以及購買常規物資商品（嚴格避開鑽石商品）
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.event_shop")


def has_red_gem_price_icon(image: np.ndarray, cx: int, name_cy: int) -> bool:
    """
    檢查軍火商店商品卡片下方價格條（name_cy + 32 .. name_cy + 66）是否含粉紅色鑽石圖示，
    防止只寫數字（例如 80 鑽石）而不寫「鑽石」二字時誤點花鑽石！
    """
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, cx - 70))
    x2 = max(x1 + 1, min(w, cx + 10))
    y1 = max(0, min(h - 1, name_cy + 30))
    y2 = max(y1 + 1, min(h, name_cy + 68))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 碧藍紅尖尖（鑽石）為高飽和洋紅/鮮紅色（H 155~179 或 0~8，S >= 130，V >= 130）
    m1 = cv2.inRange(hsv, np.array([155, 130, 130]), np.array([179, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([0, 130, 130]), np.array([8, 255, 255]))
    red_pixels = int(cv2.countNonZero(m1 | m2))
    return red_pixels >= 35


def should_buy_event_item(item_text: str, cfg: dict[str, Any]) -> bool:
    """
    判斷普通補給商店（軍火商店）商品是否應購買：
    - 已售罄項目一律跳過
    - 預設避開消耗鑽石（紅尖尖）的商品，僅購買物資標價項目
    - 外觀裝備箱 / 外觀科技箱：嚴格由 `buy_appearance_box` 開關決定
    - 其他常規商品：比對 `buy_keywords`
    """
    if not item_text or text_matches(item_text, ("已售罄", "售罄", "售完", "已購買")):
        return False

    if cfg.get("avoid_gem_items", True) and text_matches(item_text, ("鑽石", "紅尖尖")):
        return False

    appearance_kws = list(
        cfg.get("appearance_box_keywords") or ["外觀裝備箱", "外觀科技箱", "外觀箱", "裝備外觀箱"]
    )
    if text_matches(item_text, appearance_kws):
        return bool(cfg.get("buy_appearance_box", False))

    buy_kws = list(cfg.get("buy_keywords") or ["心智魔方", "教科書", "心智單元"])
    return bool(buy_kws and text_matches(item_text, buy_kws))


class EventShopTask(BaseTask):
    """普通補給商店（軍火商店）自動採購（含外觀裝備箱獨立開關）."""

    task_id = "event_shop"
    display_name = "普通補給商店（軍火/外觀箱）"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("event_shop", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "普通補給商店目前為停用狀態，略過")

        buy_app = bool(cfg.get("buy_appearance_box", False))
        max_buys = max(1, int(cfg.get("max_purchases", 10)))
        logger.info("開始檢查【普通補給商店（軍火）】（購買外觀裝備箱：%s）...", "是" if buy_app else "否")

        if not self._enter_supply_shop():
            return TaskResult(self.display_name, False, "無法進入普通補給商店（軍火商店）")

        bought = 0
        for scroll in range(3):
            if bought >= max_buys:
                break
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(140, 120, 1240, 660))
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue

            for b in boxes:
                if bought >= max_buys:
                    break
                # 結合該商品附近文字一起判斷（可同時檢查名稱與是否標註已售罄/鑽石）
                nearby = " ".join(
                    x.text for x in boxes if abs(x.cx - b.cx) <= 100 and abs(x.cy - b.cy) <= 90
                )
                if not should_buy_event_item(nearby, cfg):
                    continue
                if not should_buy_event_item(b.text, cfg):
                    continue
                if cfg.get("avoid_gem_items", True) and has_red_gem_price_icon(img, b.cx, b.cy):
                    logger.info("略過鑽石標價商品（偵測到紅尖尖圖示）：%s", b.text)
                    continue

                logger.info("軍火補給商店命中可購項目：%s，點擊檢查與購買", b.text)
                self.device.tap(b.cx, max(160, b.cy - 25), label=f"選購軍火商品-{b.text}")
                self.device.sleep(1.1)

                # 二次檢查購買確認彈窗，確保不會誤花鑽石
                dlg_img = self.nav.capture()
                dlg_boxes = self.vision.ocr.scan(dlg_img, roi=ROI_REGIONS["center_dialog"])
                if cfg.get("avoid_gem_items", True) and self.vision.ocr.find_first(
                    dlg_img, ("鑽石", "儲值"), boxes=dlg_boxes
                ):
                    logger.warning("偵測到商品需消耗鑽石，安全取消購買！")
                    self.device.tap(*POS["safe_blank"], label="取消鑽石購買")
                    self.device.sleep(0.8)
                    continue

                buy_btn = self.nav.find_and_tap(
                    keywords=("購買", "兌換", "確定", "確認"),
                    roi=ROI_REGIONS["center_dialog"],
                    timeout=3.0,
                    label="確認購買軍火商品",
                )
                if buy_btn:
                    self.device.sleep(1.1)
                    self.device.tap(*POS["safe_blank"], label="關閉購買獲得提示")
                    bought += 1
                    self.device.sleep(0.8)
                else:
                    self.device.tap(*POS["safe_blank"], label="關閉商品視窗")

            if scroll < 2 and bought < max_buys:
                self.device.swipe(640, 560, 640, 220, duration_ms=450)
                self.device.sleep(0.9)

        self.nav.return_to_main()
        summary = f"普通補給商店完成，共購買 {bought} 項（外觀裝備箱：{'開' if buy_app else '關'}）"
        logger.info(summary)
        return TaskResult(self.display_name, True, summary, actions=bought, details={"bought": bought})

    def _enter_supply_shop(self) -> bool:
        """從母港進入普通補給商店（補給 -> 軍火商店 / 補給商店）."""
        if not self.nav.return_to_main():
            return False
        shop = self.nav.find_and_tap(
            template_name="btn_main_shop",
            keywords=KW["shop_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_shop"],
            timeout=4.5,
            label="進入補給商店",
        )
        if shop is None:
            return False
        self.device.sleep(1.8)
        # 商店首頁右下角點擊「補給商店 (SUPPLY STORE)」進入普通軍火補給頁（實測 1065, 600）
        tab = self.nav.find_and_tap(
            template_name="btn_supply_shop_tab",
            keywords=("補給商店", "SUPPLY STORE", "軍火"),
            fallback_pos=POS["shop_supply_store"],
            timeout=3.5,
            label="進入普通補給商店(軍火)",
        )
        if tab:
            self.device.sleep(1.5)
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.nav.is_dorm_page(chk_img, chk_boxes) or self.nav.is_main_page(chk_img, chk_boxes):
            logger.warning("未確認進入普通補給商店（仍在後宅/母港），已中止避免誤點")
            self.nav.save_debug_screenshot("supply_shop_wrong_page", chk_img)
            return False
        if self.vision.ocr.find_first(chk_img, KW["supply_shop_markers"], boxes=chk_boxes) is None:
            logger.warning("未偵測到補給商店特徵文字，已中止避免誤點")
            self.nav.save_debug_screenshot("supply_shop_enter_failed", chk_img)
            return False
        return True
