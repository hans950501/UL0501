"""普通補給商店（軍火商店）模組：
- 部分活動期間「普通補給商店（軍火）」會隨機刷新外觀裝備箱 / 外觀科技箱
- 支援獨立開關控制是否購買外觀箱，以及購買常規物資商品（嚴格避開鑽石商品）
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.screen import Screen
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import normalize_text, text_matches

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


DEFAULT_BUY_KEYWORDS = ("心智魔方", "教材", "心智單元")


def read_shop_coins(boxes: list[Any]) -> int | None:
    """軍火分頁右上角的物資餘額."""
    for b in boxes:
        if 960 <= b.cx <= 1100 and 160 <= b.cy <= 190 and re.fullmatch(r"\d{1,6}", b.text.strip()):
            return int(b.text)
    return None


def read_item_price(boxes: list[Any], cx: int, name_cy: int) -> int | None:
    """商品名稱正下方的標價."""
    for b in boxes:
        if abs(b.cx - cx) <= 45 and 30 <= b.cy - name_cy <= 72 and re.fullmatch(r"\d{1,6}", b.text.strip()):
            return int(b.text)
    return None


def may_be_appearance_box(name: str) -> bool:
    """品名太長時會左右捲動，常常只看得到「裝備箱(浪漫心意」；先當候選，打開購買視窗看到全名才買."""
    norm = normalize_text(name)
    return any(normalize_text(k) in norm for k in ("裝備箱", "外觀"))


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

    # 清單清空代表「都不買」，不能當成沒設定；繁中服的技能書叫「教材」
    chosen = cfg.get("buy_keywords")
    buy_kws = ["教材" if k == "教科書" else k for k in (DEFAULT_BUY_KEYWORDS if chosen is None else chosen) if k]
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
        short_of_coins = False
        for scroll in range(3):
            if bought >= max_buys:
                break
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(140, 120, 1240, 660))
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue

            # 品名在捲動，這一眼沒看到外觀箱就多看幾次
            for _ in range(4 if buy_app else 0):
                if any(may_be_appearance_box(b.text) and read_item_price(boxes, b.cx, b.cy) is not None for b in boxes):
                    break
                self.device.sleep(1.0)
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img, roi=(140, 120, 1240, 660))

            spent = 0  # 這一頁截圖之後已花掉的物資
            for b in boxes:
                if bought >= max_buys:
                    break
                # 結合該商品附近文字一起判斷（可同時檢查名稱與是否標註已售罄/鑽石）
                nearby = " ".join(
                    x.text for x in boxes if abs(x.cx - b.cx) <= 100 and abs(x.cy - b.cy) <= 90
                )
                # 頁首公告「必定出現外觀裝備箱」也含品名，下面沒有標價的都不是商品
                candidate = (
                    buy_app and may_be_appearance_box(b.text) and read_item_price(boxes, b.cx, b.cy) is not None
                )
                if candidate:
                    if text_matches(nearby, ("已售罄", "售罄", "售完", "已購買")):
                        continue
                elif may_be_appearance_box(b.text) or not (
                    should_buy_event_item(nearby, cfg) and should_buy_event_item(b.text, cfg)
                ):
                    continue
                if cfg.get("avoid_gem_items", True) and has_red_gem_price_icon(img, b.cx, b.cy):
                    logger.info("略過鑽石標價商品（偵測到紅尖尖圖示）：%s", b.text)
                    continue

                keep = int(cfg.get("coin_min_reserve", 0))
                coins, price = read_shop_coins(boxes), read_item_price(boxes, b.cx, b.cy)
                if coins is None or price is None:
                    if keep:
                        logger.info("讀不到物資餘額或標價，無法確認保留量 %d，略過：%s", keep, b.text)
                        continue
                elif coins - spent - price < keep:
                    logger.info("物資不夠（餘額 %d、標價 %d、保留 %d），略過：%s", coins - spent, price, keep, b.text)
                    short_of_coins = True
                    continue
                pending = price or 0

                logger.info("軍火補給商店命中可購項目：%s，點擊檢查與購買", b.text)
                self.device.tap(b.cx, max(160, b.cy - 25), label=f"選購軍火商品-{b.text}")
                self.device.sleep(1.1)

                # 二次檢查購買確認彈窗，確保不會誤花鑽石
                # （零鑽石是硬規則，不受 avoid_gem_items 開關影響）
                dlg_img = self.nav.capture()
                dlg_full = self.vision.ocr.scan(dlg_img)
                x1, y1, x2, y2 = ROI_REGIONS["center_dialog"]
                dlg_boxes = [q for q in dlg_full if x1 <= q.cx <= x2 and y1 <= q.cy <= y2]
                danger = detect_dialog_gem_danger(dlg_img, dlg_full, self.vision)
                if danger is not None or self.vision.ocr.find_first(dlg_img, ("鑽石", "儲值"), boxes=dlg_boxes):
                    logger.warning("購買視窗觸發零鑽石防護（%s），取消購買", danger or "鑽石/儲值文字")
                    if not self.nav.cancel_dialog(dlg_img, dlg_full):
                        self.device.tap(*POS["safe_blank"], label="取消鑽石購買")
                    self.device.sleep(0.8)
                    continue

                full_name = " ".join(q.text for q in dlg_boxes)
                if candidate and not should_buy_event_item(full_name, cfg):
                    logger.info("打開後不是要買的外觀箱，取消：%s", full_name[:60])
                    if not self.nav.cancel_dialog(dlg_img, dlg_full):
                        self.device.tap(*POS["safe_blank"], label="關閉商品視窗")
                    self.device.sleep(0.8)
                    continue

                buy_btn = self.nav.find_and_tap(
                    keywords=("購買", "兌換", "確定", "確認"),
                    roi=ROI_REGIONS["center_dialog"],
                    timeout=3.0,
                    label="確認購買軍火商品",
                )
                if buy_btn:
                    self.device.sleep(1.5)
                    after_img, after_boxes, after = self.nav.look()
                    if after.screen is not Screen.REWARD:
                        said = " ".join(q.text for q in after_boxes if 340 <= q.cx <= 940 and 150 <= q.cy <= 570)
                        logger.warning("按了兌換但沒看到獲得道具（%s：%s），不算買到：%s", after, said[:80], b.text)
                        self.nav.cancel_dialog(after_img, after_boxes)
                        self.device.sleep(0.8)
                        continue
                    logger.info("已購買：%s", full_name[:60])
                    self.device.tap(*POS["safe_blank"], label="關閉購買獲得提示")
                    bought += 1
                    spent += pending
                    self.device.sleep(0.8)
                else:
                    self.device.tap(*POS["safe_blank"], label="關閉商品視窗")

            if scroll < 2 and bought < max_buys:
                self.device.swipe(640, 560, 640, 220, duration_ms=450)
                self.device.sleep(0.9)

        self.nav.return_to_main()
        summary = f"普通補給商店完成，共購買 {bought} 項（外觀裝備箱：{'開' if buy_app else '關'}）{'；有想買的但物資不夠' if short_of_coins else ''}"
        logger.info(summary)
        return TaskResult(self.display_name, True, summary, actions=bought, details={"bought": bought})

    def _enter_supply_shop(self) -> bool:
        """
        從母港進入普通補給商店的軍火分頁。
        2026-12-24 改版後要走左側選單「補給道具」->「補給商店」；舊版面是商店首頁右下的『補給商店』。
        """
        # 剛登入時活動公告可能剛好蓋上來，再試一次
        if not any(self.nav.open_from_main("商店", POS["main_shop"], {Screen.SHOP}) for _ in range(2)):
            return False
        for _ in range(5):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.SHOP:
                if not self.nav.handle_common_popups(img, boxes):
                    return False
                self.device.sleep(1.0)
                continue
            # 頂部有「軍火/軍需/艦隊」分頁才是補給商店；首頁沒有這排分頁
            tab = self.vision.ocr.find_first(img, ("軍火",), roi=(200, 90, 370, 130), boxes=boxes)
            if tab is not None:
                self.device.tap(tab.cx, tab.cy, label="補給商店-軍火分頁")
                self.device.sleep(1.0)
                return True
            entry = (
                self.vision.ocr.find_first(img, ("補給商店",), roi=(880, 600, 1270, 700), boxes=boxes)
                or self.vision.ocr.find_first(img, ("補給商店",), roi=(30, 400, 180, 700), boxes=boxes)
                or self.vision.ocr.find_first(img, ("補給道具",), roi=(30, 110, 180, 700), boxes=boxes)
            )
            if entry is None:
                break
            self.device.tap(entry.cx, entry.cy, label=f"進入{entry.text}")
            self.device.sleep(2.0)
        logger.warning("未確認進入普通補給商店，已中止避免誤點")
        self.nav.save_debug_screenshot("supply_shop_enter_failed")
        return False
