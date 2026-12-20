"""遊戲狀態導航與通用異常防護：登入、回主頁、彈窗關閉、斷線重連、戰鬥結算與船塢滿偵測."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Iterable

import cv2
import numpy as np

from al_bot.config import LOGS_DIR
from al_bot.device.adb import ADBDevice
from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.logger import get_logger
from al_bot.vision.matcher import MatchResult, ScreenVision
from al_bot.vision.ocr import OCRBox, ROI

logger = get_logger("navigator")

# 全域禁止確認的「消耗鑽石 / 真實貨幣儲值 / 付費擴建」危險關鍵字
GEM_DANGER_KEYWORDS: tuple[str, ...] = (
    "鑽石",
    "紅尖尖",
    "儲值",
    "購買鑽石",
    "擴充船塢",
    "擴充倉庫",
    "擴建",
    "解鎖欄位",
    "貿易許可證",
    "換裝禮盒",
    "優惠禮包",
    "TWD",
    "NT$",
    "USD",
    "花費",
    "消耗鑽",
)


def detect_dialog_gem_danger(
    image: np.ndarray,
    boxes: list[OCRBox],
    vision: ScreenVision,
) -> str | None:
    """
    全域紅尖尖（鑽石）與付費儲值防呆偵測：
    只要中央彈窗區域出現鑽石/儲值/擴建關鍵字，或在彈窗內容區偵測到洋紅色鑽石圖示，
    即回傳攔截原因，禁止任何模組按下「確定 / 購買」。
    """
    dialog_boxes = [
        b for b in boxes
        if 200 <= b.cx <= 1080 and 120 <= b.cy <= 620
    ]
    hit = vision.ocr.find_first(image, GEM_DANGER_KEYWORDS, boxes=dialog_boxes)
    if hit is not None:
        return f"文字攔截({hit.text})"

    # 檢查彈窗中央文字區（避開下方 y>=480 的紅色取消按鈕）是否出現高飽和洋紅色鑽石圖示（H: 158..177）
    has_confirm_and_cancel = (
        vision.ocr.find_first(image, KW["confirm"], boxes=dialog_boxes) is not None
        and vision.ocr.find_first(image, KW["cancel"], boxes=dialog_boxes) is not None
    )
    if has_confirm_and_cancel and image.shape[0] >= 480 and image.shape[1] >= 1000:
        crop = image[200:460, 320:960]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 碧藍航線鑽石圖示為洋紅/玫紅色（H 158~177，與取消按鈕的橘紅 H 0~10 明顯區隔）
        gem_mask = cv2.inRange(hsv, np.array([158, 135, 135]), np.array([177, 255, 255]))
        if int(cv2.countNonZero(gem_mask)) >= 45:
            return "彈窗偵測到紅尖尖(鑽石)圖示"

    return None


class NavigationError(RuntimeError):
    """畫面導航失敗或超時異常."""


class DockFullError(RuntimeError):
    """偵測到船塢已滿，安全中止出擊."""


class GameNavigator:
    """封裝高階遊戲互動原語，供每日任務與大型作戰模組共用."""

    def __init__(
        self,
        device: ADBDevice,
        vision: ScreenVision,
        *,
        package_name: str = "com.hkmanjuu.azurlane.gp",
        stop_on_dock_full: bool = True,
        save_error_screenshots: bool = True,
        low_cpu_sleep_sec: float = 1.5,
    ) -> None:
        self.device = device
        self.vision = vision
        self.package_name = package_name
        self.stop_on_dock_full = stop_on_dock_full
        self.save_error_screenshots = save_error_screenshots
        self.low_cpu_sleep_sec = max(0.5, low_cpu_sleep_sec)
        self.last_screenshot: np.ndarray | None = None

    def capture(self) -> np.ndarray:
        img = self.device.screenshot()
        self.last_screenshot = img
        return img

    def save_debug_screenshot(self, tag: str, image: np.ndarray | None = None) -> Path | None:
        if not self.save_error_screenshots:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = LOGS_DIR / "screenshots" / f"{ts}_{tag}.png"
        try:
            return self.device.save_screenshot(out, image=image)
        except Exception as exc:
            logger.warning("儲存除錯截圖失敗：%s", exc)
            return None

    def is_main_page(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否在母港主頁（至少命中 2 個母港按鈕特徵，且未被公告/簽到彈窗遮擋）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        if self.vision.ocr.find_first(image, KW["announcement"], boxes=scanned) is not None:
            return False
        if self.vision.ocr.find_first(image, KW["daily_checkin"], boxes=scanned) is not None:
            return False
        hit_count = 0
        for kw in KW["main_page_markers"]:
            if self.vision.ocr.find_first(image, kw, boxes=scanned) is not None:
                hit_count += 1
                if hit_count >= 2:
                    return True
        return False

    def handle_common_popups(
        self,
        image: np.ndarray,
        boxes: list[OCRBox] | None = None,
    ) -> bool:
        """
        處理常見干擾彈窗與異常狀態：
        - 船塢已滿檢查（觸發安全停止）
        - 斷線重連彈窗
        - 登入點擊進入 / 公告關閉 / 每日簽到 / 獲得道具與點擊繼續
        回傳 True 代表有處理到彈窗（呼叫端應重新截圖再判斷）。
        """
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)

        # 0. 最高優先：全域零鑽石消耗防呆（絕不點擊任何消耗鑽石/擴建/儲值視窗的確定！）
        gem_reason = detect_dialog_gem_danger(image, scanned, self.vision)
        if gem_reason is not None:
            logger.error("【零鑽石防護攔截】偵測到疑似消耗鑽石/付費視窗（%s），立即自動取消！", gem_reason)
            self.save_debug_screenshot("gem_guard_blocked", image)
            cancel = self.vision.ocr.find_first(image, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=None)
            if cancel is not None:
                self.device.tap(cancel.cx, cancel.cy, label="零鑽石防護-取消")
            else:
                self.device.tap(*POS["safe_blank"], label="零鑽石防護-關閉")
            return True

        # 1. 船塢已滿保護
        if self.vision.ocr.find_first(image, KW["dock_full"], boxes=scanned) is not None:
            self.save_debug_screenshot("dock_full", image)
            if self.stop_on_dock_full:
                raise DockFullError("偵測到船塢已滿！為避免卡死或誤操作，已安全停止當前出擊任務。")
            logger.warning("偵測到船塢已滿提示，嘗試取消彈窗")
            cancel = self.vision.ocr.find_first(image, KW["cancel"], boxes=scanned)
            if cancel:
                self.device.tap(cancel.cx, cancel.cy, label="取消船塢提示")
                return True

        # 2. 網路斷線重連
        if self.vision.ocr.find_first(image, KW["reconnect"], boxes=scanned) is not None:
            logger.warning("偵測到連線中斷/網路異常彈窗，嘗試點擊重連...")
            btn = self.vision.ocr.find_first(image, KW["confirm"], boxes=scanned)
            if btn:
                self.device.tap(btn.cx, btn.cy, label="斷線重連確認")
            else:
                self.device.tap(*POS["center"], label="重連點擊中央")
            self.device.sleep(3.0)
            return True

        # 3. 登入畫面
        if self.vision.ocr.find_first(image, KW["login_enter"], boxes=scanned) is not None:
            logger.info("偵測到登入畫面，點擊進入母港...")
            self.device.tap(*POS["center"], label="進入遊戲")
            self.device.sleep(3.0)
            return True

        # 4. 遊戲公告彈窗（優先用範本 -> 右上角 OCR 的 X -> 新版公告精準座標 (1203, 93) -> 外側遮罩/返回鍵）
        if self.vision.ocr.find_first(image, KW["announcement"], boxes=scanned) is not None:
            logger.info("關閉遊戲公告彈窗")
            close_btn = self.vision.find_button(image, template_name="btn_close_x")
            if close_btn:
                self.device.tap(close_btn.cx, close_btn.cy, label="關閉公告(範本)")
                return True

            # 在右上角區域尋找 OCR 辨識出的 "X" / "×"
            x_candidates = [
                b
                for b in scanned
                if b.norm_text in ("x", "×", "✕")
                and 950 <= b.cx <= 1265
                and 40 <= b.cy <= 170
            ]
            if x_candidates:
                best_x = max(x_candidates, key=lambda b: b.cx)
                self.device.tap(best_x.cx, best_x.cy, label="關閉公告(OCR-X)")
                return True

            # 備用：新版 UI 公告關閉按鈕精準座標 (1203, 93)，連點無效時可搭配返回鍵
            self._announcement_retry = getattr(self, "_announcement_retry", 0) + 1
            if self._announcement_retry <= 2:
                self.device.tap(*POS["popup_close_x"], label="關閉公告(預設X)")
            elif self._announcement_retry == 3:
                self.device.tap(*POS["popup_outer_margin"], label="關閉公告(外側遮罩)")
            else:
                self._announcement_retry = 0
                self.device.press_back()
            return True
        self._announcement_retry = 0

        # 5. 每日簽到 / 獲得獎勵 / 點擊繼續
        cont = self.vision.ocr.find_first(image, KW["continue_tap"], boxes=scanned)
        if cont is not None:
            logger.debug("關閉獲得獎勵/點擊繼續畫面")
            self.device.tap(*POS["safe_blank"], label="點擊空白處繼續")
            return True

        # 活動總覽頁的左側分頁也有「每月簽到」字樣，但它是整頁而非彈窗：
        # 點下方空白只會點到「敬請期待」卡片而無限循環，必須用右上角房子回母港。
        if self.vision.ocr.find_first(image, KW["event_list_page"], boxes=scanned) is not None:
            logger.info("偵測到活動總覽頁，點右上角回母港")
            self.device.tap(*POS["top_home"], label="活動總覽-回主頁")
            return True

        if self.vision.ocr.find_first(image, KW["daily_checkin"], boxes=scanned) is not None:
            logger.info("處理每日簽到彈窗")
            btn = self.vision.ocr.find_first(image, KW["claim_all"], boxes=scanned)
            if btn:
                self.device.tap(btn.cx, btn.cy, label="領取簽到")
            else:
                self.device.tap(*POS["safe_blank"], label="關閉簽到彈窗")
            return True

        return False

    def ensure_game_ready(self, auto_start: bool = True, timeout_sec: int = 90) -> None:
        """確保碧藍航線在前景且已進入可操作狀態（母港或大世界）."""
        if auto_start:
            self.device.start_app(self.package_name)
            self.device.sleep(3.0)

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            img = self.capture()
            if self.vision.is_screen_dark(img):
                self.device.sleep(2.0)
                continue
            boxes = self.vision.ocr.scan(img)
            if self.is_main_page(img, boxes):
                logger.info("已確認進入碧藍航線母港主頁")
                return
            # 若已經在大世界主畫面，也視為遊戲就緒
            if self.vision.ocr.find_first(img, KW["opsi_overview"], boxes=boxes) is not None:
                logger.info("遊戲目前位於大型作戰介面，已就緒")
                return
            if self.handle_common_popups(img, boxes):
                self.device.sleep(1.5)
                continue
            # 若仍停留在雷電模擬器桌面，直接點擊「碧藍航線」圖示啟動
            if self.vision.ocr.find_first(img, ("雷電商店", "搜索熱門遊戲", "System Apps"), boxes=boxes) is not None:
                al_icon = self.vision.ocr.find_first(img, ("碧藍航線",), boxes=boxes)
                if al_icon is not None:
                    logger.info("偵測到仍在雷電桌面，直接點擊碧藍航線圖示啟動")
                    self.device.tap(al_icon.cx, max(40, al_icon.cy - 45), label="桌面啟動碧藍航線")
                    self.device.sleep(4.0)
                    continue
            # 啟動初期可能停在標題動畫或未辨識到的公告，輕點下方安全區
            self.device.tap(*POS["safe_blank"], label="啟動過場點擊")
            self.device.sleep(2.5)

        self.save_debug_screenshot("game_start_timeout")
        raise NavigationError(f"等待碧藍航線進入主頁超過 {timeout_sec} 秒")

    def return_to_main(self, max_steps: int = 12) -> bool:
        """從任意子頁面或大型作戰安全返回母港主頁."""
        for step in range(max_steps):
            img = self.capture()
            if self.vision.is_screen_dark(img):
                self.device.sleep(1.5)
                continue
            boxes = self.vision.ocr.scan(img)
            if self.is_main_page(img, boxes):
                logger.debug("已回到母港主頁（耗時 %d 步）", step)
                return True

            if self.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                continue

            # 若有「確定」退出彈窗（例如離開大世界或確認返回）
            confirm = self.vision.ocr.find_first(
                img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=None
            )
            if confirm and self.vision.ocr.find_first(img, ("離開", "返回", "退出"), boxes=boxes):
                self.device.tap(confirm.cx, confirm.cy, label="確認返回")
                self.device.sleep(1.5)
                continue

            # 優先點擊右上角房子圖示（回主頁）或左上角返回鍵
            home_btn = self.vision.find_button(img, template_name="btn_home")
            if home_btn:
                self.device.tap(home_btn.cx, home_btn.cy, label="回主頁圖示")
            elif step % 2 == 0:
                self.device.tap(*POS["top_home"], label="右上回主頁")
            else:
                back_btn = self.vision.find_button(img, template_name="btn_back")
                if back_btn:
                    self.device.tap(back_btn.cx, back_btn.cy, label="返回鍵")
                else:
                    self.device.tap(*POS["top_back"], label="左上返回")
            self.device.sleep(1.2)

        self.save_debug_screenshot("return_main_failed")
        logger.warning("嘗試 %d 步仍未能完全確認回到母港主頁", max_steps)
        return False

    def find_and_tap(
        self,
        *,
        template_name: str | None = None,
        keywords: str | Iterable[str] | None = None,
        roi: ROI | None = None,
        fallback_pos: tuple[int, int] | None = None,
        timeout: float = 6.0,
        label: str = "",
    ) -> MatchResult | None:
        """在逾時內尋找按鈕並點擊；找不到時可選擇點擊後備座標."""
        deadline = time.time() + timeout
        while True:
            img = self.capture()
            full_boxes = self.vision.ocr.scan(img)
            # 任何點擊確認/購買/兌換動作前，先過全域零鑽石防呆！
            if detect_dialog_gem_danger(img, full_boxes, self.vision) is not None:
                self.handle_common_popups(img, full_boxes)
                return None

            boxes = full_boxes if roi is None else [
                b for b in full_boxes if roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]
            ]
            hit = self.vision.find_button(
                img,
                template_name=template_name,
                keywords=keywords,
                roi=roi,
                ocr_boxes=boxes if keywords else None,
            )
            if hit is not None:
                self.device.tap(hit.cx, hit.cy, label=label or hit.name)
                return hit

            # 若找不到目標，檢查是否有干擾彈窗
            if self.handle_common_popups(img, full_boxes):
                self.device.sleep(0.8)
                continue

            if time.time() >= deadline:
                break
            self.device.sleep(1.0)

        if fallback_pos is not None:
            logger.info("未由 OCR/範本定位 [%s]，使用標準後備座標 %s", label, fallback_pos)
            self.device.tap(*fallback_pos, label=f"{label}(後備)")
            return MatchResult(
                name=label or "fallback",
                cx=fallback_pos[0],
                cy=fallback_pos[1],
                score=0.0,
                source="fallback",
                bbox=(fallback_pos[0] - 5, fallback_pos[1] - 5, fallback_pos[0] + 5, fallback_pos[1] + 5),
            )
        return None

    def open_battle_menu(self) -> bool:
        """從母港點擊『出擊』進入作戰選擇畫面."""
        if not self.return_to_main():
            return False
        hit = self.find_and_tap(
            template_name="btn_main_battle",
            keywords=KW["battle_entry"],
            roi=ROI_REGIONS["main_battle_area"],
            fallback_pos=POS["main_battle"],
            timeout=6.0,
            label="主頁出擊",
        )
        self.device.sleep(1.8)
        return hit is not None

    def wait_battle_finish(self, timeout_sec: int = 240) -> bool:
        """等待一場戰鬥結束並自動點過結算畫面（低 CPU 輪詢）."""
        logger.info("等待戰鬥與結算完成（最長 %d 秒）...", timeout_sec)
        deadline = time.time() + timeout_sec
        saw_result = False
        while time.time() < deadline:
            self.device.sleep(self.low_cpu_sleep_sec)
            img = self.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)

            # 檢查異常彈窗（含船塢已滿）
            if self.handle_common_popups(img, boxes):
                saw_result = True
                continue

            # 戰鬥結算常見確認按鈕
            confirm = self.vision.ocr.find_first(img, KW["confirm"], boxes=boxes)
            if confirm is not None:
                logger.info("偵測到戰鬥結算確認按鈕，點擊繼續")
                self.device.tap(confirm.cx, confirm.cy, label="結算確認")
                saw_result = True
                self.device.sleep(1.5)
                # 再檢查一次是否仍有下一層結算或再次前往
                img2 = self.capture()
                boxes2 = self.vision.ocr.scan(img2)
                if self.vision.ocr.find_first(img2, KW["confirm"], boxes=boxes2) is None:
                    return True
                continue

            # 若已看到結算且回到主選單/地圖介面即結束
            if saw_result and (
                self.is_main_page(img, boxes)
                or self.vision.ocr.find_first(img, KW["quick_battle"], boxes=boxes) is not None
                or self.vision.ocr.find_first(img, KW["opsi_overview"], boxes=boxes) is not None
            ):
                return True

        self.save_debug_screenshot("battle_timeout")
        logger.warning("等待戰鬥結算逾時（%d 秒）", timeout_sec)
        return False
