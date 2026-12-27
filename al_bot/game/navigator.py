"""遊戲狀態導航與通用異常防護：登入、回主頁、彈窗關閉、斷線重連、戰鬥結算與船塢滿偵測."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from al_bot.config import LOGS_DIR
from al_bot.device.adb import ADBDevice
from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.screen import (
    BACKABLE_SCREENS,
    Screen,
    ScreenState,
    classify_screen,
    find_auto_summary_leave,
    find_text,
    read_maintenance_window,
    read_update_size_mb,
)
from al_bot.logger import get_logger
from al_bot.vision.matcher import MatchResult, ScreenVision
from al_bot.vision.ocr import OCRBox, ROI
from al_bot.vision.text_norm import normalize_text, text_matches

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


def find_red_dialog_close_x(image: np.ndarray) -> tuple[int, int] | None:
    """
    偵測中央『資訊 / 訊息 / 暫停』彈窗右上角的紅色方形 X 關閉鈕（例如購買物資、補給包機率說明等無『取消』按鈕視窗）。
    嚴格限定上半部標題列區域（y: 8%..48%, x: 55%..88%），絕對不會點到下方『確定 / 購買 / 商店』按鈕。
    """
    if image.ndim < 3 or image.shape[0] < 200 or image.shape[1] < 320:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = int(w * 0.55), int(h * 0.08), int(w * 0.88), int(h * 0.48)
    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 紅 X 按鈕為橘紅/鮮紅矩形（H 0..12 或 170..180，避開洋紅鑽石 H 158..168）
    m1 = cv2.inRange(hsv, np.array([0, 95, 115]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 95, 115]), np.array([180, 255, 255]))
    mask = cv2.morphologyEx(m1 | m2, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_pt: tuple[int, int] | None = None
    best_area = 0.0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if not (35 <= cw <= 140 and 25 <= ch <= 90 and area >= 700):
            continue
        aspect = cw / max(1, ch)
        if not (1.0 <= aspect <= 2.4):
            continue
        btn_hsv = hsv[y:y + ch, x:x + cw]
        white = cv2.inRange(btn_hsv, np.array([0, 0, 190]), np.array([180, 60, 255]))
        wr = cv2.countNonZero(white) / max(1, cw * ch)
        if 0.02 <= wr <= 0.35 and area > best_area:
            best_area = area
            best_pt = (x1 + x + cw // 2, y1 + y + ch // 2)
    return best_pt


def find_story_skip(boxes: list[OCRBox]) -> tuple[int, int] | None:
    """劇情對話右上角的「跳過」位置；要同一排也有「隱藏」才算（「自動」與「跳過」常被 OCR 併成一格）."""
    top = [b for b in boxes if b.cy <= 65 and b.cx >= 900]
    if not any(text_matches(b.text, ("隱藏",)) for b in top):
        return None
    skip = next((b for b in top if text_matches(b.text, ("跳過",))), None)
    return (max(skip.x2 - 45, skip.cx), skip.cy) if skip is not None else None


def read_story_choices(image: np.ndarray, boxes: list[OCRBox]) -> list[OCRBox]:
    """劇情對話中央的選項（由上到下）；不是劇情畫面時回傳空清單.

    選項是橫跨畫面的白色長條；背景地圖透出來的字（例如「脫離」）底下不是白的，不算.
    """
    if find_story_skip(boxes) is None:
        return []

    def on_white_bar(box: OCRBox) -> bool:
        sides = [image[box.cy - 4 : box.cy + 4, x : x + 40] for x in (320, 920)]
        return all(side.size > 0 and float(side.min()) >= 200 for side in sides)

    found = (b for b in boxes if 540 <= b.cx <= 740 and 180 <= b.cy <= 500 and on_white_bar(b))
    return sorted(found, key=lambda b: b.cy)


def find_cancel_button(boxes: list[OCRBox], y1: int, y2: int) -> OCRBox | None:
    """
    找彈窗的取消鈕。「否」也可能是視窗內容裡的勾選項（例如計劃作戰的「是☐ 否☑」），
    所以只有找不到「取消/放棄」時才當成按鈕.
    """
    area = [b for b in boxes if 280 <= b.cx <= 1000 and y1 <= b.cy <= y2]
    for names in (("取消",), ("放弃", "放棄"), ("否",)):
        hits = [b for b in area if b.norm_text in names]
        if hits:
            return max(hits, key=lambda b: b.cy)
    return None


def find_confirm_button(
    boxes: list[OCRBox], roi: tuple[int, int, int, int] = (0, 0, 1280, 720)
) -> OCRBox | None:
    """
    找可以點的「確定/確認」鈕：整格文字就是按鈕名稱才算（容許夾帶英數雜訊）。
    提示句「確認海域事件已清理完畢！」曾被當成按鈕點下去。
    """
    x1, y1, x2, y2 = roi
    for b in boxes:
        words = "".join(re.findall(r"[\u4e00-\u9fff]", b.norm_text))
        if x1 <= b.cx <= x2 and y1 <= b.cy <= y2 and words in ("确定", "确认", "確定", "確認", "好的"):
            return b
    return None


def is_probability_info_popup(
    image: np.ndarray,
    boxes: list[OCRBox],
    vision: ScreenVision,
) -> bool:
    """
    判斷是否為純『獎勵掉落機率說明』資訊彈窗（例如大艦隊補給包說明寫『少量鑽石0.20%』）：
    僅在明確含機率說明文字，且沒有任何確定/確認/購買/兌換/花費/消耗/擴充/儲值按鈕或關鍵字時才回傳 True，
    絕不放行任何真正的消費確認視窗！
    """
    dialog_boxes = [b for b in boxes if 200 <= b.cx <= 1080 and 120 <= b.cy <= 620]
    if vision.ocr.find_first(image, KW["info_probability_popup"], boxes=dialog_boxes) is None:
        return False
    spend_or_confirm = (
        "確定", "確認", "購買", "兌換", "取消",
        "花費", "消耗", "擴充", "擴建", "儲值", "TWD", "NT$", "USD",
    )
    return vision.ocr.find_first(image, spend_or_confirm, boxes=dialog_boxes) is None


def is_oil_commission_confirm_dialog(
    image: np.ndarray,
    boxes: list[OCRBox],
    vision: ScreenVision,
) -> bool:
    """
    判斷是否為『本次委託需要花費 N 石油』的純石油委託出發確認彈窗：
    嚴格同時滿足：
    1. 中央彈窗明確包含「本次委託需要花費」且包含「石油」
    2. 不含任何鑽石/儲值/購買/擴充/付費關鍵字
    3. 彈窗內容區（y: 200..460, x: 320..960）無洋紅色鑽石圖示
    絕不放行任何真正的鑽石或付費視窗！
    """
    dialog_boxes = [b for b in boxes if 200 <= b.cx <= 1080 and 120 <= b.cy <= 620]
    if vision.ocr.find_first(image, ("本次委託需要花費",), boxes=dialog_boxes) is None:
        return False
    if vision.ocr.find_first(image, ("石油",), boxes=dialog_boxes) is None:
        return False
    forbidden = (
        "鑽石", "紅尖尖", "儲值", "購買鑽石", "擴充", "擴建",
        "解鎖", "貿易許可證", "換裝禮盒", "優惠禮包", "購買",
        "TWD", "NT$", "USD", "消耗鑽",
    )
    if vision.ocr.find_first(image, forbidden, boxes=dialog_boxes) is not None:
        return False
    if image.ndim >= 3 and image.shape[0] >= 480 and image.shape[1] >= 1000:
        # 僅掃描彈窗內文區（避開 y<=240 標題列右上角的紅色方形 X 關閉鈕）
        crop = image[265:460, 350:930]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gem_mask = cv2.inRange(hsv, np.array([158, 135, 135]), np.array([177, 255, 255]))
        if int(cv2.countNonZero(gem_mask)) >= 45:
            return False
    return True


def find_dorm_report_confirm(boxes: list[OCRBox]) -> OCRBox | None:
    """進後宅時的經驗結算「指揮官不在的 06:38:18 裡得到了充分的休息！」；「確定」在右下角，不在一般彈窗的位置."""
    if not any(text_matches(b.text, ("充分的休息", "的食物，獲得了")) and b.cx >= 700 and b.cy >= 420 for b in boxes):
        return None
    return next((b for b in boxes if b.norm_text == "确定" and b.cx >= 960 and b.cy >= 560), None)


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
    if is_probability_info_popup(image, boxes, vision):
        return None
    if is_oil_commission_confirm_dialog(image, boxes, vision):
        return None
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


class AccountLoginRequiredError(NavigationError):
    """遊戲帳號已登出，必須由玩家自己登入；程式不碰登入視窗."""


class GameUpdateRequiredError(NavigationError):
    """遊戲要下載更新，但超過玩家允許的大小或讀不到大小；不替玩家決定."""


class GameCrashedError(RuntimeError):
    """遊戲程序不見了（閃退）；由引擎重新開啟後再接著做."""


class GameMaintenanceError(NavigationError):
    """遊戲正在維護，現在進不去."""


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
        max_update_mb: float = 2000,
    ) -> None:
        self.device = device
        self.vision = vision
        self.package_name = package_name
        self.stop_on_dock_full = stop_on_dock_full
        self.save_error_screenshots = save_error_screenshots
        self.low_cpu_sleep_sec = max(0.5, low_cpu_sleep_sec)
        self.max_update_mb = max_update_mb
        self.last_screenshot: np.ndarray | None = None
        self._update_logged_at = 0.0
        self.reward_popups = 0  # 順手關掉的「獲得道具」窗數量，讓任務能如實回報領了幾次

    _game_pkg = ""  # 進到遊戲後才開始留意閃退；空字串代表不檢查
    _alive_checked_at = 0.0

    def _raise_if_game_crashed(self) -> None:
        """每 3 秒確認一次遊戲程序還在；連續兩次都不在才算閃退."""
        if not self._game_pkg or time.time() - self._alive_checked_at < 3:
            return
        if self.device.is_app_running(self._game_pkg) is False:
            self.device.sleep(1.0)
            if self.device.is_app_running(self._game_pkg) is False:
                raise GameCrashedError("遊戲閃退了")
        self._alive_checked_at = time.time()

    def capture(self) -> np.ndarray:
        self._raise_if_game_crashed()
        img = self.device.screenshot()
        self.last_screenshot = img
        return img

    def look(self) -> tuple[np.ndarray, list[OCRBox], ScreenState]:
        """截圖並判斷現在是哪個畫面（看懂畫面再行動的統一入口）."""
        img = self.capture()
        boxes = self.vision.ocr.scan(img)
        state = classify_screen(boxes)
        if state.screen is Screen.DESKTOP and self._game_pkg:
            raise GameCrashedError("遊戲已關閉，回到了模擬器桌面")
        return img, boxes, state

    def wait_for_screen(self, expected: Iterable[Screen], timeout: float = 8.0) -> ScreenState | None:
        """等到畫面變成預期的其中一種；途中遇到干擾彈窗會先處理。逾時回傳 None."""
        targets = frozenset(expected)
        deadline = time.time() + timeout
        while True:
            img, boxes, state = self.look()
            if state.screen in targets:
                return state
            if not self.vision.is_screen_dark(img) and self.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
            if time.time() >= deadline:
                logger.warning("等不到預期畫面 %s，目前是 %s", "/".join(t.value for t in targets), state)
                return None
            self.device.sleep(0.8)

    def tap_and_expect(
        self,
        pos: tuple[int, int],
        expected: Iterable[Screen],
        *,
        label: str,
        attempts: int = 2,
        timeout: float = 6.0,
    ) -> ScreenState | None:
        """點擊後確認畫面真的切換到預期頁；沒反應且畫面沒變時才重點一次."""
        targets = frozenset(expected)
        _, _, before = self.look()
        for attempt in range(attempts):
            self.device.tap(pos[0], pos[1], label=label if attempt == 0 else f"{label}(第{attempt + 1}次)")
            self.device.sleep(1.0)
            state = self.wait_for_screen(targets, timeout=timeout)
            if state is not None:
                return state
            _, _, now = self.look()
            if now.screen is not before.screen:
                logger.warning("點擊「%s」後到了非預期畫面 %s，不再重複點擊", label, now)
                return None
        return None

    def open_from_drawer(self, item: str | tuple[str, ...], expected: Iterable[Screen], *, label: str) -> bool:
        """母港左側快捷抽屜 -> 指定項目旁的『前往』-> 確認到達（比從出擊/生活區繞路少好幾步）."""
        # 從子頁退回來時抽屜常常還開著，直接用，不要關掉再打開
        if not self.return_to_main(stop_at_drawer=True):
            return False
        _, boxes, state = self.look()
        if state.screen is not Screen.DRAWER:
            if self.tap_and_expect(POS["main_shortcut_tab"], {Screen.DRAWER}, label="展開左側快捷抽屜") is None:
                return False
            _, boxes, state = self.look()
        if state.screen is not Screen.DRAWER:
            return False
        title = self.vision.ocr.find_first(self.last_screenshot, item, roi=(20, 230, 260, 640), boxes=boxes)
        if title is None:
            logger.warning("快捷抽屜裡找不到「%s」", label)
            return False
        go = [
            b for b in boxes
            if 400 <= b.cx <= 540 and -10 <= b.cy - title.cy <= 60 and b.norm_text in ("前往", "领取", "完成")
        ]
        if not go:
            logger.warning("快捷抽屜「%s」旁沒有前往按鈕", label)
            return False
        target = min(go, key=lambda b: abs(b.cy - title.cy - 20))
        return self.tap_and_expect((target.cx, target.cy), expected, label=f"抽屜前往{label}") is not None

    def open_from_main(self, label: str, pos: tuple[int, int], expected: Iterable[Screen]) -> bool:
        """從母港底部列進入子頁：優先點 OCR 讀到的按鈕，並確認真的到達."""
        if not self.return_to_main():
            return False
        _, boxes, state = self.look()
        if state.screen is not Screen.MAIN:
            return False
        hit = self.vision.ocr.find_first(self.last_screenshot, label, roi=ROI_REGIONS["bottom_bar"], boxes=boxes)
        return self.tap_and_expect(
            (hit.cx, hit.cy) if hit else pos, expected, label=f"進入{label}"
        ) is not None

    def cancel_dialog(self, image: np.ndarray, boxes: list[OCRBox]) -> bool:
        """關閉彈窗的安全作法：只點『取消』或紅 X，絕不點確定."""
        cancel = find_cancel_button(boxes, 440, 700)
        if cancel is not None:
            self.device.tap(cancel.cx, cancel.cy, label="取消彈窗")
            return True
        red_x = find_red_dialog_close_x(image)
        if red_x is not None:
            self.device.tap(red_x[0], red_x[1], label="關閉彈窗紅X")
            return True
        return False

    def confirm_dialogs(self, what: str, max_rounds: int = 4, stop_when: Callable[[list[Any]], bool] | None = None) -> str:
        """逐層處理確認彈窗；每次點確定前都先做鑽石檢查.

        stop_when：確認後接著跳出的視窗若符合條件，就留給呼叫的人處理（例如行動力補充），視為已確認.

        回傳 "none"（沒有彈窗）/ "confirmed"（已確認且彈窗關閉）/ "blocked"（危險、看不懂或關不掉）.
        """
        confirmed = False
        for _ in range(max_rounds):
            img, boxes, state = self.look()
            if state.screen is not Screen.DIALOG:
                return "confirmed" if confirmed else "none"
            if confirmed and stop_when is not None and stop_when(boxes):
                return "confirmed"
            danger = detect_dialog_gem_danger(img, boxes, self.vision)
            if danger is not None:
                logger.warning("「%s」的確認彈窗觸發零鑽石防護（%s），取消", what, danger)
                self.cancel_dialog(img, boxes)
                return "blocked"
            ok = find_confirm_button(boxes, ROI_REGIONS["dialog_buttons"])
            if ok is None:
                self.cancel_dialog(img, boxes)
                return "blocked"
            self.device.tap(ok.cx, ok.cy, label=f"確認{what}")
            self.device.sleep(1.2)
            confirmed = True
        return "blocked"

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

    def _count_bottom_bar_hits(self, image: np.ndarray, boxes: list[OCRBox]) -> int:
        bx1, by1, bx2, by2 = ROI_REGIONS["bottom_bar"]
        bottom_boxes = [b for b in boxes if bx1 <= b.cx <= bx2 and by1 <= b.cy <= by2]
        hits = 0
        for kw in KW["main_bottom_markers"]:
            if self.vision.ocr.find_first(image, kw, boxes=bottom_boxes) is not None:
                hits += 1
        return hits

    def is_dorm_page(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否位於後宅介面（右上角『目前樓層』為付費開二層按鈕，嚴禁當回主頁點）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        return self.vision.ocr.find_first(image, KW["dorm_markers"], boxes=scanned) is not None

    def is_living_overlay(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否開啟母港『生活區』彈窗（右側有『養成計劃 / 宿舍計劃 / 島嶼計劃』，排除學院地圖）."""
        # 選單卡片上也印有 ACADEMY / DORM 英文，不能用單一關鍵字排除學院地圖
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        return classify_screen(scanned).screen is Screen.LIVING

    def is_interactive_room(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否卡在 3D 角色互動房間（右上角『隱藏』且無底部母港導航列）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        if self.is_dorm_page(image, scanned):
            return False
        top_right = [b for b in scanned if b.cx >= 1050 and b.cy <= 100]
        if self.vision.ocr.find_first(image, KW["interactive_room_markers"], boxes=top_right) is None:
            return False
        return self._count_bottom_bar_hits(image, scanned) == 0

    def is_battle_menu(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否位於『出擊』入口頁（排除同樣含底部列的主線章節地圖頁）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        if self.is_main_page(image, scanned):
            return False
        # 主線章節地圖頁（含底部『作戰檔案/每日任務/委託任務/演習』）不是出擊入口頁
        for b in scanned:
            if b.norm_text in ("上一章", "下一章", "stage"):
                return False
            if b.text.startswith("第") and "章" in b.text:
                return False
        # 出擊入口頁必須至少看到「主線」或「大型作戰」卡片之一
        if self.vision.ocr.find_first(image, ("主線", "大型作戰"), boxes=scanned) is None:
            return False
        hits = 0
        for kw in KW["battle_menu_markers"]:
            if self.vision.ocr.find_first(image, kw, boxes=scanned) is not None:
                hits += 1
                if hits >= 2:
                    return True
        return False

    def is_pause_dialog(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否停留在戰鬥『暫停 PAUSE』彈窗（含『繼續戰鬥』與『退出戰鬥』）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        return (
            self.vision.ocr.find_first(image, ("繼續戰鬥",), boxes=scanned) is not None
            and self.vision.ocr.find_first(image, ("退出戰鬥",), boxes=scanned) is not None
        )

    def is_in_battle(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否正在自動戰鬥畫面中（左上角有『停止自律 / 自律戰鬥』，右上角為『暫停 ||』）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        if self.is_pause_dialog(image, scanned):
            return False
        top_left = [b for b in scanned if b.cx <= 280 and b.cy <= 110]
        return self.vision.ocr.find_first(image, KW["in_battle_hud"], boxes=top_left) is not None

    def is_main_page(self, image: np.ndarray, boxes: list[OCRBox] | None = None) -> bool:
        """判斷目前是否在母港主頁（嚴格驗證底部導航列，排除公告/簽到/後宅/生活區/3D互動房/子頁）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(image)
        return classify_screen(scanned).screen is Screen.MAIN

    def _open_game_from_desktop(self, boxes: list[OCRBox]) -> None:
        """在模擬器桌面只點「碧藍航線」圖示，找不到就等；執行到一半回到桌面代表遊戲關閉了."""
        if self._game_pkg:
            raise GameCrashedError("遊戲已關閉，回到了模擬器桌面")
        icon = next((b for b in boxes if b.norm_text == normalize_text("碧藍航線")), None)
        if icon is None:
            logger.info("在模擬器桌面，還沒看到碧藍航線圖示，先等待")
            return
        logger.info("在模擬器桌面，點擊碧藍航線圖示啟動")
        self.device.tap(icon.cx, max(40, icon.cy - 45), label="桌面啟動碧藍航線")
        self.device.sleep(4.0)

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
        state = classify_screen(scanned)

        # 模擬器桌面到處是廣告圖示（「遊戲儲值」還會被當成付費視窗），這裡只准點碧藍航線
        if state.screen is Screen.DESKTOP:
            self._open_game_from_desktop(scanned)
            return True

        # 0. 最高優先：全域零鑽石消耗防呆（絕不點擊任何消耗鑽石/擴建/儲值視窗的確定！）
        gem_reason = detect_dialog_gem_danger(image, scanned, self.vision)
        if gem_reason is not None:
            logger.error("【零鑽石防護攔截】偵測到疑似消耗鑽石/付費視窗（%s），立即自動取消！", gem_reason)
            self.save_debug_screenshot("gem_guard_blocked", image)
            # 僅比對真正的按鈕文字（絕不讓「否」子字串誤命中「是否花費 100 鑽石購買 3000 物資」內文！）
            cancel = find_cancel_button(scanned, 460, 620)
            if cancel is not None:
                self.device.tap(cancel.cx, cancel.cy, label="零鑽石防護-取消")
            else:
                red_x = find_red_dialog_close_x(image)
                if red_x is not None:
                    self.device.tap(red_x[0], red_x[1], label="零鑽石防護-關閉紅X")
                else:
                    x_btn = next(
                        (b for b in scanned if b.norm_text in ("x", "×", "✕") and 760 <= b.cx <= 980 and 120 <= b.cy <= 280),
                        None,
                    )
                    if x_btn is not None:
                        self.device.tap(x_btn.cx, x_btn.cy, label="零鑽石防護-關閉X")
                    elif state.screen in BACKABLE_SCREENS:
                        # 整頁商店（不是彈窗）：下方空白其實是商品，只能從左上角離開
                        self.device.tap(*POS["top_back"], label="零鑽石防護-離開頁面")
                    else:
                        self.device.tap(*POS["safe_blank"], label="零鑽石防護-關閉")
            # 若此鑽石彈窗本身是「船塢已滿/擴充船塢」，先安全取消後再拋出 DockFullError 讓引擎自動整理船塢
            dialog_boxes = [b for b in scanned if 200 <= b.cx <= 1080 and 120 <= b.cy <= 620]
            if self.stop_on_dock_full and self.vision.ocr.find_first(image, KW["dock_full"], boxes=dialog_boxes) is not None:
                raise DockFullError("偵測到船塢已滿（已安全取消擴充鑽石彈窗），交由船塢整理流程處理。")
            return True

        # 0b. 純掉落機率說明視窗（例如大艦隊補給包『少量鑽石0.20%』，無確定/購買按鈕）-> 點右上紅 X 關閉
        if is_probability_info_popup(image, scanned, self.vision):
            logger.info("關閉獎勵掉落機率說明視窗（非消費彈窗）")
            red_x = find_red_dialog_close_x(image)
            if red_x is not None:
                self.device.tap(red_x[0], red_x[1], label="關閉機率說明紅X")
            else:
                x_btn = next(
                    (b for b in scanned if b.norm_text in ("x", "×", "✕") and 760 <= b.cx <= 980 and 120 <= b.cy <= 280),
                    None,
                )
                if x_btn is not None:
                    self.device.tap(x_btn.cx, x_btn.cy, label="關閉機率說明X")
                else:
                    self.device.tap(889, 194, label="關閉機率說明紅X")
            return True

        # 0b2. 後宅經驗結算：蓋住整個後宅，不按「確定」哪裡都去不了
        dorm_ok = find_dorm_report_confirm(scanned)
        if dorm_ok is not None:
            logger.info("關閉後宅經驗結算")
            self.device.tap(dorm_ok.cx, dorm_ok.cy, label="關閉後宅經驗結算")
            return True

        # 0c. 戰鬥暫停彈窗（絕不卡死或亂點退出；點『繼續戰鬥』讓自動作戰跑完）
        if self.is_pause_dialog(image, scanned):
            resume = self.vision.ocr.find_first(image, ("繼續戰鬥",), boxes=scanned)
            if resume is not None:
                logger.info("偵測到戰鬥暫停彈窗，自動點擊『繼續戰鬥』")
                self.device.tap(resume.cx, resume.cy, label="繼續戰鬥")
                self.device.sleep(1.0)
                return True

        # 0c2. 帳號已登出：不填帳密，也絕不點「遊客登入／註冊」，停下來請玩家自己登入
        # （不存截圖：視窗可能已帶出玩家的手機號）
        if state.screen is Screen.ACCOUNT_LOGIN:
            raise AccountLoginRequiredError("遊戲帳號已登出，請先在模擬器手動登入遊戲，再重新執行")

        # 0c3. 遊戲更新：只在玩家允許的大小內按確定，下載中只等待、不點畫面
        if state.screen is Screen.UPDATE_PROMPT:
            size = read_update_size_mb(scanned)
            ok = find_confirm_button(scanned)
            if size is None or ok is None or size > self.max_update_mb:
                shown = "大小讀不到" if size is None else f"{size:.0f}MB"
                raise GameUpdateRequiredError(
                    f"遊戲需要更新（{shown}，自動下載上限 {self.max_update_mb:.0f}MB），請先手動更新，或調高上限後再執行"
                )
            logger.info("遊戲需要更新（%.0fMB），開始下載", size)
            self.device.tap(ok.cx, ok.cy, label="更新遊戲-確定")
            self.device.sleep(3.0)
            return True
        if state.screen is Screen.UPDATING:
            now = time.time()
            if now - self._update_logged_at >= 15:
                self._update_logged_at = now
                logger.info("遊戲更新中，等待完成：%s", state.evidence[0])
            self.device.sleep(3.0)
            return True

        # 0c4. 維護公告：維護中就停下來說明；還沒開始或已經結束的公告關掉後照常進遊戲
        if state.screen is Screen.MAINTENANCE:
            window = read_maintenance_window(scanned)
            now_tw = datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
            if window is None:
                raise GameMaintenanceError("遊戲正在維護，請等維護結束後再執行")
            if window[0] <= now_tw < window[1]:
                raise GameMaintenanceError(
                    f"遊戲正在維護（{window[0]:%m/%d %H:%M}～{window[1]:%m/%d %H:%M}，台灣時間），請等維護結束後再執行"
                )
            logger.info("維護公告的時間不是現在，關閉後繼續")
            self.device.tap(957, 163, label="關閉維護公告")
            self.device.sleep(1.5)
            return True

        # 0c5. 每天第一次進編隊的「自律戰鬥注意事項」：只有「知道了」一個按鈕，按了才能出擊
        if find_text(scanned, "自律戰鬥時可能", (340, 200, 940, 280)) is not None:
            known = find_text(scanned, "知道了", (520, 480, 760, 570))
            if known is not None:
                logger.info("關閉自律戰鬥注意事項")
                self.device.tap(known.cx, known.cy, label="自律戰鬥注意事項-知道了")
                self.device.sleep(1.0)
                return True

        # 0d. 遊戲待機畫面（只剩時鐘）：點一下喚醒，原本的畫面會回來
        if state.screen is Screen.STANDBY:
            logger.info("遊戲在待機畫面，點一下喚醒")
            self.device.tap(*POS["center"], label="喚醒待機畫面")
            self.device.sleep(1.0)
            return True

        # 0d2. 劇情對話：按跳過；接著若問要不要跳過，確認前一樣先做鑽石檢查
        # 出現選項時不能亂選也跳不過去，留給各任務決定
        skip = find_story_skip(scanned)
        if skip is not None and not read_story_choices(image, scanned):
            logger.info("出現劇情對話，跳過")
            self.device.tap(*skip, label="跳過劇情")
            self.device.sleep(1.2)
            _, asked, _ = self.look()
            if any(text_matches(b.text, ("跳過",)) and b.cy > 150 for b in asked):
                self.confirm_dialogs("跳過劇情")
            return True

        # 0e. 活動匯總是整頁：頁內也有『活動簽到』，點空白關不掉，必須按左上返回
        if state.screen is Screen.EVENT_HUB:
            logger.info("偵測到活動匯總頁，點左上返回")
            self.device.tap(*POS["top_back"], label="活動匯總-返回")
            return True

        # 1. 船塢已滿保護
        if self.vision.ocr.find_first(image, KW["dock_full"], boxes=scanned) is not None:
            self.save_debug_screenshot("dock_full", image)
            # 這個視窗只有「整理／拓展／強化」和紅 X；不先關掉，接著去整理船塢時又會看到它
            closed = self.cancel_dialog(image, scanned)
            if closed:
                self.device.sleep(1.0)
            if self.stop_on_dock_full:
                raise DockFullError("偵測到船塢已滿！為避免卡死或誤操作，已安全停止當前出擊任務。")
            if closed:
                logger.warning("偵測到船塢已滿提示，已關閉")
                return True

        # 2. 網路斷線重連
        if self.vision.ocr.find_first(image, KW["reconnect"], boxes=scanned) is not None:
            logger.warning("偵測到連線中斷/網路異常彈窗，嘗試點擊重連...")
            btn = find_confirm_button(scanned)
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
        ann_hit = self.vision.ocr.find_first(image, KW["announcement"], boxes=scanned)
        if ann_hit is not None:
            logger.info("關閉遊戲公告彈窗（命中：%s）", ann_hit.text)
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
            if any(text_matches(b.text, ("獲得道具",)) for b in scanned):
                self.reward_popups += 1
            self.device.tap(*POS["safe_blank"], label="點擊空白處繼續")
            return True

        # 活動總覽頁的左側分頁也有「每月簽到」字樣，但它是整頁而非彈窗：
        # 點下方空白只會點到「敬請期待」卡片而無限循環，必須用右上角房子回母港。
        if self.vision.ocr.find_first(image, KW["event_list_page"], boxes=scanned) is not None:
            logger.info("偵測到活動總覽頁，點右上角回母港")
            self.device.tap(*POS["top_home"], label="活動總覽-回主頁")
            return True

        if state.screen is Screen.CHECKIN:
            logger.info("處理每日簽到彈窗")
            btn = self.vision.ocr.find_first(image, KW["claim_all"], boxes=scanned)
            if btn:
                self.device.tap(btn.cx, btn.cy, label="領取簽到")
            else:
                self.device.tap(*POS["safe_blank"], label="關閉簽到彈窗")
            return True

        return False

    def ensure_game_ready(self, auto_start: bool = True, timeout_sec: int = 90) -> None:
        """確保碧藍航線在前景且已進入可操作狀態（母港或大世界），之後開始留意閃退."""
        self._game_pkg = ""
        # 沒有替玩家開遊戲時，設定的套件名稱不一定是實際在跑的那個，就不判斷閃退
        pkg = self.device.start_app(self.package_name) if auto_start else ""
        if auto_start:
            self.device.sleep(3.0)
        self._wait_until_in_game(auto_start, timeout_sec, pkg)
        self._game_pkg, self._alive_checked_at = pkg or "", time.time()

    def _wait_until_in_game(self, auto_start: bool, timeout_sec: int, pkg: str) -> None:

        deadline = time.time() + timeout_sec
        unknown_streak = 0
        update_progress: tuple[str, ...] | None = None
        title_taps = back_taps = 0
        last_back: ScreenState | None = None
        restarted = False
        while time.time() < deadline:
            img = self.capture()
            if self.vision.is_screen_dark(img):
                # 待機畫面偏暗，仍要辨識；真正全黑的過場不會有文字
                boxes = self.vision.ocr.scan(img)
                if classify_screen(boxes).screen is not Screen.STANDBY:
                    self.device.sleep(2.0)
                    continue
            else:
                boxes = self.vision.ocr.scan(img)
            state = classify_screen(boxes)
            logger.debug("啟動檢查：目前畫面 %s", state)
            if state.screen in (Screen.UPDATE_PROMPT, Screen.UPDATING) and state.evidence != update_progress:
                # 進度有在動就繼續等（更新後還要重新載入，多留一點時間）；停住不動才會逾時
                update_progress = state.evidence
                deadline = max(deadline, time.time() + max(timeout_sec, 180))
            if state.screen is Screen.LOGIN:
                title_taps += 1
                if title_taps > 6 and auto_start and not restarted:
                    # 遊戲開著時若伺服器改版，標題畫面怎麼點都進不去，重開才會跳出更新
                    logger.warning("標題畫面點了 %d 次仍進不去，重新啟動遊戲一次", title_taps - 1)
                    restarted = True
                    self.device.restart_app(self.package_name)
                    self.device.sleep(5.0)
                    deadline = max(deadline, time.time() + timeout_sec)
                    continue
            if self.is_main_page(img, boxes):
                logger.info("已確認進入碧藍航線母港主頁")
                return
            # 若已經在大世界主畫面，也視為遊戲就緒
            if state.screen in (Screen.OPSI_MAP, Screen.OPSI_OVERVIEW, Screen.OPSI_PORT):
                logger.info("遊戲目前位於大型作戰介面，已就緒")
                return
            if self.handle_common_popups(img, boxes):
                self.device.sleep(1.5)
                continue
            if self.is_dorm_page(img, boxes):
                logger.info("偵測到啟動時停留在後宅，點擊左上角黃色返回鍵回母港")
                self.device.tap(*POS["dorm_back"], label="後宅左上返回")
                self.device.sleep(1.5)
                continue
            if self.is_living_overlay(img, boxes):
                logger.info("偵測到啟動時停留在生活區彈窗，點擊左側安全區關閉")
                self.device.tap(*POS["living_dismiss"], label="關閉生活區彈窗")
                self.device.sleep(1.2)
                continue
            if self.is_interactive_room(img, boxes):
                logger.info("偵測到啟動時停留在角色互動房，點擊左上安全牆面推進對話")
                self.device.tap(*POS["room_blank"], label="互動房點空白推進對話")
                self.device.sleep(1.2)
                continue
            # 若啟動時遊戲已停在出擊頁或其他子頁面（大艦隊/科研/商店/每日/主線等），先返回母港
            top_bar_boxes = [b for b in boxes if b.cy <= 90]
            if (
                state.screen in BACKABLE_SCREENS
                or self.is_battle_menu(img, boxes)
                or self.vision.ocr.find_first(img, ("MAX:", "TASKLIST"), boxes=top_bar_boxes) is not None
            ):
                back_taps = back_taps + 1 if state == last_back else 1
                last_back = state
                if back_taps > 3 and self.cancel_dialog(img, boxes):
                    logger.warning("在%s點返回 %d 次都沒反應，改按取消關閉上層視窗", state, back_taps - 1)
                    self.device.sleep(1.2)
                    continue
                logger.info("啟動時停留在%s，點擊左上角返回鍵回母港", state)
                self.device.tap(*POS["top_back"], label="子頁面返回母港")
                self.device.sleep(1.5)
                continue
            if self._leave_overlay(img, boxes, state):
                continue
            # 認不出畫面時，先確定前景真的是遊戲才點；在桌面或別的 App 上亂點會點開廣告
            if pkg:
                front = self.device.get_foreground_package()
                if front and pkg not in front:
                    logger.info("前景不是碧藍航線，重新把遊戲叫到前面")
                    self.device.start_app(self.package_name)
                    self.device.sleep(3.0)
                    continue
            # 啟動初期可能停在標題動畫：先輕點下方安全區，連續幾次都認不出來就改按返回
            unknown_streak += 1
            if unknown_streak % 4 == 0:
                logger.info("連續 %d 次認不出畫面，改按左上返回", unknown_streak)
                self.device.tap(*POS["top_back"], label="不明畫面-左上返回")
            else:
                self.device.tap(*POS["safe_blank"], label="啟動過場點擊")
            self.device.sleep(2.5)

        self.save_debug_screenshot("game_start_timeout")
        if update_progress is not None:
            raise NavigationError(f"遊戲更新沒有在時間內完成（最後進度：{update_progress[0]}）")
        if title_taps > 6:
            raise NavigationError("一直停在標題畫面，可能正在維護或網路異常，請先手動確認能進入遊戲")
        raise NavigationError(f"等待碧藍航線進入主頁超過 {timeout_sec} 秒")

    def ensure_auto_battle(self, boxes: list[OCRBox]) -> bool:
        """
        自律被關掉時重新打開；有點擊回傳 True。
        左上角文字是「按下去會做的事」：顯示「停止自律」代表正在自動，「自律戰鬥」代表已關閉。
        """
        off = next((b for b in boxes if b.cx <= 280 and b.cy <= 110 and text_matches(b.text, ("自律戰鬥",))), None)
        if off is None:
            return False
        logger.info("自律戰鬥是關閉的，重新打開")
        self.device.tap(off.cx, off.cy, label="打開自律戰鬥")
        return True

    def wait_out_battle(self, boxes: list[OCRBox], max_looks: int = 100) -> bool:
        """待在戰鬥畫面直到戰鬥結束；期間只會打開自律，不碰暫停與返回。逾時回傳 False."""
        logger.info("目前在戰鬥中，等待自動戰鬥結束...")
        for _ in range(max_looks):  # 每次約 3 秒，一場戰鬥上限 3 分鐘
            self.ensure_auto_battle(boxes)
            self.device.sleep(2.5)
            _, boxes, state = self.look()
            if state.screen is not Screen.BATTLE:
                return True
        logger.warning("等待戰鬥結束逾時")
        return False

    def _leave_overlay(self, img: np.ndarray, boxes: list[OCRBox], state: ScreenState) -> bool:
        """離開蓋在上層的畫面（抽屜、彈窗、戰鬥中、結算）；有處理回傳 True."""
        if state.screen is Screen.DRAWER:
            logger.info("快捷抽屜開著，點右側關閉")
            self.device.tap(*POS["shortcut_dismiss"], label="關閉快捷抽屜")
            self.device.sleep(1.0)
            return True
        if state.screen is Screen.BATTLE:
            self.wait_out_battle(boxes)
            return True
        if state.screen is Screen.COMMISSION_RESULT:
            self.device.tap(*POS["safe_blank"], label="關閉委託結算")
            self.device.sleep(1.5)
            return True
        if state.screen is Screen.BATTLE_RESULT:
            ok = self.vision.ocr.find_first(img, KW["confirm"], roi=(980, 600, 1280, 720), boxes=boxes)
            pos = (ok.cx, ok.cy) if ok is not None else POS["safe_blank"]
            self.device.tap(*pos, label="關閉戰鬥結算")
            self.device.sleep(1.5)
            return True
        if (state.is_dialog or state.screen is Screen.FILTER) and self.cancel_dialog(img, boxes):
            logger.info("為了返回母港，取消上層彈窗：%s", state)
            self.device.sleep(1.2)
            return True
        return False

    def return_to_main(self, max_steps: int = 12, *, stop_at_drawer: bool = False) -> bool:
        """從任意子頁面或大型作戰安全返回母港主頁（stop_at_drawer：母港的快捷抽屜開著也算到了，不關掉它）."""
        state: ScreenState | None = None
        for step in range(max_steps):
            img = self.capture()
            if self.vision.is_screen_dark(img):
                boxes = self.vision.ocr.scan(img)
                if classify_screen(boxes).screen is not Screen.STANDBY:
                    self.device.sleep(1.5)
                    continue
            else:
                boxes = self.vision.ocr.scan(img)
            state = classify_screen(boxes)
            if stop_at_drawer and state.screen is Screen.DRAWER:
                return True
            if self.is_main_page(img, boxes):
                logger.debug("已回到母港主頁（耗時 %d 步）", step)
                return True

            if self.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                continue

            # 若有「確定」退出彈窗（例如離開大世界「需要暫時離開大型作戰嗎？」），須經零鑽石防護檢查
            confirm = self.vision.ocr.find_first(
                img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes
            )
            if confirm and self.vision.ocr.find_first(img, ("離開", "返回", "退出"), boxes=boxes):
                if detect_dialog_gem_danger(img, boxes, self.vision) is None:
                    self.device.tap(confirm.cx, confirm.cy, label="確認返回")
                    self.device.sleep(1.5)
                    continue

            # 其他彈窗（退役/拆解/研發確認等）底下的返回鍵點不到，要先取消；抽屜與結算同理
            if state.screen is not Screen.BATTLE and self._leave_overlay(img, boxes, state):
                continue

            # 若卡在大世界 G.M. 系統，先點左上「退出G.M.系統」回作戰總覽
            gm_exit = self.vision.ocr.find_first(img, ("退出G.M.系統", "退出GM系統"), boxes=boxes)
            if gm_exit is not None:
                self.device.tap(gm_exit.cx, gm_exit.cy, label="退出G.M.系統")
                self.device.sleep(1.2)
                continue

            # 若目前正在戰鬥畫面中，嚴禁點擊 (1234, 34)（那是暫停 ||）或 (58, 48)（停止自律）！
            if self.is_in_battle(img, boxes):
                self.wait_out_battle(boxes)
                continue

            # 後宅嚴禁點擊右上角 (1234, 34)（那是「目前樓層 1F ⇄」，會跳出 500 鑽石開二層彈窗！）
            if self.is_dorm_page(img, boxes):
                logger.info("目前在後宅，強制點擊左上角黃色 < 返回鍵 (%s) 離開", POS["dorm_back"])
                self.device.tap(*POS["dorm_back"], label="後宅左上返回")
                self.device.sleep(1.5)
                continue

            # 生活區半透明彈窗：點左側安全邊緣關閉，嚴禁誤點右側「養成計劃 / 宿舍計劃」
            if self.is_living_overlay(img, boxes):
                logger.info("偵測到生活區彈窗，點擊左側安全區關閉")
                self.device.tap(*POS["living_dismiss"], label="關閉生活區彈窗")
                self.device.sleep(1.2)
                continue

            # 3D 角色互動房間（右上角有「隱藏」、對話開啟時無返回鍵）：點左上安全牆面推進對話直到返回鍵出現
            if self.is_interactive_room(img, boxes):
                back_btn = self.vision.find_button(img, template_name="btn_back")
                if back_btn:
                    self.device.tap(back_btn.cx, back_btn.cy, label="互動房返回")
                else:
                    logger.info("偵測到 3D 角色互動房，點擊安全牆面 (%s) 結束對話以顯示返回鍵", POS["room_blank"])
                    self.device.tap(*POS["room_blank"], label="互動房點空白推進對話")
                self.device.sleep(1.2)
                continue

            # 若左上角明確出現『返回』文字鈕（如 3D 角色互動房對話結束後右上是設定齒輪），直接點擊它，絕不誤開右側設定！
            top_left_boxes = [b for b in boxes if b.cx <= 220 and b.cy <= 100]
            ret_btn = self.vision.ocr.find_first(img, ("返回",), boxes=top_left_boxes)
            if ret_btn is not None:
                self.device.tap(ret_btn.cx, ret_btn.cy, label="左上返回文字鈕")
                self.device.sleep(1.2)
                continue

            # 優先使用左上角返回鍵（避免不明頁面誤觸右上功能鈕）；奇數步再嘗試回主頁圖示/右上房子
            if step % 2 == 0:
                back_btn = self.vision.find_button(img, template_name="btn_back")
                if back_btn:
                    self.device.tap(back_btn.cx, back_btn.cy, label="返回鍵")
                else:
                    self.device.tap(*POS["top_back"], label="左上返回")
            else:
                home_btn = self.vision.find_button(img, template_name="btn_home")
                if home_btn:
                    self.device.tap(home_btn.cx, home_btn.cy, label="回主頁圖示")
                else:
                    self.device.tap(*POS["top_home"], label="右上回主頁")
            self.device.sleep(1.2)

        self.save_debug_screenshot("return_main_failed")
        logger.warning("嘗試 %d 步仍未能完全確認回到母港主頁（最後畫面：%s）", max_steps, state)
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
            state = classify_screen(full_boxes)
            if not state.allows_blind_tap:
                logger.warning("找不到 [%s]，且目前畫面是 %s，不使用固定座標盲點", label, state)
                return None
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
        """從母港點擊『出擊』並驗證已進入出擊選擇畫面."""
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
        if hit is None:
            return False
        deadline = time.time() + 6.0
        while time.time() < deadline:
            self.device.sleep(1.2)
            img = self.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)
            if self.is_battle_menu(img, boxes):
                return True
            if self.handle_common_popups(img, boxes):
                continue
        self.save_debug_screenshot("battle_menu_enter_failed")
        logger.warning("點擊『出擊』後未確認進入出擊選擇頁，已中止避免誤點")
        return False

    def wait_battle_finish(self, timeout_sec: int = 240, *, expect_continuous: bool = False) -> bool:
        """
        等待一場戰鬥（或連續自動作戰）結束並自動點過結算畫面（低 CPU 輪詢）。
        當 expect_continuous=True（如困難 11-4 自動 3 次連刷）時，不會在第一個『確認』就提前返回，
        而是持續等待直到真正回到主線章節地圖/母港/再次前往畫面，避免過場期間誤判並狂按暫停。
        """
        logger.info("等待戰鬥與結算完成（最長 %d 秒，連續作戰=%s）...", timeout_sec, expect_continuous)
        deadline = time.time() + timeout_sec
        saw_result = False
        saw_battle = False
        page_streak = 0
        stalled = 0
        not_started_since = time.time()
        while time.time() < deadline:
            self.device.sleep(self.low_cpu_sleep_sec)
            img = self.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)
            state = classify_screen(boxes)

            if state.screen is Screen.BATTLE:
                saw_battle, page_streak, stalled = True, 0, 0
                self.ensure_auto_battle(boxes)
                continue
            if expect_continuous:
                leave = find_auto_summary_leave(boxes)
                if leave is not None:
                    logger.info("連續作戰結束（遊戲顯示合計獲得獎勵）")
                    self.device.tap(leave.cx, leave.cy, label="離開合計獲得獎勵")
                    self.device.sleep(1.5)
                    return True
                # 連續作戰時遊戲會自己跳過結算；多點一下會中斷自動作戰，停留多次才介入
                if self.vision.ocr.find_first(img, KW["continue_tap"], boxes=boxes) is not None:
                    stalled += 1
                    if stalled < 4 and detect_dialog_gem_danger(img, boxes, self.vision) is None:
                        saw_result = True
                        continue
                else:
                    stalled = 0
            # 連續兩次看到戰鬥以外的一般頁面，就是真的離開戰鬥了（不必等逾時）
            if state.screen is Screen.MAIN or state.screen in BACKABLE_SCREENS - {Screen.SUBPAGE}:
                page_streak += 1
                left_battle = state.screen is not Screen.FORMATION and (saw_battle or saw_result)
                if page_streak >= 2 and left_battle and not expect_continuous:
                    logger.info("戰鬥已結束，回到 %s", state)
                    return True
                if not (saw_battle or saw_result) and time.time() - not_started_since > 30:
                    logger.warning("按下出擊 30 秒後仍停在 %s，戰鬥沒有開始", state)
                    self.save_debug_screenshot("battle_not_started", img)
                    return False
                if state.screen is Screen.FORMATION:
                    continue
            else:
                page_streak = 0

            # 檢查異常彈窗（含船塢已滿、戰鬥暫停繼續）
            if self.handle_common_popups(img, boxes):
                if not self.is_pause_dialog(img, boxes):
                    saw_result = True
                continue

            # 戰鬥結算常見確認按鈕
            confirm = find_confirm_button(boxes)
            if confirm is not None and detect_dialog_gem_danger(img, boxes, self.vision) is None:
                logger.info("偵測到戰鬥結算確認按鈕，點擊繼續")
                self.device.tap(confirm.cx, confirm.cy, label="結算確認")
                saw_result = True
                self.device.sleep(1.5)
                if expect_continuous:
                    continue
                # 單場模式：再檢查一次是否仍有下一層結算或再次前往
                img2 = self.capture()
                boxes2 = self.vision.ocr.scan(img2)
                if find_confirm_button(boxes2) is None:
                    return True
                continue

            # 連續作戰模式下，若已出現明顯回到主線章節地圖 / 母港 / 再次前往，才判定全部完成
            if saw_result:
                on_campaign_map = any(
                    (b.text.startswith("第") and "章" in b.text) or b.norm_text in ("上一章", "下一章")
                    for b in boxes
                )
                on_done_screen = (
                    self.is_main_page(img, boxes)
                    or on_campaign_map
                    or self.vision.ocr.find_first(img, KW["go_again"], boxes=boxes) is not None
                    or self.vision.ocr.find_first(img, KW["quick_battle"], boxes=boxes) is not None
                    or self.vision.ocr.find_first(img, KW["opsi_overview"], boxes=boxes) is not None
                )
                if on_done_screen and not self.is_in_battle(img, boxes):
                    return True

        self.save_debug_screenshot("battle_timeout")
        logger.warning("等待戰鬥結算逾時（%d 秒）", timeout_sec)
        return False
