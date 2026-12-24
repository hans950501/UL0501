"""船塢強化/退役流程的回歸測試：畫面文字取自實機 OCR 結果."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from al_bot.game.navigator import GameNavigator
from al_bot.game.screen import Screen
from al_bot.game.tasks.dock_cleanup import (
    DockCleanupTask,
    classify_card_frame,
    high_rarity_equipment_selected,
    read_dock_capacity,
    read_enhance_state,
    read_selected_count,
)
from al_bot.vision.matcher import ScreenVision
from al_bot.vision.ocr import OCRBox, OCREngine
from al_bot.vision.text_norm import normalize_text


def box(text: str, cx: int, cy: int, hw: int = 40, hh: int = 12) -> OCRBox:
    return OCRBox(text, normalize_text(text), 0.99, cx - hw, cy - hh, cx + hw, cy + hh)


HOME = [box("船塢", 145, 26), box("船塢容量：304/310", 500, 30), box("一鍵退役", 800, 675)]
CONFIRM = [box("訊息", 230, 90), box("可獲得", 220, 650), box("取消", 760, 645), box("確定", 1000, 645)]
DISMANTLE = [
    box("請選擇需要拆解的裝備", 400, 520), box("SSR", 420, 610, hw=20), box("取消", 620, 610), box("確定", 900, 610),
]
MATERIAL = [box("將獲得以下材料", 640, 150), box("取消", 500, 560), box("確定", 780, 560)]
REWARD = [box("獲得道具", 640, 200)]


class _ScriptDevice:
    """每點一次就換到下一個畫面；模擬遊戲的連續視窗."""

    def __init__(self, screens: list[list[OCRBox]], image: np.ndarray | None = None) -> None:
        self.screens = screens
        self.index = 0
        self.taps: list[str] = []
        self.image = image if image is not None else np.zeros((720, 1280, 3), dtype=np.uint8)

    def screenshot(self) -> np.ndarray:
        return self.image

    def tap(self, x, y, *, label="", **kwargs):
        self.taps.append(label)
        self.index = min(self.index + 1, len(self.screens) - 1)
        return x, y

    def sleep(self, sec) -> None:
        pass


def run_settle(screens, *, image=None, keep_rules=None) -> tuple[str, list[str]]:
    dev = _ScriptDevice(screens, image)

    class _OCR(OCREngine):
        def scan(self, image, roi=None, min_confidence=None):
            return list(dev.screens[dev.index])

    vision = ScreenVision()
    vision.ocr = _OCR()
    nav = GameNavigator(dev, vision, save_error_screenshots=False)  # type: ignore[arg-type]
    task = DockCleanupTask(nav, {})
    result = task._settle_dialogs({Screen.RETIRE_SELECT}, keep_rules=keep_rules or {}, what="退役")
    return result, dev.taps


class DockFlowTests(unittest.TestCase):
    def test_retire_walks_through_every_follow_up_window(self) -> None:
        """退役確認後還有 獲得道具 -> 拆解選擇 -> 將獲得材料 -> 獲得道具，全部處理完才算完成."""
        result, taps = run_settle([CONFIRM, REWARD, DISMANTLE, MATERIAL, REWARD, HOME])
        self.assertEqual(result, "done")
        self.assertEqual(len(taps), 5)

    def test_no_window_is_reported_as_nothing(self) -> None:
        self.assertEqual(run_settle([HOME]), ("nothing", []))

    def test_unresponsive_window_is_stuck_not_success(self) -> None:
        result, taps = run_settle([MATERIAL])
        self.assertEqual(result, "stuck")
        self.assertLessEqual(len(taps), 4)

    def test_gem_window_is_cancelled(self) -> None:
        gem = [box("訊息", 388, 196), box("是否花費200鑽石擴充船塢？", 640, 345), box("取消", 490, 506), box("確定", 790, 506)]
        result, taps = run_settle([gem, HOME])
        self.assertEqual(result, "blocked")
        self.assertEqual(taps, ["取消彈窗"])

    def test_checked_ssr_equipment_cancels_dismantle(self) -> None:
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[596:624, 364:400] = 255  # SSR 前方菱形亮起
        self.assertTrue(high_rarity_equipment_selected(image, DISMANTLE))
        self.assertFalse(high_rarity_equipment_selected(np.zeros_like(image), DISMANTLE))
        result, taps = run_settle([DISMANTLE, HOME], image=image)
        self.assertEqual(result, "done")
        self.assertEqual(taps, ["取消彈窗"])

    def test_card_frame_colours(self) -> None:
        def frame(hsv) -> str:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            img[:] = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
            return classify_card_frame(img, 327, 75)

        self.assertEqual(frame((25, 170, 230)), "gold")
        self.assertEqual(frame((124, 120, 220)), "purple")
        self.assertEqual(frame((100, 150, 220)), "blue")
        self.assertEqual(frame((0, 5, 184)), "common")
        self.assertEqual(frame((0, 5, 250)), "unknown")  # 近純白不是白船
        self.assertEqual(frame((0, 0, 30)), "empty")

    def test_reads_counts_and_enhance_state(self) -> None:
        self.assertEqual(read_dock_capacity(HOME), 304)
        self.assertEqual(read_selected_count([box("已選中：2", 300, 675)]), 2)
        self.assertIsNone(read_selected_count([]))
        partly = [box("EXP:MAX", 1200, 140), box("EXP:MAX", 1200, 190), box("EXP:3/20", 1200, 240), box("+12", 800, 240)]
        self.assertEqual(read_enhance_state(partly), (False, 12))
        full = [box("EXP:MAX", 1200, y) for y in (140, 190, 240, 290)]
        self.assertEqual(read_enhance_state(full), (True, 0))


if __name__ == "__main__":
    unittest.main()
