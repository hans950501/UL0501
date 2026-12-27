"""畫面辨識器、彈窗恢復與跨程序鎖的回歸測試（文字與座標取自實機 OCR，不含玩家資料）."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock
import uuid

import cv2
import numpy as np

from al_bot.engine.instance_lock import InstanceBusyError, InstanceLock
from al_bot.game.constants import POS
from al_bot.game.navigator import (
    AccountLoginRequiredError,
    GameMaintenanceError,
    GameNavigator,
    GameUpdateRequiredError,
    NavigationError,
)
from al_bot.game.screen import Screen, ScreenState, classify_screen, read_maintenance_window, read_update_size_mb
from al_bot.vision.matcher import ScreenVision
from al_bot.vision.ocr import OCRBox
from al_bot.vision.text_norm import normalize_text

ROOT = Path(__file__).resolve().parents[1]
GRAY = np.full((720, 1280, 3), 120, dtype=np.uint8)

MAIN = (
    "MAX: 14400@570,11|手冊@70,127|限時活動@892,175|活動匯總@1220,175|編隊@1077,473|出擊@1160,540|"
    "WEIGH ANCHOR@1174,567|商店@125,677|船塢@281,678|倉庫@437,677|生活區@583,678|科研@751,677|"
    "任務@911,677|建造@1064,677|大艦隊@1212,677"
)
LIVING = (
    "封面@912,125|7:32@317,226|養成計劃@1074,274|1學院@184,373|1後宅@392,373|1指揮喵@613,373|"
    "|島嶼计划@832,373|ACADEMY@241,379|DORM@442,378|CATLODGE@682,379|宿舍計劃@1073,593"
)
ACADEMY = "學院@148,27|ACADEMY@208,33|戰術學院@784,150|補給商店@1122,187|大講堂@383,202|指揮喵@177,265|收藏室@572,354"
EVENT_HUB = "返回@54,45|今日不再顯示@1188,30|活重力匯總@401,80|活動簽到：7/20@1083,167|獎勵預覽@1083,230|前往@792,300"
ANNOUNCEMENT = "活動公告@405,92|系統公告@630,92|X@1203,93|ANNOUNCEMENTS@116,124|活動匯總@178,168|今日不再顯示@1185,663"
STANDBY = "07:27PM@1045,586|WEDNESDAY /DEC /23/2026@1109,680"
DRAWER = (
    "海軍食堂@138,179|合作社@326,179|大講堂@500,179|世界巡遊@620,156|軍事委託@126,271|前往@465,292|"
    "戰術學院@127,413|前往@465,434|軍部研究室@140,555|前往@465,576|商店@125,677|船塢@281,677|任務@911,677|大艦隊@1212,677"
)
RETIRE_SELECT = "船塢@147,25|船塢容量: 304/310@484,27|泛用型布里@160,249|已選中:3@211,673|鍵退役@741,669|取消@940,669|確定@1155,668"
RETIRE_CONFIRM = "訊息@220,68|INFORMATION@325,76|哥倫比亞@276,300|可獲得:@212,650|X38@306,650|取消@805,645|確定@1015,644"
LEAVE_OPSI = "訊息@382,215|INFORMATION@487,224|需要暫時離開大型作戰嗎？@620,358|取消@481,514|確定@772,514"

TITLE = "點擊螢幕開始遊戲@1171,529|VER 8.6.22@53,546|PRESS TO START@1171,547|伺服器@487,573|點擊更換@757,578"
ACCOUNT_LOGIN = (
    "帳號登入@684,216|密碼登入@496,252|快速登入@783,251|+886@404,302|手機號@472,302|密碼@404,358|登入@640,414|"
    "註冊帳號@640,471|遊客登入>@496,515|忘記密碼>@784,515|點擊螢幕執行權限認證@1171,529|點擊更換@757,578"
)

UPDATE_PROMPT = (
    "更新提示@391,198|INFORM@486,208|您目前處於Wi-Fi下載環境下@639,330|"
    "本次更新需要下載735.1MB的檔案，是否繼續更新？@637,355|取消@494,502|確定@787,502|"
    "正在下載資源配置檔案:splitpack/group_default_res@639,678"
)
UPDATING = "Vittorio Veneto@472,423|正在下載更新:進度{}MB/735.1MB總共768個已完成213個 失敗0個速度10.15MB/S@640,677"
UPDATED = "Vittorio Veneto@472,423|更新完成，正在進入遊戲@635,678"

MAINTENANCE = (
    "系統公告@368,164|ANNOUNCEMENT@507,176|ANNOUNCEMENT@848,310|港區建設準備中·@614,357|"
    "港區正在進行改造建設，預計維護時間：{0:%Y.%m.%d}@557,408|"
    "{0:%H:%M}～{1:%Y.%m.%d%H:%M}。請各位指揮官耐心等待，戰鬥即將開啟……@639,438"
)


def parse(spec: str) -> list[OCRBox]:
    boxes = []
    for item in spec.replace("||", "|\x00").split("|"):
        text, _, xy = item.rpartition("@")
        x, y = map(int, xy.split(","))
        text = text.replace("\x00", "|")
        boxes.append(OCRBox(text, normalize_text(text), 0.95, x - 20, y - 10, x + 20, y + 10))
    return boxes


class _Device:
    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []

    def screenshot(self) -> np.ndarray:
        return GRAY

    def tap(self, x: int, y: int, *, label: str = "") -> None:
        self.taps.append((x, y))

    def sleep(self, seconds: float) -> None:
        return None

    def press_back(self) -> None:
        self.taps.append((-1, -1))


def make_nav(*scenes: str) -> tuple[GameNavigator, _Device]:
    """每次截圖依序給下一個場景（最後一個重複）."""
    dev = _Device()
    vision = ScreenVision()
    frames = [parse(s) for s in scenes]
    calls = [0]

    def scan(image, roi=None, min_confidence=None):
        cur = frames[min(calls[0], len(frames) - 1)]
        calls[0] += 1
        return list(cur)

    vision.ocr.scan = scan  # type: ignore[method-assign]
    return GameNavigator(dev, vision, save_error_screenshots=False), dev  # type: ignore[arg-type]


class ClassifyScreenTests(unittest.TestCase):
    def test_real_layouts(self) -> None:
        cases = {
            MAIN: Screen.MAIN,
            LIVING: Screen.LIVING,  # 卡片上印有 ACADEMY，不可當成學院地圖
            ACADEMY: Screen.ACADEMY,
            EVENT_HUB: Screen.EVENT_HUB,
            ANNOUNCEMENT: Screen.ANNOUNCEMENT,
            STANDBY: Screen.STANDBY,
            DRAWER: Screen.DRAWER,
            RETIRE_SELECT: Screen.RETIRE_SELECT,
            RETIRE_CONFIRM: Screen.RETIRE_CONFIRM,
            LEAVE_OPSI: Screen.DIALOG,
            TITLE: Screen.LOGIN,
            ACCOUNT_LOGIN: Screen.ACCOUNT_LOGIN,
            UPDATE_PROMPT: Screen.UPDATE_PROMPT,
            UPDATING.format("36.8"): Screen.UPDATING,
            UPDATED: Screen.UPDATING,  # 含「進入遊戲」，不可當成標題畫面
            "委託@148,27|DELEGATION@219,34|可派出艦隊@947,28|0/4@1067,28": Screen.COMMISSION,
            "軍部科研室@185,26|定向研發@605,100": Screen.RESEARCH,
            "活動總覽@170,28|每月簽到@120,300": Screen.EVENT_LIST,
            "戰鬥完成@172,89|確定@1177,664": Screen.BATTLE_RESULT,
            "從沒看過的頁面@180,27|NEW PAGE@260,34": Screen.SUBPAGE,
            "+@600,300": Screen.UNKNOWN,
        }
        for spec, expected in cases.items():
            with self.subTest(expected=expected.value):
                self.assertIs(classify_screen(parse(spec)).screen, expected)

    def test_dialogs_and_unknown_forbid_blind_taps(self) -> None:
        for spec in (RETIRE_CONFIRM, LEAVE_OPSI, EVENT_HUB, STANDBY, "+@600,300"):
            self.assertFalse(classify_screen(parse(spec)).allows_blind_tap)
        self.assertTrue(classify_screen(parse(MAIN)).allows_blind_tap)


class RecoveryTests(unittest.TestCase):
    def test_event_hub_leaves_by_back_button(self) -> None:
        nav, dev = make_nav(EVENT_HUB, MAIN)
        self.assertTrue(nav.return_to_main(max_steps=3))
        self.assertEqual(dev.taps, [POS["top_back"]])

    def test_standby_is_woken_once(self) -> None:
        nav, dev = make_nav(STANDBY, MAIN)
        nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        self.assertEqual(dev.taps, [POS["center"]])

    def test_account_login_stops_without_touching_the_dialog(self) -> None:
        """帳號被登出時要停下來；點遊客登入或註冊會換成別的帳號."""
        nav, dev = make_nav(ACCOUNT_LOGIN)
        with self.assertRaisesRegex(AccountLoginRequiredError, "手動登入"):
            nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        with self.assertRaises(AccountLoginRequiredError):
            nav.return_to_main(max_steps=3)
        self.assertEqual(dev.taps, [])

    def test_update_is_confirmed_once_then_only_waited_for(self) -> None:
        self.assertEqual(read_update_size_mb(parse(UPDATE_PROMPT)), 735.1)
        nav, dev = make_nav(UPDATE_PROMPT, UPDATING.format("36.8"), UPDATING.format("309.7"), UPDATED, MAIN)
        nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        self.assertEqual(dev.taps, [(787, 502)])

    def test_update_over_limit_or_unreadable_is_left_to_the_player(self) -> None:
        for spec, limit in ((UPDATE_PROMPT, 500), (UPDATE_PROMPT, 0), (UPDATE_PROMPT.replace("735.1MB", ""), 2000)):
            with self.subTest(limit=limit):
                nav, dev = make_nav(spec)
                nav.max_update_mb = limit
                with self.assertRaises(GameUpdateRequiredError):
                    nav.ensure_game_ready(auto_start=False, timeout_sec=5)
                self.assertEqual(dev.taps, [])

    def test_stuck_title_restarts_game_only_once(self) -> None:
        nav, dev = make_nav(TITLE)
        restarts: list[str] = []
        dev.start_app = lambda pkg: pkg  # type: ignore[attr-defined]
        dev.restart_app = restarts.append  # type: ignore[attr-defined]
        with self.assertRaisesRegex(NavigationError, "標題畫面"):
            nav.ensure_game_ready(auto_start=True, timeout_sec=1)
        self.assertEqual(len(restarts), 1)

    def test_maintenance_stops_only_while_it_is_running(self) -> None:
        start, end = datetime(2026, 12, 24, 14, 0), datetime(2026, 12, 24, 18, 0)
        boxes = parse(MAINTENANCE.format(start, end))
        self.assertIs(classify_screen(boxes).screen, Screen.MAINTENANCE)
        self.assertEqual(read_maintenance_window(boxes), (start, end))

        now = datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
        hour = timedelta(hours=1)
        nav, dev = make_nav(MAINTENANCE.format(now - hour, now + hour))
        with self.assertRaisesRegex(GameMaintenanceError, "正在維護"):
            nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        self.assertEqual(dev.taps, [])

        for begin in (now - 5 * hour, now + 5 * hour):  # 已結束、還沒開始
            nav, dev = make_nav(MAINTENANCE.format(begin, begin + hour), MAIN)
            nav.ensure_game_ready(auto_start=False, timeout_sec=5)
            self.assertEqual(dev.taps, [(957, 163)])

    def test_normal_title_is_still_tapped(self) -> None:
        nav, dev = make_nav(TITLE, MAIN)
        nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        self.assertEqual(dev.taps, [POS["center"]])

    def test_retire_confirm_is_cancelled_when_returning(self) -> None:
        nav, dev = make_nav(RETIRE_CONFIRM, RETIRE_SELECT, MAIN)
        self.assertTrue(nav.return_to_main(max_steps=4))
        self.assertEqual(dev.taps[0], (805, 645))
        self.assertNotIn((1015, 644), dev.taps)

    def test_drawer_is_closed_before_returning(self) -> None:
        nav, dev = make_nav(DRAWER, MAIN)
        self.assertTrue(nav.return_to_main(max_steps=3))
        self.assertEqual(dev.taps, [POS["shortcut_dismiss"]])

    def test_event_list_is_not_opsi(self) -> None:
        nav, dev = make_nav("活動總覽@170,28|每月簽到@120,300", MAIN)
        nav.ensure_game_ready(auto_start=False, timeout_sec=5)
        self.assertEqual(dev.taps, [POS["top_home"]])

    def test_gem_shop_page_is_left_by_back_not_by_tapping_goods(self) -> None:
        """整頁商店含『儲值/鑽石』時點下方空白會打開付費商品，只能按左上返回."""
        nav, dev = make_nav("商店@170,33|SHOP@210,41|首儲雙倍@478,154|首次儲值額外贈送60鑽石@527,182")
        self.assertTrue(nav.handle_common_popups(GRAY))
        self.assertEqual(dev.taps, [POS["top_back"]])

    def test_tap_and_expect_stops_on_unexpected_page(self) -> None:
        nav, dev = make_nav(MAIN, ACADEMY)
        self.assertIsNone(nav.tap_and_expect((10, 10), {Screen.LIVING}, label="x", timeout=0.0))
        self.assertEqual(dev.taps, [(10, 10)])

    def test_find_first_applies_roi_to_given_boxes(self) -> None:
        ocr = ScreenVision().ocr
        boxes = parse("確定@1155,668|確定@772,514")
        hit = ocr.find_first(GRAY, "確定", roi=(280, 460, 1000, 620), boxes=boxes)
        assert hit is not None
        self.assertEqual((hit.cx, hit.cy), (772, 514))


class InstanceLockTests(unittest.TestCase):
    def test_second_process_is_refused_until_release(self) -> None:
        ns = f"ALBotTest_{uuid.uuid4().hex}"
        code = (
            "import sys\n"
            "from al_bot.engine.instance_lock import InstanceBusyError, InstanceLock\n"
            f"lock = InstanceLock(0, namespace={ns!r})\n"
            "try:\n    lock.acquire()\n"
            "except InstanceBusyError:\n    sys.exit(3)\n"
        )

        def other() -> int:
            return subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=60).returncode

        with InstanceLock(0, namespace=ns):
            self.assertEqual(other(), 3)
        self.assertEqual(other(), 0)
        with InstanceLock(0, namespace=ns), InstanceLock(1, namespace=ns):
            pass  # 不同實例互不影響
        self.assertTrue(issubclass(InstanceBusyError, RuntimeError))


class CancelButtonTests(unittest.TestCase):
    def test_checkbox_no_is_not_the_cancel_button(self) -> None:
        """實機「計劃作戰模式」面板：內容有「否」勾選項，取消鈕在更下面."""
        from al_bot.game.navigator import find_cancel_button
        from al_bot.vision.text_norm import normalize_text

        def b(text: str, x: int, y: int) -> OCRBox:
            return OCRBox(text, normalize_text(text), 0.99, x - 20, y - 10, x + 20, y + 10)

        panel = [b("計劃作戰模式", 469, 180), b("否", 509, 449), b("取消", 496, 524), b("確定", 783, 523)]
        self.assertEqual(find_cancel_button(panel, 440, 700).cy, 524)
        self.assertEqual(find_cancel_button([b("否", 500, 520)], 440, 700).cy, 520)
        self.assertIsNone(find_cancel_button([b("確定", 783, 523)], 440, 700))

    def test_hint_sentence_is_not_the_confirm_button(self) -> None:
        """實機大世界左側提示句含「確認」二字，不是按鈕."""
        from al_bot.game.navigator import find_confirm_button
        from al_bot.vision.text_norm import normalize_text

        def b(text: str, x: int, y: int) -> OCRBox:
            return OCRBox(text, normalize_text(text), 0.99, x - 20, y - 10, x + 20, y + 10)

        hint = b("確認海域事件已清理完畢！", 331, 203)
        self.assertIsNone(find_confirm_button([hint]))
        for name in ("確定", "確認", "确定", "確定 OK"):
            self.assertEqual(find_confirm_button([hint, b(name, 790, 507)]).cy, 507)
        self.assertIsNone(find_confirm_button([b("確定", 790, 700)], (280, 460, 1000, 620)))


class LiveLayoutTests(unittest.TestCase):
    """座標與文字皆取自實機畫面的 OCR 結果."""

    @staticmethod
    def _b(text: str, x: int, y: int) -> OCRBox:
        return OCRBox(text, normalize_text(text), 0.99, x - 20, y - 10, x + 20, y + 10)

    def test_hard_remaining_counter_position(self) -> None:
        from al_bot.game.tasks.daily_hard import read_hard_remaining

        page = [self._b("第11章", 164, 87), self._b("0%", 295, 270), self._b("0/3", 113, 620), self._b("普通", 110, 660)]
        self.assertEqual(read_hard_remaining(page), 0)

    def _ap_dialog(self, selected: str) -> list[OCRBox]:
        return [
            self._b("資訊", 320, 149), self._b("行动力", 802, 229), self._b("198", 935, 230),
            self._b("19203", 404, 375), self._b("石油", 380, 416), self._b("能源補給箱..", 553, 416),
            self._b("能源補給箱..", 725, 416), self._b("能源補給箱..", 900, 416),
            self._b(selected, 640, 468), self._b("取消", 456, 557), self._b("使用", 823, 557),
        ]

    def test_ap_dialog_never_accepts_oil(self) -> None:
        from al_bot.game.tasks.opsi import ap_dialog_selected_box, is_ap_refill_dialog, read_ap_in_dialog

        box = self._ap_dialog("使用能源補給箱（小）後恢復行動力20點")
        oil = self._ap_dialog("使用1000石油後恢復行動力100點")
        self.assertTrue(is_ap_refill_dialog(box))
        self.assertEqual(read_ap_in_dialog(box), 198)
        self.assertTrue(ap_dialog_selected_box(box))
        self.assertTrue(is_ap_refill_dialog(oil))
        self.assertFalse(ap_dialog_selected_box(oil))

    def test_opsi_pages_are_told_apart(self) -> None:
        daily = [self._b("日常任務板", 192, 28), self._b("接受", 1101, 134)]
        cargo = [self._b("儲物艙", 161, 27), self._b("海域座標:NA海..", 289, 232)]
        info = [self._b("作戰情報。", 175, 135), self._b("日常任務板", 267, 442), self._b("檢視", 1071, 219)]
        self.assertIs(classify_screen(daily).screen, Screen.OPSI_DAILY)
        self.assertIs(classify_screen(cargo).screen, Screen.OPSI_CARGO)
        self.assertIs(classify_screen(info).screen, Screen.OPSI_INFO)

    def test_opsi_coordinate_items_and_missions(self) -> None:
        from al_bot.game.tasks.opsi import (
            find_coordinate_slots, is_manual_mission, mission_key, read_board_missions, read_coordinate_name, read_info_missions, read_zone_lock,
        )

        merged = OCRBox(
            "海域座標:NA海..海域座標:NA海..", normalize_text("海域座標:NA海..海域座標:NA海.."), 0.99, 140, 222, 438, 242
        )
        crate = self._b("能源補給箱（小..", 524, 232)
        self.assertEqual(find_coordinate_slots([merged, crate]), [(205, 150), (364, 150)])
        self.assertEqual(find_coordinate_slots([crate]), [])
        self.assertEqual(read_coordinate_name([self._b("海域座標:NA海域東北A", 657, 277)]), "NA海域東北A")
        panel = [
            self._b("塞壬殲滅·Ⅱ", 618, 196), self._b("殲滅目標海域中的塞壬精英艦隊", 682, 229), self._b("檢視", 1071, 219),
            self._b("商船護衛·1", 617, 309), self._b("檢視", 1071, 332),
        ]
        self.assertEqual([n for n, _ in read_info_missions(panel)], ["塞壬殲滅·Ⅱ", "商船護衛·1"])
        board = [
            self._b("艦隊演習·", 268, 101), self._b("接受", 1101, 134),
            self._b("塞壬清理·Ⅱ", 271, 252), self._b("接受", 1101, 285),
        ]
        toast = self._b("任務已到達領取上限，請完成一些任務後再來領取吧", 641, 322)
        self.assertEqual(read_board_missions(board), ["艦隊演習", "塞壬清理"])
        self.assertEqual(read_board_missions(board), read_board_missions([*board, toast]))
        locked = [self._b("LOCKED", 480, 282), self._b("周邊海域未壓制", 519, 306)]
        self.assertEqual(read_zone_lock(locked), "周邊海域未壓制")
        self.assertIsNone(read_zone_lock([self._b("ENTER", 416, 300), self._b("進入海域", 451, 319)]))
        self.assertTrue(is_manual_mission("補給兌換·Ⅰ"))
        self.assertTrue(is_manual_mission("普通作戰：仲裁機關"))
        self.assertFalse(is_manual_mission("艦隊演習·Ⅰ"))
        # 同一個任務每次讀到的羅馬數字不同，不能當成新任務一直重試
        self.assertEqual(len({mission_key(n) for n in ("遠洋物資打撈·↓", "遠洋物資打撈·", "遠洋物資打撈·ⅡI")}), 1)
        # 檔案任務每一關都是不同任務，要能一路打下去
        self.assertEqual(len({mission_key(n) for n in ("檔案任務141-3", "檔案任務141-4", "檔案任務142-1", "檔案任務 142-1")}), 3)
        self.assertFalse(is_manual_mission("物資打撈·Ⅱ"))

    def test_opsi_auto_running_is_told_by_button_colour(self) -> None:
        from al_bot.game.tasks.opsi import is_opsi_auto_running

        def frame(auto_bgr, plan_bgr) -> np.ndarray:
            img = np.zeros((720, 1280, 3), np.uint8)
            img[530:540, 1190:1240] = auto_bgr
            img[590:600, 1190:1240] = plan_bgr
            return img

        red, blue, green, white = (120, 120, 230), (230, 170, 120), (170, 230, 120), (230, 230, 230)
        self.assertFalse(is_opsi_auto_running(frame(red, white)))
        self.assertTrue(is_opsi_auto_running(frame(blue, green)))
        self.assertTrue(is_opsi_auto_running(frame(blue, white)))
        self.assertFalse(is_opsi_auto_running(np.zeros((720, 1280, 3), np.uint8)))

    def _wait_auto(self, frames: list[tuple[list[OCRBox], bool]], campaign: bool = False):
        """依序餵入 (畫面文字, 是否進行中)，回傳 (結果, 點擊標籤)."""
        from unittest import mock

        from al_bot.game.tasks import opsi

        taps: list[str] = []
        queue = list(frames)
        current: list = []

        class _Dev:
            def sleep(self, _s):
                pass

            def tap(self, x, y, label="", **_k):
                taps.append(label)

            def screenshot(self):
                current[:] = [queue.pop(0) if len(queue) > 1 else queue[0]]
                return np.full((720, 1280, 3), 90, np.uint8)

        nav = GameNavigator(_Dev(), ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        task = opsi.OperationSirenTask(nav, {"opsi": {}})
        nav.vision.ocr.scan = lambda *a, **k: current[0][0]  # type: ignore[method-assign]
        if campaign:
            return nav.wait_battle_finish(timeout_sec=5, expect_continuous=True), taps
        with mock.patch.object(opsi, "is_opsi_auto_running", lambda img: current[0][1]):
            return task._wait_auto_search_complete(timeout_sec=5), taps

    def test_opsi_auto_battle_is_not_interrupted(self) -> None:
        hud = [self._b("儲物艙", 822, 659), self._b("情報", 956, 659), self._b("作戰總覽", 1181, 659)]
        victory = [self._b("大獲全勝", 399, 260), self._b("點擊繼續", 215, 630)]
        summary = [self._b("合計獲得獎勵", 352, 96), self._b("離開", 646, 621)]
        done, taps = self._wait_auto([(hud, True), (victory, False), (hud, True), (victory, False), (summary, False)])
        self.assertTrue(done)
        self.assertEqual(taps, ["關閉合計獲得獎勵"])
        done, taps = self._wait_auto([(victory, False), ([], False), (victory, False), (summary, False)], campaign=True)
        self.assertTrue(done)
        self.assertEqual(taps, ["離開合計獲得獎勵"])
        done, _ = self._wait_auto([(hud, True), (hud, False)])
        self.assertTrue(done)

    def test_drawer_is_recognised_when_everything_is_finished(self) -> None:
        page = parse(
            "3600@141,94|MPCANTEEN@102,117|CANTEEN@148,159|P.X.@344,160|海軍食堂@138,179|合作社@326,179|大講堂@500,180|"
            "軍事委託@126,271|特装原型@620,274|[完成@266,288|3@363,289|完成@465,291|進行@266,323|信標·META@621,391|"
            "戰術學院@127,413|[完成@266,430|完成@465,433|進行@266,465|軍部研究室@140,555|[完成@265,571|完成@465,576"
        )
        self.assertIs(classify_screen(page).screen, Screen.DRAWER)
        self.assertIsNot(classify_screen([b for b in page if b.cx != 465]).screen, Screen.DRAWER)
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        bubbles = parse("OIL@143,55|3600@141,89|SHO1512@302,96|012@478,92|MPCANTEEN@102,116")
        self.assertEqual([DailyRoutineTask._read_drawer_amount(bubbles, x) for x in (142, 313, 483)], [3600, 1512, 12])

    def test_timed_commission_is_found_again_after_countdown_changes(self) -> None:
        """實機：限時委託左側倒數每秒在變，被當成識別後永遠找不到剛選的那張，同一個委託重試 6 次."""
        from types import SimpleNamespace

        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        page = (
            "委託@147,28|可派出艦隊@969,28|1/4@1094,27|DELEGATION@221,34|每日@50,179|緊急@51,272|"
            "I Lv.40@213,398|MISSION@565,426|大型油田開發Ⅲ@515,443|限時@162,456|01:42:{s}@183,489|08:00:00@537,490|"
            "960@692,499|250~500@778,499|12~16@900,499|I Lv.40@213,544|MISSION@565,570|限時@162,603|大型油田開發Ⅲ@515,589|"
            "01:42:{s}@183,635|08:00:00@538,635|960@692,645|250~500@778,645"
        )
        task = DailyRoutineTask.__new__(DailyRoutineTask)
        seen = []
        for second in ("10", "09"):
            boxes = parse(page.replace("{s}", second))
            task.nav = SimpleNamespace(look=lambda b=boxes: (None, b, SimpleNamespace(screen=Screen.COMMISSION)))
            seen.append(task._scan_commission_cards({}, True, 0)[0])
        self.assertEqual([c.key for c in seen[0]], [c.key for c in seen[1]])
        self.assertEqual({c.key for c in seen[0]}, {"大型油田開發|08:00:00"})
        self.assertEqual([c.cx for c in seen[0]], [537, 538])  # 點卡片中間，不是點左側倒數

    def test_next_commission_is_found_after_one_was_dispatched(self) -> None:
        """實機：派完停在那張的詳情，重按同一個頁籤關不掉，每派成功一個下一個就找不到."""
        from types import SimpleNamespace

        from al_bot.game.tasks.daily_routine import CommissionChoice, DailyRoutineTask

        head = "委託@148,28|可派出艦隊@969,27|每日@50,179|緊急@51,272|"
        detail = head + "I Lv.40@214,77|MISSION@567,104|日常資源開發V@561,122|進行中@405,168|00:59:59@535,169|ADVICE@946,377"
        # 同樣 1 小時、只差等級：V 獎勵較多；目標 Ⅲ 這次讀成 IⅢ
        listing = head + (
            "I Lv.40@214,252|MISSION@566,280|日常資源開發V@518,297|OIL@882,322|01:00:00@536,344|180@694,353|70~100@785,353|"
            "I Lv.15@214,398|MISSION@565,425|日常資源開發IⅢ@518,443|OIL@882,468|01:00:00@536,489|180@694,499|60~90@786,499"
        )
        view = {"tab": 179, "detail": True}
        taps: list[tuple[int, int]] = []

        def tap(x, y, label=""):
            taps.append((x, y))
            if x < 110:
                view["detail"] = view["detail"] and view["tab"] == y
                view["tab"] = y

        def look():
            page = detail if view["detail"] else listing if view["tab"] == 179 else head
            return None, parse(page.strip("|")), SimpleNamespace(screen=Screen.COMMISSION)

        task = DailyRoutineTask.__new__(DailyRoutineTask)
        task.nav = SimpleNamespace(look=look)
        task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None, swipe=lambda *a, **k: None)
        task._commission_tab, task._commission_scrolled, task._commission_detail = False, 0, True
        wanted = CommissionChoice("日常資源開發Ⅲ", "日常資源開發|01:00:00", False, 0, 536, 489, 1090, False)
        task._dispatch_commission(wanted, {}, 1)
        self.assertEqual(taps[:3], [(51, 272), (50, 179), (536, 489)])

    def test_supply_shop_respects_empty_list_and_reads_prices(self) -> None:
        from al_bot.game.tasks.event_shop import read_item_price, read_shop_coins, should_buy_event_item

        self.assertFalse(should_buy_event_item("艦艇攻擊教材T2 2000", {"buy_keywords": []}))
        self.assertTrue(should_buy_event_item("艦艇攻擊教材T2 2000", {}))
        self.assertTrue(should_buy_event_item("艦艇攻擊教材T2 2000", {"buy_keywords": ["教科書"]}))
        boxes = parse("24978@1027,175|克洛希德科技箱T3@466,325|1800@480,374|伯魯克科技箱T2@637,325|2000@647,373|王重工科技箱T2@297,547")
        self.assertEqual(read_shop_coins(boxes), 24978)
        self.assertEqual(read_item_price(boxes, 466, 325), 1800)
        self.assertEqual(read_item_price(boxes, 637, 325), 2000)
        self.assertIsNone(read_item_price(boxes, 297, 547))

    def test_pvp_taps_inside_every_opponent_card(self) -> None:
        """實機：第 4 名對手點在 x=1087，按到「更換對手」(1152)，換掉對手後打不成."""
        from al_bot.game.tasks.pvp import scan_pvp_opponents

        found = scan_pvp_opponents(parse(
            "主力：@142,272|14708@266,274|先鋒：@142,303|14859@266,303|主力：@386,271|8895@511,274|先鋒：@386,303|5380@511,303|"
            "主力：@631,273|13959@754,274|先鋒：@631,303|11616@754,303|主力：@875,272|5298@1000,274|先鋒：@875,303|5181@1000,303|"
            "演習次数@1100,151|4/10@1186,152|更換對手@1152,356"
        ))
        self.assertEqual([op.total_power for op in found], [29567, 14275, 25575, 10479])
        for op, (left, right) in zip(found, ((102, 320), (346, 564), (590, 810), (834, 1054))):
            self.assertTrue(left + 60 <= op.cx <= right - 60, op)

    def test_fleet_select_page_is_not_the_multi_sortie_dialog(self) -> None:
        """實機：編隊頁右下就有「連續作戰」按鈕，整頁被當成次數視窗，困難圖一次只打一場."""
        from types import SimpleNamespace

        from al_bot.game.tasks.daily_hard import DailyHardTask, is_multiple_sorties_dialog

        fleet = (
            "艦隊選擇@184,119|第一艦隊@281,217|推薦@1051,217|清空@1139,218|第二艦隊@281,330|編隊調整@1215,540|"
            "連續作戰@854,574|立刻前往@1077,573|MULTIPLESORTIES@870,600|IMMEDIATESTART@1091,600"
        )
        dialog = "連續作戰@300,150|作戰次數@320,295|MAX@919,294|出擊@860,560"
        self.assertFalse(is_multiple_sorties_dialog(parse(fleet)))
        self.assertTrue(is_multiple_sorties_dialog(parse(dialog)))
        for remain, expected in (
            (3, ["開啟連續作戰", "連續作戰MAX", "困難11-4連續出擊"]),
            (1, ["困難11-4出擊"]),
        ):
            page, taps = {"now": fleet}, []

            def tap(_x, _y, label="", page=page, taps=taps) -> None:
                taps.append(label)
                if label == "開啟連續作戰":
                    page["now"] = dialog

            task = DailyHardTask.__new__(DailyHardTask)
            task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                look=lambda page=page: (None, parse(page["now"]), None),
                handle_common_popups=lambda *_a: False,
                find_and_tap=lambda label="", taps=taps, **_k: taps.append(label) or object(),
            )
            self.assertTrue(task._confirm_sortie_with_max("11-4", remain))
            self.assertEqual(taps, expected)

    def test_daily_raid_stage_list_is_not_the_raid_menu(self) -> None:
        """實機：關卡列表頁的標題也是 DAILYRAID，被當成副本選單，五個副本一場都沒打."""
        from types import SimpleNamespace

        from al_bot.game.tasks.daily_raids import (
            DailyRaidsTask, is_daily_raid_carousel, is_raid_stage_expanded, is_raid_stage_list, read_raid_stages, read_remaining_attempts,
        )

        menu = parse("每日@147,27|DAILYRAID@211,33|戰術研修@607,484|破交作戰@874,473|每週可挑戰四次@940,502|3/3@552,129")
        self.assertTrue(is_daily_raid_carousel(menu))
        self.assertFalse(is_raid_stage_list(menu))

        # 實機：破交作戰展開後 Lv.95 讀成「< .57」
        self.assertTrue(is_raid_stage_expanded(parse("< .57@430,154|// THE CHECKPOINTS@642,208|破交作戰@472,234|挑戰@441,321|快速挑戰@880,319|快速挑戰4次@1080,319")))
        self.assertFalse(is_raid_stage_expanded(menu))
        cards = ["商船護送", "海域突進", "斬首行動", "戰術研修", "破交作戰", "兵裝訓練", "敬請期待"]
        turn = {"at": 3, "taps": 0}

        def carousel() -> list[OCRBox]:
            shown = [(cards[(turn["at"] + d) % 7], x) for d, x in ((-2, 140), (-1, 349), (0, 607), (1, 874), (2, 1096))]
            return parse("每日@147,27|DAILYRAID@211,33|" + "|".join(f"{n}@{x},470" for n, x in shown))

        def press(_x, _y, label="") -> None:
            turn["taps"] += 1
            if label == "每日副本向左翻":
                turn["at"] -= 1
            elif label.startswith("進入") and cards[turn["at"] % 7] != "商船護送":
                turn["at"] = 0  # 旁邊的卡片第一下只會轉到中間
            else:
                turn["in"] = True

        finder = DailyRaidsTask.__new__(DailyRaidsTask)
        finder.device = SimpleNamespace(tap=press, sleep=lambda _s: None, swipe=lambda *_a, **_k: self.fail("不該滑動"))
        look = lambda: (None, parse("今日可挑戰次數 3/3@1124,96") if turn.get("in") else carousel(), None)  # noqa: E731
        finder.nav = SimpleNamespace(
            look=look, capture=lambda: np.zeros((720, 1280, 3), np.uint8), handle_common_popups=lambda *_a: False
        )
        finder.vision = SimpleNamespace(ocr=SimpleNamespace(scan=lambda _i: look()[1]))
        self.assertEqual(finder._locate_and_open_raid("商船護送", ("商船護送",)), "entered")

        def page(left: int) -> str:
            return (
                f"每日@146,27|DAILYRAID@211,33|今日可挑戰次數 {left}/3@1124,96|Lv.100@411,154|戰術研修(航空)@501,235|"
                "Lv.100@410,315|戰術研修(炮擊)@501,394|Lv.100@410,474|戰術研修(雷擊)@501,554|Lv.60@410,634"
            )

        boxes = parse(page(3))
        self.assertTrue(is_raid_stage_list(boxes))
        self.assertFalse(is_daily_raid_carousel(boxes))
        self.assertEqual(read_remaining_attempts(boxes), 3)
        self.assertEqual([s[:2] for s in read_raid_stages(boxes)][1], (100, "戰術研修(炮擊)"))

        def run(stage_type: str, cap: int, locked: str = "") -> tuple[int, list[str]]:
            game, taps = {"left": 3, "open": ""}, []  # open 是點開某一關後的整個畫面

            def tap(_x, _y, label="") -> None:
                taps.append(label)
                if label.startswith("展開關卡") and locked and locked in label:
                    return  # 還沒解鎖，點了沒反應
                if label.startswith("展開關卡"):
                    y = 154 + 160 * ("航空", "炮擊", "雷擊").index(label[-3:-1])
                    game["open"] = f"Lv.100 >@431,{y}|挑戰@441,{y + 167}|快速挑戰@880,{y + 165}|快速挑戰3次@1080,{y + 165}"
                elif "快速挑戰" in label:
                    game["left"] -= 3 if label.endswith("3次") else 1
                    game["open"] = "獲得道具@644,147|物資@383,342|心智單元@767,342|TOUCH TO CONTINUE@648,543|點擊繼續@641,561"
                elif label == "關閉挑戰獎勵":
                    game["open"] = ""

            task = DailyRaidsTask.__new__(DailyRaidsTask)
            task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                look=lambda: (lambda b: (None, b, classify_screen(b)))(parse(game["open"] or page(game["left"]))),
                handle_common_popups=lambda *_a: False,
                confirm_dialogs=lambda _w: "none",
            )
            return task._clear_current_raid("戰術研修", use_quick_battle=True, max_attempts=cap, stage_type=stage_type, kinds=("航空", "炮擊", "雷擊")), taps

        self.assertEqual(run("雷擊", 4)[0], 3)
        self.assertEqual(run("炮擊", 4), (3, ["展開關卡-戰術研修(炮擊)", "戰術研修(炮擊)-快速挑戰3次", "關閉挑戰獎勵"]))
        self.assertEqual(run("航空", 1), (1, ["展開關卡-戰術研修(航空)", "戰術研修(航空)-快速挑戰", "關閉挑戰獎勵"]))
        self.assertEqual(run("航空", 4, "航空")[1][-2], "戰術研修(炮擊)-快速挑戰3次")  # 打不開就換別關
        clears, taps = run("平均", 4)
        self.assertEqual(clears, 3)
        self.assertEqual([t for t in taps if t.endswith("快速挑戰")], [f"戰術研修({k})-快速挑戰" for k in ("航空", "炮擊", "雷擊")])

    def test_research_type_comes_from_series_code_not_award_label(self) -> None:
        """實機：每張卡都有「AWARD」，去掉連字號後的「D-」也會符合，裝備科研全被當成金船而排除."""
        from types import SimpleNamespace

        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.research import (
            ResearchCandidate, ResearchTask, classify_research_project, research_coin_cost,
        )

        cfg = DEFAULT_CONFIG["research"]
        for text, expected in (
            ("艦装解析 PICK UP Q-210-MI 小型項目 AWARD 查看詳情 02:00:00", "equipment_project"),
            ("Q-310-MI 小型項目 AWARD 查看詳情", "equipment_project"),
            ("魔方解析 H-339-MI 小型項目 AWARD", "cube_project"),
            ("Ⅱ試驗品募集 E-83-MI 小型項目 AWARD", "coin_project"),
            ("定向研發 PICK UP D-740-MI 小型項目 AWARD", "ssr_ship"),
            ("定向研發 D-740-MI 小型項目 AWARD 決戰方案", "ur_ship"),
            ("基礎研究 PICK UP C-153-MI 中型項目 AWARD", "free_coin"),
            ("資金募集 G-531-MI 中型項目 AWARD", "coin_project"),
            ("研究委託 PICK UP T-018-MI 小型項目 AWARD", "free_coin"),
        ):
            self.assertEqual(classify_research_project(ResearchCandidate(0, text, "blue", 0, 0), cfg), expected, text)

        self.assertEqual(research_coin_cost(parse("研發消耗@845,372|25161/6000@955,466|MAX: 89400@900,10")), (25161, 6000))
        self.assertIsNone(research_coin_cost(parse("研發消耗@845,372|120/3@955,466|進行2次委託 (0/2)@1035,538")))

        # 「每日0點後可刷新」一直都在：要按下去，看卡片有沒有換
        old = "H-339-MI@622,284|Q-310-MI@395,295|E-83-MI@840,292|每日0點後可刷新@1207,636|點擊刷新@1228,669"
        for after, refreshed in ((old.replace("339", "501"), True), (old, False)):
            task, taps = ResearchTask.__new__(ResearchTask), []
            task.device = SimpleNamespace(tap=lambda *_a, t=taps, **_k: t.append(1), sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                confirm_dialogs=lambda _w: "none", look=lambda a=after: (None, parse(a), SimpleNamespace(screen=Screen.RESEARCH))
            )
            self.assertIs(task._refresh_projects(parse(old)), refreshed)
            self.assertEqual(len(taps), 1)

    def test_port_selection_retries_when_map_did_not_zoom(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from al_bot.game.tasks import opsi

        page = parse("區域總覽@647,663")
        card = parse("利物浦@247,180")
        for icons, arrived in (([None, (684, 404)], True), ([None, None], False)):
            task = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask)
            taps: list[str] = []
            task._open_from_hud = lambda *_a: True
            task._ensure_opsi_hud = lambda: True
            task._enter_zone_on_overview = lambda *_a: True
            task.device = SimpleNamespace(tap=lambda *_a, t=taps, label="": t.append(label), sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                look=lambda t=taps: (GRAY, card if any("選擇" in x for x in t) else page, None), capture=lambda: GRAY
            )
            task.vision = SimpleNamespace(ocr=SimpleNamespace(find_first=lambda _i, _n, boxes=None, **_k: boxes[0]))
            with mock.patch.object(opsi, "find_port_icon", lambda _img, q=list(icons): q.pop(0)):
                self.assertIs(task._travel_to_port("利物浦", {}, {}), arrived)
            self.assertEqual(taps.count("拉近到利物浦"), 2)

    def test_running_sweep_gets_grace_when_total_time_is_up(self) -> None:
        """實機：再打半分鐘就壓制成功，卻因總時間到了而中斷，還誤報「沒有啟動」."""
        from unittest import mock

        from al_bot.game.tasks import opsi

        hud = [self._b("儲物艙", 822, 659), self._b("情報", 956, 659), self._b("作戰總覽", 1181, 659)]
        summary = [self._b("合計獲得獎勵", 352, 96), self._b("離開", 646, 621)]
        for running, finish_at, expected, stop_before in ((True, 150, True, 160), (True, 9999, False, 350), (False, 9999, False, 101)):
            clock = [1000.0]

            class _Dev:
                def sleep(self, s, c=clock):
                    c[0] += s

                def tap(self, *_a, **_k):
                    pass

                def screenshot(self):
                    return np.full((720, 1280, 3), 90, np.uint8)

            nav = GameNavigator(_Dev(), ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
            task = opsi.OperationSirenTask(nav, {"opsi": {}})
            nav.vision.ocr.scan = lambda *a, c=clock, f=finish_at, **k: summary if c[0] >= 1000 + f else hud  # type: ignore[method-assign]
            nav.save_debug_screenshot = lambda *_a, **_k: None  # type: ignore[method-assign]
            with mock.patch.object(opsi, "is_opsi_auto_running", lambda _img, r=running: r), \
                    mock.patch.object(opsi.time, "time", lambda c=clock: c[0]):
                task._deadline = 1100.0
                self.assertIs(task._wait_auto_search_complete(timeout_sec=300), expected)
            self.assertLess(clock[0], 1000 + stop_before)

    def test_zone_logger_is_used_once_coordinates_run_out(self) -> None:
        """實機：換到的海域座標記錄儀一直躺在儲物艙，沒有被使用."""
        from types import SimpleNamespace
        from unittest import mock

        from al_bot.game.tasks import opsi

        # (記錄儀數量, 用了會不會出現新座標, 要不要清隱秘海域, 使用次數, 清掉的海域)
        cases = ((1, True, True, 1, ["NA海域東北D", "加勒比海C"]), (3, False, True, 1, ["NA海域東北D"]), (1, True, False, 0, []))
        for loggers, works, obscure, uses, cleared in cases:
            st = {"coords": ["NA海域東北D"], "loggers": loggers, "open": "", "uses": 0}
            done: list[str] = []

            def look(s=st):
                name = s["open"]
                if name == "記錄儀":
                    return GRAY, parse("海域座標記錄儀@618,277|查看詳情@882,440|使用1個@640,508"), SimpleNamespace(is_dialog=True, screen=Screen.DIALOG)
                if name.startswith("card:"):
                    return GRAY, parse("隱秘海域@180,312"), SimpleNamespace(is_dialog=False, screen=Screen.OPSI_OVERVIEW)
                if name:
                    return GRAY, parse(f"海域座標：{name}@618,277|查看詳情@882,440|查看@640,508"), SimpleNamespace(is_dialog=True, screen=Screen.DIALOG)
                items = [f"海域座標:{c}" for c in s["coords"]] + (["海域座標記錄儀"] if s["loggers"] else [])
                row = "|".join(f"{n}@{205 + 159 * i},231" for i, n in enumerate(items)) or "應急維修箱@205,231"
                return GRAY, parse(row), SimpleNamespace(is_dialog=False, screen=Screen.OPSI_CARGO)

            def tap(x, _y, label="", s=st, w=works):
                if label in ("查看海域座標", "選取座標記錄儀"):
                    i = round((x - 205) / 159)
                    s["open"] = s["coords"][i] if i < len(s["coords"]) else "記錄儀"
                elif label == "使用座標記錄儀":
                    s.update(open="", uses=s["uses"] + 1, loggers=s["loggers"] - 1)
                    if w:
                        s["coords"].append("加勒比海C")

            def expect(_pos, _screens, label="", s=st):
                s["open"] = "card:" + label.removeprefix("查看")
                return object()

            def leave(s=st):
                s["open"] = ""
                return True

            task = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask)
            task._ap_exhausted = False
            task._time_exceeded = lambda: False
            task.nav = SimpleNamespace(
                look=look, tap_and_expect=expect, cancel_dialog=lambda *_a, s=st: s.update(open=""),
                save_debug_screenshot=lambda *_a: None,
            )
            task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
            task.vision = None
            task._open_from_hud = lambda *_a, s=st: s.update(open="") or True
            task._ensure_opsi_hud = lambda: True
            task._leave_special_zone_if_needed = leave
            task._enter_zone_on_overview = lambda *_a: True

            def clear(zone_label, s=st, d=done, **_k):
                name = zone_label.split(" ", 1)[1]
                d.append(name)
                s["coords"].remove(name)
                return True

            task._run_auto_search_until_clear = clear
            stats = {"obscure_cleared": 0, "abyssal_cleared": 0}
            with mock.patch.object(opsi, "detect_dialog_gem_danger", lambda *_a: None):
                task._clear_coordinate_zones({"clear_obscure_zones": obscure, "clear_abyssal_zones": True}, stats)
            self.assertEqual((st["uses"], done, stats["obscure_cleared"]), (uses, cleared, len(cleared)))

    def test_story_skip_needs_the_story_toolbar(self) -> None:
        """實機：深淵閘門的劇情對話沒人處理，整個任務卡在那裡."""
        from al_bot.game.navigator import find_story_skip, read_story_choices

        story = parse("隱藏@975,37|自動跳過@1158,38|領航員-TB@183,564|警告：指揮官@627,620")
        self.assertEqual(find_story_skip(story)[1], 38)
        self.assertIsNone(find_story_skip(parse("跳過@1200,38|出擊@1160,540")))
        self.assertIsNone(find_story_skip(parse("隱藏@975,37|是否跳過@640,345")))

        # 深淵閘門：有選項時不再按跳過，改選「確認」；別的劇情選項一律離開
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        bar = "隱藏@975,37|自動跳過@1158,38|"
        for text, choices, expected in (
            ("請確認是否解除塞壬區域封鎖裝置進入海域的深處？", "確認@640,258|查閱作戰說明@640,344|離開@640,428", (640, 258)),
            ("要不要交出物資？", "交出@640,258|離開@640,344", (640, 344)),
        ):
            dev = _Device()
            dev.tap = lambda x, y, d=dev, **_k: d.taps.append((x, y))  # type: ignore[attr-defined]
            dev.sleep = lambda _s: None  # type: ignore[attr-defined]
            nav = GameNavigator(dev, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
            task = OperationSirenTask(nav, {"opsi": {}})
            page = GRAY.copy()
            for y in (258, 344, 428):
                page[y - 20 : y + 20, 280:1000] = 255  # 選項的白色長條
            self.assertTrue(task._handle_opsi_popups(page, parse(f"{bar}{choices}|{text}@300,620"), {}, {}))
            self.assertEqual(dev.taps, [expected])

        # 背景地圖透出來的「脫離」不是選項
        self.assertEqual(read_story_choices(GRAY, parse(f"{bar}脫離@727,360")), [])

    def test_question_mark_touching_the_fleet_arrow_is_seen(self) -> None:
        """實機：深淵閘門就在艦隊正前方一格，「?」和箭頭連成一塊，被當成箭頭忽略."""
        from al_bot.game.tasks.opsi import _RADAR_QUESTION_MARK, read_radar_targets

        def radar(*cells: tuple[int, int]) -> np.ndarray:
            img = np.full((720, 1280, 3), (120, 80, 60), np.uint8)
            cv2.fillPoly(img, [np.array([(1141, 219), (1149, 235), (1141, 231), (1133, 235)])], (255, 255, 255))
            for dx, dy in cells:
                x, y = round(1141 + dx * 11.7) - 5, round(227 + dy * 11.7) - 8
                for r, row in enumerate(_RADAR_QUESTION_MARK):
                    for c, dot in enumerate(row):
                        if dot == "#":
                            img[y + r, x + c] = 255
            return img

        self.assertEqual(read_radar_targets(radar()), [])
        self.assertEqual(read_radar_targets(radar((0, -1))), [("未知事件", 0, -1)])
        self.assertEqual(read_radar_targets(radar((-2, 0))), [("未知事件", -2, 0)])

    def test_unfinished_special_zone_stops_the_round(self) -> None:
        from al_bot.game.tasks.opsi import OperationSirenTask

        nav, dev = make_nav(
            "NA海域西E-深淵海域@216,26|擊破深淵海域中的塞壬守衛@1156,425|第一艦隊@214,658|儲物艙@679,658"
            "|情報@812,659|作戰總覽@1038,659|退出@1220,669"
        )
        task = OperationSirenTask(nav, {})
        task._deadline = float("inf")
        self.assertTrue(task._can_go_on())
        self.assertFalse(task._leave_special_zone_if_needed())
        self.assertFalse(task._can_go_on())
        self.assertEqual(dev.taps, [])

    def test_book_tier_follows_the_frame_colour_not_the_slot(self) -> None:
        """實機：金色攻擊書用完，紫書遞補到金書的位置."""
        from al_bot.game.tasks.daily_routine import build_tactical_grid_candidates, read_book_tier

        img = np.full((720, 1280, 3), 40, np.uint8)
        hues = {"rainbow": (95, 160), "gold": (23, 23), "purple": (128, 128), "blue": (102, 102)}
        slots = {(261, 342): "rainbow", (703, 342): "gold", (997, 342): "purple", (261, 458): "blue"}
        for (cx, cy), tier in slots.items():
            for x1, x2, hue in ((cx - 48, cx, hues[tier][0]), (cx, cx + 48, hues[tier][1])):
                colour = cv2.cvtColor(np.uint8([[[hue, 180, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
                img[cy - 45 : cy + 45, x1:x2] = colour
        for (cx, cy), tier in slots.items():
            self.assertEqual(read_book_tier(img, cx, cy), tier)
        books = build_tactical_grid_candidates(parse("EXP150%@1006,297"), img)
        self.assertEqual(len(books), 4)  # 空格不算書
        self.assertEqual([b.tier for b in books if b.has_bonus], ["purple"])

    def test_empty_academy_slot_goes_through_the_skill_page(self) -> None:
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        dock = "船塢@146,24|Lv.70@200,200|確定@1023,670"
        skills = "選擇技能@371,104|意外贈禮@481,160|Lv.1@904,160|開始課程@640,620"
        nav, dev = make_nav(dock, dock, dock, skills, skills, "戰術學院@175,26")
        self.assertFalse(DailyRoutineTask(nav, {})._assign_next_ship_and_book({}))  # 認不出書就不開始
        self.assertIn((640, 620), dev.taps)
        self.assertEqual(dev.taps[-1], (640, 620))

    def test_reward_popups_closed_on_the_way_are_counted(self) -> None:
        reward = "獲得道具@644,147|特裝原型@383,342|TOUCH TO CONTINUE@648,543|點擊繼續@641,561"
        nav, _ = make_nav(MAIN)
        self.assertTrue(nav.handle_common_popups(np.zeros((720, 1280, 3), np.uint8), parse(reward)))
        self.assertEqual(nav.reward_popups, 1)
        nav.handle_common_popups(np.zeros((720, 1280, 3), np.uint8), parse(MAIN))
        self.assertEqual(nav.reward_popups, 1)

    def test_zero_raids_explains_why(self) -> None:
        from al_bot.game.tasks.daily_raids import summarize_raids

        self.assertIn("都已用完", summarize_raids(0, ["戰術研修"], [], []))
        self.assertIn("沒找到：商船護送", summarize_raids(0, ["戰術研修"], ["商船護送"], []))
        self.assertIn("沒打完：兵裝訓練", summarize_raids(0, [], [], ["兵裝訓練"]))
        self.assertIn("共掃蕩/通關 6 次", summarize_raids(6, ["戰術研修"], [], []))

    def test_port_repair_respects_the_coin_limit(self) -> None:
        from al_bot.game.tasks.opsi import OperationSirenTask, read_repair_cost

        ask = "訊息@388,196|修復所有艦船需要：@634,327|*3800@657,362|取消@490,506|確定@790,507"
        self.assertEqual(read_repair_cost(parse(ask)), 3800)
        self.assertIsNone(read_repair_cost(parse("訊息@388,196|是否花費@634,327|*3800@657,362")))
        port = "作戰情報@1086,144|任務@707,658|補給@938,659|船塢@1169,659"
        dock = "船塢@147,24|修理@93,663|全部修理@248,663"
        for limit, pressed in ((5000, (790, 507)), (3000, (490, 506))):
            nav, dev = make_nav(port, dock, ask, *([ask] if limit > 3800 else []), dock)
            OperationSirenTask(nav, {})._repair_in_port({"repair_max_coins": limit})
            self.assertIn(pressed, dev.taps)
            self.assertNotIn((490, 506) if limit > 3800 else (790, 507), dev.taps)
        nav, dev = make_nav(port)
        self.assertFalse(OperationSirenTask(nav, {})._repair_in_port({"repair_max_coins": 0}))
        self.assertEqual(dev.taps, [])

    def test_wiped_fleet_is_replaced_by_the_next_one(self) -> None:
        """實機：第一艦隊全滅後還跟旗艦黏在一起，原本就停在那裡不動了."""
        from al_bot.game.tasks.opsi import OperationSirenTask, find_retreat_button, is_fleet_wiped

        self.assertEqual(find_retreat_button(parse("行動中脫離@680,360"))[1], 360)
        self.assertIsNone(find_retreat_button(parse("擊破深淵海域中的塞壬守衛@1156,425")))
        self.assertFalse(is_fleet_wiped(GRAY))  # 沒有扳手圖示（例如頭像列收起來）不算大破

        dev = _Device()
        dev.sleep = lambda _s: None  # type: ignore[attr-defined]
        current = ["第一艦隊"]
        rows = {435: "第四艦隊", 489: "第三艦隊", 541: "第二艦隊", 595: "第一艦隊"}

        def tap(x: int, y: int, **_k: object) -> None:
            dev.taps.append((x, y))
            current[0] = rows.get(y, current[0])

        dev.tap = tap  # type: ignore[attr-defined]
        nav = GameNavigator(dev, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        nav.look = lambda: (  # type: ignore[method-assign]
            GRAY,
            parse("|".join([f"{n}@207,{y}" for y, n in rows.items()] + [f"{current[0]}@214,658"])),
            ScreenState(Screen.OPSI_MAP),
        )
        task = OperationSirenTask(nav, {"opsi": {}})
        used: set[str] = set()
        order = []
        while task._switch_to_fresh_fleet(used):
            order.append(current[0])
        self.assertEqual(order, ["第二艦隊", "第三艦隊", "第四艦隊"])

    def test_boss_page_start_button_needs_withdraw_beside_it(self) -> None:
        from al_bot.game.tasks.opsi import find_boss_start

        page = parse("等級LV.112@148,305|100/100@407,610|撤退@921,659|開始戰鬥@1115,659")
        button, hp = find_boss_start(page)
        self.assertEqual((button.cx, hp), (1115, 100))
        self.assertIsNone(find_boss_start(parse("開始戰鬥@1115,659")))
        self.assertIsNone(find_boss_start(parse("撤退@921,659|自律尋敵@1115,659")))

    def test_abyssal_path_goes_around_known_walls(self) -> None:
        from al_bot.game.tasks.opsi import find_path, step_on_path

        self.assertEqual(find_path((0, 0), (3, 0), set()), [(1, 0), (2, 0), (3, 0)])
        path = find_path((0, 0), (2, 0), {(1, 0)})
        self.assertEqual((len(path), path[-1]), (4, (2, 0)))
        self.assertNotIn((1, 0), path)
        walled = {(1, 0), (-1, 0), (0, 1), (0, -1)}
        self.assertEqual(find_path((0, 0), (2, 0), walled), [])
        self.assertEqual(step_on_path((0, 0), [(1, 0), (2, 0), (3, 0), (4, 0)], 9), (3, 0))  # 畫面外點不到
        self.assertEqual(step_on_path((5, 5), [(5, 6), (5, 7)], 1), (0, 1))

    def test_siren_coordinates_are_recognised_as_abyssal(self) -> None:
        """實機：深淵海域的道具叫「塞壬座標」，只認「海域座標」時從來沒打過."""
        from al_bot.game.tasks.opsi import (
            find_coordinate_slots,
            is_siren_coordinate,
            read_coordinate_name,
            read_zone_corrosion,
        )

        self.assertEqual(find_coordinate_slots(parse("塞壬座標:西大..@523,230|能源補給箱（小..@849,232")), [(523, 148)])
        dlg = parse("塞壬座標:西大陸棚B@642,277|解析顯示座標位於侵蝕等級4的海域，將會@716,307|查看@639,509")
        self.assertEqual((read_coordinate_name(dlg), is_siren_coordinate(dlg)), ("西大陸棚B", True))
        self.assertFalse(is_siren_coordinate(parse("海域座標:NA海域東北D@642,277")))
        self.assertEqual(read_zone_corrosion(parse("DANGEROUS-侵蝕等級：4@306,218|攻擊適應性@1111,242")), 4)
        self.assertIsNone(read_zone_corrosion(parse("攻擊適應性@1111,242|115@1210,243")))

    def test_big_zone_is_not_abandoned_while_still_fighting(self) -> None:
        """實機：遠洋塞壬殲滅打了 8 分鐘只剩最後一隻，卻因單一海域時限到了而放棄."""
        from types import SimpleNamespace
        from unittest import mock

        from al_bot.game.tasks import opsi

        hud = [self._b("儲物艙", 822, 659), self._b("情報", 956, 659), self._b("作戰總覽", 1181, 659)]
        summary = [self._b("合計獲得獎勵", 352, 96), self._b("離開", 646, 621)]
        # (何時打完, 交戰到何時為止, 總時間, 結果, 最晚何時停)
        cases = (
            (800, 9999, 0, True, 820),
            (9999, 200, 0, False, 320),  # 早就沒在交戰：時限到就停
            (9999, 9999, 0, False, 920),  # 一直打不完：三倍為限
            (9999, 9999, 100, False, 350),  # 總時間仍然優先
        )
        for finish_at, fight_until, total, expected, stop_before in cases:
            clock = [1000.0]
            dev = SimpleNamespace(
                sleep=lambda s, c=clock: c.__setitem__(0, c[0] + s), tap=lambda *_a, **_k: None,
                screenshot=lambda: np.full((720, 1280, 3), 90, np.uint8),
            )
            nav = GameNavigator(dev, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
            nav.save_debug_screenshot = lambda *_a, **_k: None  # type: ignore[method-assign]
            nav.ensure_auto_battle = lambda *_a, **_k: None  # type: ignore[method-assign]
            nav.vision.ocr.scan = lambda *a, c=clock, f=finish_at, **k: summary if c[0] >= 1000 + f else hud  # type: ignore[method-assign]
            task = opsi.OperationSirenTask(nav, {"opsi": {}})
            real = opsi.classify_screen

            def classify(boxes, c=clock, u=fight_until, r=real):
                fighting = boxes is hud and c[0] < 1000 + u and int(c[0]) % 60 < 40
                return SimpleNamespace(screen=Screen.BATTLE, is_dialog=False) if fighting else r(boxes)

            with mock.patch.object(opsi, "is_opsi_auto_running", lambda _img: True), \
                    mock.patch.object(opsi, "classify_screen", classify), \
                    mock.patch.object(opsi.time, "time", lambda c=clock: c[0]):
                task._deadline = 1000.0 + total if total else 0
                self.assertIs(task._wait_auto_search_complete(timeout_sec=300), expected)
            self.assertLess(clock[0], 1000 + stop_before)

    def test_opsi_radar_guides_the_fleet_to_explored_tiles(self) -> None:
        from al_bot.game.tasks.opsi import pick_step_toward, read_radar_targets

        img = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(read_radar_targets(img), [])
        img[234:242, 1089:1101] = (40, 60, 230)  # 左 4 格、下 1 格的紅點
        img[175:183, 1137:1146] = (90, 230, 60)  # 正上方 4 格的補給箱
        self.assertEqual(read_radar_targets(img), [("敵艦", -4, 1), ("補給箱", 0, -4)])
        marked = img.copy()
        marked[159:175, 1180:1188] = (30, 190, 250)  # 貼在雷達右上邊緣的黃色任務目標，優先前往
        self.assertEqual(read_radar_targets(marked)[0], ("任務目標", 4, -5))
        axis = np.zeros((720, 1280, 3), np.uint8)
        axis[150:300, 1141] = 255  # 十字線不是目標
        axis[171:181, 1136:1145] = 255  # 剛好壓在十字線上的「?」
        axis[181:220, 1141] = 0
        axis[150:171, 1141] = 0
        self.assertEqual(read_radar_targets(axis), [("未知事件", 0, -4)])
        self.assertIsNone(pick_step_toward(img, (-4, 1)))  # 四周都是迷霧，不亂走
        img[330:390, 300:700] = (140, 115, 66)  # 看得到但超出移動範圍的深色海面，點了也不會動
        self.assertIsNone(pick_step_toward(img, (-4, 1)))
        img[330:390, 300:700] = (205, 175, 128)  # 左側同一列走得到
        self.assertEqual(pick_step_toward(img, (-4, 1)), (331, 360))
        self.assertIsNone(pick_step_toward(img, (0, -5)))

    def test_dorm_rest_report_is_confirmed_before_anything_else(self) -> None:
        """進後宅先跳經驗結算（實機文字）：要按右下的「確定」，不能一直點返回."""
        report = parse(
            "LEVEL121@397,139|EXP+17950@626,106|指揮官不在的 06:38:18 裡得到了充分的休息！@1000,474|"
            "一共消滅了14337的食物，獲得了17950的經驗~@1007,504|確定@1107,625"
        )
        nav, taps = GameNavigator.__new__(GameNavigator), []
        nav.device = SimpleNamespace(tap=lambda x, y, **_k: taps.append((x, y)), sleep=lambda _s: None)
        nav.vision = ScreenVision.__new__(ScreenVision)
        with mock.patch("al_bot.game.navigator.detect_dialog_gem_danger", lambda *_a: None), mock.patch(
            "al_bot.game.navigator.is_probability_info_popup", lambda *_a: False
        ):
            self.assertTrue(nav.handle_common_popups(GRAY, report))
        self.assertEqual(taps, [(1107, 625)])
        from al_bot.game.navigator import find_dorm_report_confirm

        self.assertIsNone(find_dorm_report_confirm(parse("是否購買食物@640,300|確定@1107,625")))

    def test_commission_list_is_read_once_and_not_scrolled_for_nothing(self) -> None:
        """限時與每日各看一次就記住；清單在最上面時不往上滑，派出去的不重看."""
        from al_bot.game.tasks.daily_routine import CommissionChoice, DailyRoutineTask

        def card(title, urgent, page, score):
            return CommissionChoice(title, title, urgent, page, 500, 300, score, False)

        pages = {
            (True, 0): [card("限時", True, 0, 50)], (True, 1): [],
            (False, 0): [card("高階", False, 0, 90)], (False, 1): [card("石油", False, 1, 70)], (False, 2): [],
        }
        for broken in (None, "高階"):
            task, log, sent, at = DailyRoutineTask.__new__(DailyRoutineTask), [], [], [None, 0]
            free = [3]

            def swipe(_x1, y1, _x2, y2, l=log, a=at, **_k):
                l.append("up" if y2 > y1 else "down")
                a[1] = max(0, a[1] - 1) if y2 > y1 else a[1] + 1

            def tap(_x, _y, label="", l=log, a=at, **_k):
                l.append(label)
                if "頁籤" in label:
                    a[0] = "緊急" in label

            def scan(_rules, urgent, page, l=log, a=at, p=pages):
                self.assertEqual((urgent, page), tuple(a))
                l.append(("scan", urgent, page))
                found = p.get((urgent, page), [])
                return found, {c.key for c in found}

            def dispatch(choice, _rules, _free, s=sent, f=free, b=broken):
                s.append(choice.title)
                f[0] -= choice.title != b
                return choice.title != b

            def reopen(t=task, a=at):
                a[:] = [None, 0]  # 重新進頁面，清單回到最上面
                t._commission_tab, t._commission_scrolled = None, 0
                return True

            task.device = SimpleNamespace(swipe=swipe, tap=tap, sleep=lambda _s: None)
            task.nav = SimpleNamespace(look=lambda: (None, parse("每日@55,160|緊急@55,260"), None))
            task._open_commission_page, task._claim_finished_commissions = reopen, lambda: None
            task._read_free_fleets = lambda f=free: f[0]
            task._scan_commission_cards, task._dispatch_commission = scan, dispatch
            result = task._run_commission({})
            self.assertEqual(sent[:3], ["高階", "石油", "限時"])  # 照分數，不必每派一個就重看
            first_send = log.index(("scan", False, 0))
            self.assertNotIn("up", log[:log.index(("scan", True, 0))])
            self.assertLess(log.index(("scan", True, 0)), first_send)
            if broken is None:
                self.assertEqual(log.count(("scan", True, 0)), 1)
                self.assertIn("全數出動", result)
            else:  # 有一個派不出去：看完剩下的就停，不會無限重試
                self.assertEqual(sent.count("高階"), 1)

    def test_finished_commissions_are_settled_and_counted(self) -> None:
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        result = [self._b("委託成功", 327, 126), self._b("日常資源開發VI", 439, 170), self._b("科隆·META", 168, 447)]
        reward = [self._b("獲得道具", 643, 221), self._b("石油", 640, 416), self._b("點擊繼續", 640, 486)]
        page = [self._b("委託", 140, 27), self._b("4/4", 1100, 40)]
        self.assertIs(classify_screen(result).screen, Screen.COMMISSION_RESULT)
        task = DailyRoutineTask.__new__(DailyRoutineTask)
        queue = [result, result, reward, result, reward, page]

        class _Nav:
            def look(self):
                boxes = queue.pop(0)
                return None, boxes, classify_screen(boxes)

        class _Dev:
            def tap(self, *_a, **_k):
                pass

            def sleep(self, _s):
                pass

        task.nav, task.device, task._commission_claims = _Nav(), _Dev(), 0
        self.assertIs(task._settle_commission_results(), Screen.COMMISSION)
        self.assertEqual(task._commission_claims, 2)

    def test_auto_battle_is_turned_back_on(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.navigator import GameNavigator

        on, off = [self._b("停止自律", 57, 46)], [self._b("自律戰鬥", 57, 46)]
        hud = [self._b("作戰總覽", 1182, 658)]
        frames, taps = [off, on, on, hud], []
        nav = GameNavigator.__new__(GameNavigator)
        nav.device = SimpleNamespace(tap=lambda x, y, **_k: taps.append((x, y)), sleep=lambda _s: None)

        def look():
            boxes = frames.pop(0)
            return None, boxes, classify_screen(boxes)

        nav.look = look
        self.assertTrue(nav.wait_out_battle(frames.pop(0)))
        self.assertEqual(taps, [(57, 46)])  # 只在關閉時點一次，自動進行中不碰
        self.assertEqual(frames, [])

    def test_waiting_research_is_moved_into_the_queue(self) -> None:
        """實機：研究室裡「等待進行」的項目占住位置，要先放進隊列才能開下一項."""
        from types import SimpleNamespace

        from al_bot.game.tasks.research import ResearchTask

        page = [self._b("查看詳情", 213, 526), self._b("等待進行", 1133, 524)]
        for full, expected in ((False, ("進行中項目", True)), (True, ("", False))):
            task, taps = ResearchTask.__new__(ResearchTask), []
            state = SimpleNamespace(screen=Screen.RESEARCH)
            task.nav = SimpleNamespace(look=lambda s=state: (None, page, s))
            task.device = SimpleNamespace(tap=lambda x, y, t=taps, **_k: t.append(x), sleep=lambda _s: None)
            task._join_queue = lambda: True
            self.assertEqual(task._select_and_start_best({}, allow_refresh=True, queue_full=full), expected)
            self.assertEqual(taps, [] if full else [1133])

    def test_same_research_card_is_recognised_after_the_cards_rotate(self) -> None:
        from al_bot.game.tasks.research import research_card_key

        self.assertEqual(research_card_key("研究委託 PICK UP T-018-MI 小型項目"), research_card_key("PICK UP 研究委託 T-018-MI"))
        self.assertNotEqual(research_card_key("Q-068-MI"), research_card_key("Q-063-MI"))

    def test_blocked_research_is_only_stopped_when_nothing_was_paid(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.tasks.research import ResearchTask, research_costs

        DARK = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIs(ResearchTask(SimpleNamespace(device=None, vision=None), {})._stop_blocked_project(GRAY, parse("(0/5)@960,538|停止研發@407,582")), False)  # type: ignore[arg-type]
        blocked = "研發消耗@846,372|{cost}研發完成條件@863,497|通關第8章及後續任意主線關卡5次({n}/5)@960,538|停止研發@407,582|加入隊列@597,581"
        dialog = "訊息@388,196|確定終止研發嗎？將不返還材料@639,344|取消@490,506|確定@790,507"
        self.assertEqual(research_costs(parse("21396/6000@955,466|85/30@860,466|(0/5)@960,538")), [(21396, 6000), (85, 30)])
        for cost, n, shown, stopped in (
            ("", 0, dialog, True), ("", 2, dialog, False), ("21396/6000@955,466|", 0, dialog, False),
            ("", 0, "訊息@388,196|確定要購買嗎@639,344|取消@490,506|確定@790,507", False),
        ):
            taps: list[str] = []
            looks = [parse(shown), parse("軍部科研室@200,30")]
            nav = SimpleNamespace(
                device=SimpleNamespace(tap=lambda *_a, label="", **_k: taps.append(label), sleep=lambda _s: None),
                vision=None,
                look=lambda: (GRAY, looks[0], classify_screen(looks[0])) if len(looks) == 1 else (GRAY, (b := looks.pop(0)), classify_screen(b)),
                cancel_dialog=lambda *_a: taps.append("cancel"),
                confirm_dialogs=lambda what: taps.append(what) or "confirmed",
            )
            task = ResearchTask(nav, {"research": {}})  # type: ignore[arg-type]
            self.assertIs(task._stop_blocked_project(DARK, parse(blocked.format(cost=cost, n=n))), stopped, (cost, n))
            self.assertEqual("終止研發" in taps, stopped)

    def test_research_with_unmet_condition_is_not_queued_or_picked(self) -> None:
        """實機 B-268：要先通關 5 次，「加入隊列」是灰的；不能一直按，也不能再選這種占住研究室."""
        from al_bot.game.tasks.research import ResearchCandidate, ResearchTask, unmet_condition

        detail = "研發消耗@846,372|研發完成條件@863,497|通關第8章及後續任意主線關卡5次(0/5)@960,538|{}@407,582"
        waiting = parse(detail.format("停止研發") + "|加入隊列@597,581")
        self.assertIn("(0/5)", unmet_condition(waiting) or "")
        self.assertIsNone(unmet_condition(parse("研發消耗@846,372|研發完成條件@863,497|通關關卡5次(5/5)@960,538")))
        self.assertIsNone(unmet_condition(parse("120/3@955,466|停止研發@407,582")))

        def make(pages):
            task, taps = ResearchTask.__new__(ResearchTask), []
            state = SimpleNamespace(screen=Screen.RESEARCH)
            task.nav = SimpleNamespace(look=lambda: (None, pages.pop(0) if len(pages) > 1 else pages[0], state))
            task.device = SimpleNamespace(tap=lambda *_a, label="", **_k: taps.append(label), sleep=lambda _s: None)
            task._failed_cards, task._refresh_tried, task._blocked_by = set(), True, None
            return task, taps

        lab = parse("查看詳情@213,526|等待進行@682,577")
        task, taps = make([lab, waiting, lab])
        self.assertEqual(task._select_and_start_best({}, allow_refresh=False), ("", False))
        self.assertIn("(0/5)", task._blocked_by)
        self.assertEqual(taps, ["開啟研究室裡的科研"])

        idle = parse("查看詳情@213,526")
        task, taps = make([idle, parse(detail.format("確認研發")), idle])
        task._scan_candidates = lambda: [ResearchCandidate(0, "數據收集 B-268-MI", "purple", 164, 300)]
        self.assertEqual(task._select_and_start_best({}, allow_refresh=False), ("", False))
        self.assertNotIn("確認研發", taps)

    def test_weekly_missions_and_guild_supply_are_claimed(self) -> None:
        """實機：「全部」分頁不含每週任務；大艦隊補給按鈕寫的是「領取獎勵」，領過寫「已領取」."""
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        rows = parse("領取@1172,137|領取@1172,292|領取@1172,447")
        claim_all = parse("全部領取@1071,22")
        for weekly_done, expected in (([claim_all + rows, rows], ["全部", "每週", "全部領取"]), ([rows, rows], ["全部", "每週", "單項"])):
            task, state = DailyRoutineTask.__new__(DailyRoutineTask), {"tab": 175, "left": 1}
            log = ["全部"]

            def tap(x, y, label="", st=state, l=log, **_k):
                if x == 51:
                    st["tab"] = y
                    l.append("每週" if y == 569 else str(y))
                else:
                    st["left"] -= 1
                    l.append("全部領取" if y < 75 else "單項" if y == 292 else f"錯的{y}")

            def red(_img, roi, st=state):
                if roi[0] < 200:
                    return roi[1] == 569 - 72 and st["tab"] == 175
                return st["left"] > 0 and roi[1] == 292 - 80  # 最上面 915/950 的「領取」是灰的

            task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                return_to_main=lambda: True, find_and_tap=lambda **_k: True, capture=lambda: GRAY,
                handle_common_popups=lambda *_a: False,
            )
            task.vision = SimpleNamespace(
                has_red_dot=red,
                ocr=SimpleNamespace(scan=lambda _i, st=state, p=weekly_done: [] if st["tab"] == 175 else p[0 if st["left"] else 1]),
            )
            self.assertEqual(task._run_missions(), "領取1批")
            self.assertEqual(log, expected)

        for text, expected_taps in (("領取獎勵", 1), ("領取", 1), ("已領取", 0)):
            task, taps = DailyRoutineTask.__new__(DailyRoutineTask), []
            task.device = SimpleNamespace(tap=lambda *_a, t=taps, **_k: t.append(1), sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                look=lambda t=text: (GRAY, parse(f"{t}@1155,636"), None), handle_common_popups=lambda *_a: True
            )
            self.assertIs(task._claim_guild_supply(), bool(expected_taps))
            self.assertEqual(len(taps), expected_taps)

    def test_strategic_panel_options_that_stop_the_sweep_are_changed(self) -> None:
        """實機面板：信標滿 100 點提示、自動提交道具「關」會讓計劃作戰一直停；已經對的不要再點."""
        from al_bot.game.tasks import opsi

        ticks = {"商人": 526, "裝置": 451, "信標": 625, "提交": 452}  # 勾選框 x；商人已經是「否」
        rows = [("是否因神秘商人暫停", "商人", 414), ("是否因塞壬裝置暫停", "裝置", 522),
            ("信標數據點數提示", "信標", 630), ("自律時自動提交道具", "提交", 738),
        ]
        view, taps = {"scroll": 0}, []

        def visible():
            return [(t, k, y - view["scroll"]) for t, k, y in rows if 275 <= y - view["scroll"] <= 425]

        def draw():
            img = np.full((720, 1280, 3), 90, np.uint8)
            for _t, k, y in visible():
                img[y + 30:y + 40, ticks[k] - 6:ticks[k] + 6] = (60, 255, 120)
            return img

        def tap(x, y, label="", **_k):
            taps.append(label)
            key = next(k for _t, k, ry in visible() if ry + 35 == y)
            ticks[key] = x

        task = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask)
        task.device = SimpleNamespace(
            tap=tap, sleep=lambda _s: None, swipe=lambda *_a, **_k: view.__setitem__("scroll", min(340, view["scroll"] + 116))
        )
        task.nav = SimpleNamespace(
            look=lambda: (draw(), parse("|".join(f"{t}@502,{y}" for t, _k, y in visible())), None), capture=draw
        )
        task._tune_panel()
        self.assertEqual(ticks, {"商人": 526, "裝置": 526, "信標": 451, "提交": 524})
        self.assertEqual(taps, ["是否因塞壬裝置暫停-否", "信標數據點數提示-關", "自律時自動提交道具-開"])

    def test_open_drawer_is_reused(self) -> None:
        """退回來時抽屜還開著就直接用，不關掉再打開；要回母港的步驟照樣會關."""

        nav, taps = GameNavigator.__new__(GameNavigator), []
        drawer = parse("軍事委託@120,270|戰術學院@120,415|前往@465,290|前往@465,433")
        nav.last_screenshot = GRAY
        nav.look = lambda: (GRAY, drawer, ScreenState(Screen.DRAWER, ()))
        nav.capture = lambda: GRAY
        nav.vision = SimpleNamespace(
            is_screen_dark=lambda _i: False,
            ocr=SimpleNamespace(scan=lambda _i: drawer, find_first=lambda _i, _n, boxes=None, **_k: boxes[1]),
        )
        nav.tap_and_expect = lambda pos, _e, label: taps.append((pos, label)) or True
        with mock.patch("al_bot.game.navigator.classify_screen", lambda _b: ScreenState(Screen.DRAWER, ())):
            self.assertTrue(nav.open_from_drawer("戰術學院", {Screen.TACTICAL}, label="戰術學院"))
        self.assertEqual(taps, [((465, 433), "抽屜前往戰術學院")])

    def test_shop_purchase_needs_the_button_and_the_reward(self) -> None:
        """實機商品視窗：「兌換數量」不是按鈕；沒看到「獲得道具」不能算買到."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi_shop import OpsiShopTask

        dialog = [
            self._b("效能樣本-恢復", 605, 122), self._b("兌換數量:", 470, 329), self._b("1", 640, 329),
            self._b("取消", 488, 638), self._b("兌換", 791, 638),
        ]
        reward = [self._b("獲得道具", 643, 221), self._b("點擊繼續", 640, 486)]
        toast = [self._b("特别兌換", 196, 28), self._b("購買成功！", 633, 322)]  # 特別兌換頁沒有獎勵畫面
        for after, bought in ((reward, True), (toast, True), (dialog, False)):
            task, taps, cancelled = OpsiShopTask.__new__(OpsiShopTask), [], []
            task.nav = SimpleNamespace(
                look=lambda b=after: (None, b, classify_screen(b)),
                cancel_dialog=lambda *_a, c=cancelled: c.append(1),
            )
            task.device = SimpleNamespace(tap=lambda x, y, t=taps, **_k: t.append((x, y)), sleep=lambda _s: None)
            self.assertIs(task._confirm_purchase(dialog, "樣本"), bought)
            self.assertEqual(taps[0], (791, 638))
            self.assertEqual(len(cancelled), 0 if bought else 1)

    # 實機 PORT STORE 的品名／標價／剩餘次數（第一列已解鎖、第二列未解鎖）
    LIVERPOOL = (
        "特別兌換憑證@417,331|裝備研發物資..@582,331|能源補給箱@1049,331|100@464,365|20@629,365|1000@1098,365|"
        "可兌换次數 52/200@423,394|可兌换次數@552,394|1/10@632,395|4/4@1115,394|安全海域進度解鎖@427,437|"
        "未解鎖@384,542|特別兌換憑證@418,597|100@464,631|可兌换次數200/200@422,661"
    )

    @staticmethod
    def _paint(img: np.ndarray, x: int, y: int, bgr: tuple[int, int, int]) -> None:
        img[y - 14:y + 14, x - 14:x + 14] = bgr

    def test_store_cards_are_read_with_currency_and_lock(self) -> None:
        from al_bot.game.tasks.opsi_shop import read_store_cards

        img = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self._paint(img, 386, 365, (30, 90, 220))  # 橘：作戰補給憑證
        self._paint(img, 546, 365, (220, 40, 160))  # 紫：特別兌換憑證
        self._paint(img, 1026, 365, (130, 20, 230))  # 洋紅：鑽石，不能當成大世界貨幣
        cards = read_store_cards(img, parse(self.LIVERPOOL))
        self.assertEqual(
            [(c.name, c.price, c.left, c.currency, c.locked) for c in cards],
            [
                ("特別兌換憑證", 100, 52, "coin", False), ("裝備研發物資..", 20, 1, "token", False),
                ("能源補給箱", 1000, 4, "", False), ("特別兌換憑證", 100, 200, "", True),
            ],
        )

    def test_a_price_read_backwards_is_not_trusted(self) -> None:
        from al_bot.game.tasks.opsi_shop import read_store_cards

        img = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self._paint(img, 1026, 386, (220, 40, 160))
        cards = read_store_cards(img, parse("裝備研發圖紙..@1062,352|05@1108,386|可兌换次数@1033,416|5/5@1114,416"))
        self.assertEqual([(c.price, c.left, c.currency) for c in cards], [(None, 5, "token")])

    def _stock(self):
        from al_bot.game.tasks.opsi_shop import StoreCard

        return [
            StoreCard("效能樣本-恢..", 10, 4, "token", 578, 331, tab=0),
            StoreCard("海域座標記錄..", 3000, 1, "coin", 1058, 331, tab=0),
            StoreCard("特別兌換憑證", 100, 52, "coin", 418, 331, tab=1),
            StoreCard("裝備研發物資..", 20, 1, "token", 578, 331, tab=1),
            StoreCard("超空泡發生器", 5, 10, "token", 418, 331, tab=2),
            StoreCard("機密實驗計劃", 100, 2, "token", 418, 331, tab=3),
            StoreCard("機密實驗計劃", 100, 4, "token", 418, 597, locked=True, tab=3),
            StoreCard("常規實驗計劃", 20, 3, "token", 578, 331, tab=3),
        ]

    def test_research_goods_come_first_across_all_ports(self) -> None:
        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.opsi_shop import pick_next_purchase

        cfg = DEFAULT_CONFIG["opsi_shop"]
        # 紫幣不夠：先用黃幣換，不是先買排在最前面的紐約樣本
        card, item = pick_next_purchase(self._stock(), cfg, {"token": 2, "coin": 25413})
        self.assertEqual((card.name, item), ("特別兌換憑證", "special_token"))
        # 換不到更多時，照優先順序挑買得起的
        stock = [c for c in self._stock() if c.name != "特別兌換憑證"]
        for tokens, name in ((250, "機密實驗計劃"), (54, "超空泡發生器")):
            self.assertEqual(pick_next_purchase(stock, cfg, {"token": tokens, "coin": 0})[0].name, name)
        # 金色都買完了才輪到紫色
        purple = [c for c in stock if c.name not in ("機密實驗計劃", "超空泡發生器") and c.price != 20 or c.name == "常規實驗計劃"]
        self.assertEqual(pick_next_purchase(purple, cfg, {"token": 54, "coin": 0})[0].name, "常規實驗計劃")
        self.assertIsNone(pick_next_purchase(stock, cfg, {"token": 2, "coin": 100}))
        # 紫幣已經夠買齊就不必再換；沒勾選也不換
        self.assertNotEqual(pick_next_purchase(self._stock(), cfg, {"token": 9999, "coin": 25413})[1], "special_token")
        off = {**cfg, "enabled_items": [i for i in cfg["enabled_items"] if i != "special_token"]}
        self.assertNotEqual(pick_next_purchase(self._stock(), off, {"token": 2, "coin": 25413})[1], "special_token")

    def test_store_sweep_reads_every_port_from_the_top(self) -> None:
        """模擬商店：換分頁不會重設捲動位置；要先換憑證再買研發品，並買到第二頁的東西."""
        from types import SimpleNamespace

        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.opsi_shop import OpsiShopTask, StoreCard

        def card(name, price, left, currency, locked=False):
            return StoreCard(name, price, left, currency, 418, 331, locked=locked)

        pages = {
            (0, 0): [card("效能樣本-恢..", 10, 4, "token")], (0, 1): [card("海域座標記錄..", 9000, 1, "coin", True)],
            (1, 0): [card("特別兌換憑證", 100, 52, "coin")], (1, 1): [card("能源補給箱", 2500, 8, "coin", True)],
            (2, 0): [card("超空泡發生器", 5, 1, "token")], (2, 1): [card("結晶化熱強鋼", 5, 1, "token"), card("x", 1, 1, "", True)],
            (3, 0): [card("常規實驗計劃", 20, 2, "token")], (3, 1): [card("機密實驗計劃", 100, 4, "token", True)],
        }
        wallet, at, order = {"token": 6, "coin": 5300}, [3, 1], []
        task = OpsiShopTask.__new__(OpsiShopTask)
        task.purchases = {}
        task.config = {}

        def swipe(_x1, y1, _x2, y2, *_a, **_k):
            at[1] = min(1, at[1] + 1) if y1 > y2 else max(0, at[1] - 1)

        def read(tab, page):
            self.assertEqual((tab, page), tuple(at))
            for c in pages[tab, page]:
                c.tab, c.page = tab, page
            return list(pages[tab, page]), dict(wallet)

        def buy(c, _item, _cfg, use_max=True):
            qty = min(c.left, wallet[c.currency] // c.price) if use_max else 1
            wallet[c.currency] -= qty * c.price
            c.left -= qty
            if c.name == "特別兌換憑證":
                wallet["token"] += qty
            order.append(c.name)
            return c.name, qty

        task.device = SimpleNamespace(swipe=swipe, sleep=lambda _s: None)
        task._open_store_tab = lambda tab: at.__setitem__(0, tab)
        task._read_store_page, task._buy_card = read, buy
        task._sweep_store([0, 1, 2, 3], DEFAULT_CONFIG["opsi_shop"], 16)
        self.assertEqual(order, ["特別兌換憑證", "超空泡發生器", "結晶化熱強鋼", "常規實驗計劃"])
        self.assertEqual(wallet, {"token": 8, "coin": 100})

    def test_goods_hidden_by_the_batch_button_are_opened_to_read(self) -> None:
        """最底一排右邊兩格的標價被「批量購買」蓋住：點開看品名後照買；認不出貨幣的不買."""
        from types import SimpleNamespace

        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.opsi_shop import OpsiShopTask, StoreCard

        def rows(page):
            top = [StoreCard("裝備研發圖紙..", 300, 1, "token", 898, 337), StoreCard("常規實驗計劃", 20, 0, "", 418, 337)]
            low = [StoreCard("裝備研發圖紙", None, 2, "", 1058, 631), StoreCard("神秘商品", None, 1, "", 898, 631)]
            return top if page == 0 else low

        task = OpsiShopTask.__new__(OpsiShopTask)
        task.config, task.purchases = {}, {}
        opened, bought, at, wallet = [], [], [0], {"token": 900, "coin": 0}
        dialog = parse("裝備研發圖紙UR型@629,122|取消@488,638|兌換@790,637")
        task.device = SimpleNamespace(
            swipe=lambda _x, a, _y, b, *_: at.__setitem__(0, 1 if a > b else 0), sleep=lambda _s: None,
            tap=lambda x, y, label="": opened.append((x, y)),
        )
        task.nav = SimpleNamespace(look=lambda: (None, dialog, None), cancel_dialog=lambda *_a: True)
        task._open_store_tab = lambda _tab: None

        def read(tab, page):
            cards = rows(at[0])
            for c in cards:
                c.tab, c.page = tab, page
                if (tab, c.cx) in task._covered_names and c.cy > 575:
                    c.name, c.currency = task._covered_names[(tab, c.cx)]
                if c.name in bought or (c.price == 300 and "plan" in bought):
                    c.left = 0
            return cards, dict(wallet)

        def buy(card, item, _cfg, _use_max=True):
            self.assertEqual(item, "ur_design_plan")
            bought.append(card.name if card.price is None else "plan")
            return card.name, 1

        task._read_store_page, task._buy_card = read, buy
        task._sweep_store([3], DEFAULT_CONFIG["opsi_shop"], 16)
        self.assertEqual(opened, [(1058, 565)])
        self.assertEqual(sorted(bought), ["plan", "裝備研發圖紙UR型"])

    def test_coins_are_kept_for_the_next_token_tier(self) -> None:
        """再壓制幾個海域就能換的憑證，要先留下黃幣；補給箱不受限制."""
        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.opsi_shop import StoreCard, coin_reserve, pick_next_purchase

        cfg = DEFAULT_CONFIG["opsi_shop"]
        logger = StoreCard("海域座標記錄..", 9000, 2, "coin", 1058, 395, tab=0)
        ap_box = StoreCard("能源補給箱", 1000, 4, "coin", 1058, 331, tab=1)
        tiers = [
            StoreCard("特別兌換憑證", 100, 200, "", 418, 597, locked=True, tab=1),
            StoreCard("特別兌換憑證", 100, 400, "", 418, 367, locked=True, tab=1, page=1),
        ]
        self.assertEqual(coin_reserve(tiers, cfg), 20000)
        self.assertIsNone(pick_next_purchase([logger, *tiers], cfg, {"token": 0, "coin": 22364}))
        self.assertIs(pick_next_purchase([logger, *tiers], cfg, {"token": 0, "coin": 29000})[0], logger)
        self.assertIs(pick_next_purchase([logger, ap_box, *tiers], cfg, {"token": 0, "coin": 22364})[0], ap_box)
        self.assertIs(pick_next_purchase([logger], cfg, {"token": 0, "coin": 22364})[0], logger)

    def test_opsi_plan_unlocks_the_shop_first(self) -> None:
        """港口商店跟著已壓制海域數解鎖：沒滿 50 先壓制；全開或快重置就先打會消失的座標與要塞."""
        from datetime import date

        from al_bot.game.tasks.opsi import describe_unlock, plan_stages, read_suppressed_zones
        from al_bot.game.tasks.opsi_shop import days_to_reset

        info = "出海里程@208,487|999@222,512|壓制統計@340,487|9@370,512|海域探索@200,567|109/360@334,569"
        self.assertEqual(read_suppressed_zones(parse(info)), 9)
        self.assertEqual(read_suppressed_zones(parse(info.replace("|9@", "|25@"))), 25)
        self.assertIsNone(read_suppressed_zones(parse(info.replace("9@370", "?@370"))))
        self.assertIsNone(read_suppressed_zones(parse("作戰情報@170,135")))
        self.assertIn("再 5 個", describe_unlock(25))
        self.assertIn("全部解鎖", describe_unlock(50))

        self.assertEqual([days_to_reset(date(2026, 12, d)) for d in (1, 24, 31)], [31, 8, 1])
        self.assertEqual(days_to_reset(date(2027, 2, 28)), 1)

        unlock = ["suppress", "coordinates", "stronghold", "farm"]
        rewards = ["coordinates", "stronghold", "suppress", "farm"]
        for args, expected in (
            ((25, 8), unlock), ((None, 8), unlock), ((50, 8), rewards), ((25, 5), rewards),
            ((25, 2, "unlock"), unlock), ((3, 30, "rewards"), rewards), ((25, 8, "寫錯了"), unlock),
        ):
            self.assertEqual(plan_stages(*args), expected, args)

    def test_opsi_buys_boxes_and_goes_on_when_ap_runs_out(self) -> None:
        """行動力用完：買得到補給箱就接著打，買不到或玩家不同意就結束."""
        import time

        from al_bot.game.tasks import opsi

        shop_on = {"enabled": True}
        for cfg, shop_cfg, bought, minutes, expected in (
            ({}, shop_on, 1, 30, True), ({}, shop_on, 0, 30, False),
            ({"auto_use_ap_box": False}, shop_on, 1, 30, False), ({"ap_box_min_reserve": 5}, shop_on, 1, 30, False),
            ({}, {**shop_on, "enabled_items": ["t4_general"]}, 1, 30, False), ({}, {"enabled": False}, 1, 30, False),
            ({}, shop_on, 1, 5, False),
        ):
            task, trips = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), []
            task.nav, task.config = None, {"opsi_shop": shop_cfg}
            task._ap_exhausted, task._ap_refill_error, task._saving_boxes = True, False, False
            task._deadline = time.time() + minutes * 60
            task._travel_to_port = lambda name, *_a, t=trips: t.append(name) or True
            task._ensure_ap = lambda *_a: True
            with mock.patch.object(opsi, "OpsiShopTask", lambda *_a, b=bought: SimpleNamespace(buy_ap_boxes=lambda: b)):
                self.assertIs(task._restock_ap(cfg, {"port_actions": 0}), expected, (cfg, shop_cfg, bought, minutes))
            self.assertIs(task._ap_exhausted, not expected)
            self.assertEqual(bool(trips), expected or bought == 0)
        # 進度達標而留著補給箱時，不能又跑去港口花黃幣買新的（實機發生過）
        task._ap_exhausted, task._saving_boxes, task._deadline = True, True, time.time() + 1800
        task._travel_to_port = lambda *_a: self.fail("不該去港口")
        task.config = {"opsi_shop": shop_on}
        self.assertFalse(task._restock_ap({}, {"port_actions": 0}))

    def test_coins_buy_boxes_first_and_skip_poor_loggers(self) -> None:
        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks import opsi_shop
        from al_bot.game.tasks.opsi_shop import StoreCard, pick_next_purchase

        cfg, opsi_cfg = DEFAULT_CONFIG["opsi_shop"], DEFAULT_CONFIG["opsi"]
        box = StoreCard("能源補給箱", 2500, 8, "coin", 1058, 331, tab=1)
        stock, money = [box, *self._stock()], {"token": 2, "coin": 25413}
        with mock.patch.object(opsi_shop, "days_to_reset", lambda: 8):
            self.assertIs(pick_next_purchase(stock, cfg, money, opsi_cfg)[0], box)
            self.assertEqual(pick_next_purchase(stock, {**cfg, "ap_box_first": False}, money, opsi_cfg)[1], "special_token")
            self.assertEqual(pick_next_purchase(stock, cfg, {**money, "coin": 2400}, opsi_cfg)[1], "special_token")
        with mock.patch.object(opsi_shop, "days_to_reset", lambda: 1):  # 最後一天買了來不及用
            self.assertEqual(pick_next_purchase(stock, cfg, money, opsi_cfg)[1], "special_token")

        rich, strong = {"token": 0, "coin": 200000}, {**opsi_cfg, "clear_abyssal_zones": True, "abyssal_max_corrosion": 5}
        for name, price, who, wanted in (
            ("海域座標記錄..", 1000, opsi_cfg, False), ("海域座標記錄..", 3000, opsi_cfg, True),
            ("塞壬座標記錄..", 36000, opsi_cfg, False), ("塞壬座標記錄..", 60000, strong, True),
            ("塞壬座標記錄..", 100000, strong, False),
        ):
            card = StoreCard(name, price, 1, "coin", 418, 331)
            self.assertIs(pick_next_purchase([card], cfg, rich, who) is not None, wanted, (name, price))

    def test_campaign_logger_costs_oil_only_when_everything_matches(self) -> None:
        """5000 石油的記錄儀：標價、庫存、視窗品名、鑽石檢查都對才按兌換，換到後要去儲物艙使用."""
        from al_bot.game.tasks import opsi_shop
        from al_bot.game.tasks.opsi_shop import OpsiShopTask, find_campaign_logger

        shop = "特別兌換@196,28|戰役訊息記錄儀@353,323|5000@390,348|可兌换次數@330,373|1/1@395,373|檔案座標記錄..@1001,323|800@1030,348"
        self.assertEqual(find_campaign_logger(parse(shop)), (353, 323))
        for bad in (shop.replace("1/1", "0/1"), shop.replace("5000@", "800@"), shop.replace("戰役訊息", "檔案座標")):
            self.assertIsNone(find_campaign_logger(parse(bad)))

        dialog = "兌换@385,197|EXCHANGE@471,212|戰役訊息記錄儀@616,276|取消@500,509|兌換@785,509"
        reward = "獲得道具@644,222|購買成功！@632,322|點擊繼續@645,487"
        for pages, gem, bought in (
            ([shop, dialog, reward], None, True), ([shop, dialog, shop], None, False),
            ([shop, dialog.replace("戰役訊息", "檔案座標")], None, False), ([shop, dialog], "鑽石", False),
            ([shop.replace("1/1", "0/1")], None, False),
        ):
            task, taps, queue = OpsiShopTask.__new__(OpsiShopTask), [], [parse(p) for p in pages]
            task.nav = SimpleNamespace(
                look=lambda q=queue: (None, q[0], classify_screen(q.pop(0))), cancel_dialog=lambda *_a: True
            )
            task.device = SimpleNamespace(tap=lambda x, y, t=taps, **_k: t.append((x, y)), sleep=lambda _s: None)
            task.vision, task._opsi = None, SimpleNamespace(_open_from_hud=lambda *_a: True, _ensure_opsi_hud=lambda: True)
            task.use_campaign_logger = lambda: True
            with mock.patch.object(opsi_shop, "detect_dialog_gem_danger", lambda *_a, g=gem: g):
                self.assertIs(task.buy_campaign_logger(), bought)
            self.assertEqual((785, 509) in taps, gem is None and len(pages) == 3)

    def test_old_shop_config_keeps_its_behaviour(self) -> None:
        """舊設定沒有新項目：研發物資箱與實驗計劃沿用「金色研發素材」的勾選與順位，也不會自動換憑證."""
        from al_bot.game.tasks.opsi_shop import pick_next_purchase, score_opsi_shop_item

        old = {"priority_order": ["t4_general", "gear_lab_gold_mat", "tuning_sample"]}
        on = {**old, "enabled_items": ["gear_lab_gold_mat"]}
        off = {**old, "enabled_items": ["tuning_sample"]}
        for name in ("裝備研發物資..", "機密實驗計劃"):
            self.assertGreater(score_opsi_shop_item(name, on)[0], 0)
            self.assertEqual(score_opsi_shop_item(name, off)[0], 0)
        self.assertIsNone(pick_next_purchase(self._stock(), on, {"token": 2, "coin": 25413}))

    def test_bulk_purchase_uses_max_and_stops_on_gems(self) -> None:
        from types import SimpleNamespace

        from al_bot.config import DEFAULT_CONFIG
        from al_bot.game.tasks.opsi_shop import OpsiShopTask, StoreCard

        base = "兌換數量:@470,329|MAX@797,326|取消@488,638|兌換@790,637"
        title = [OCRBox("常規實驗計劃", normalize_text("常規實驗計劃"), 0.95, 530, 112, 660, 132)]
        one, three = title + parse("1@640,329|" + base), title + parse("3@640,329|" + base)
        reward = parse("獲得道具@643,221|點擊繼續@640,486")
        gem = title + parse("3@640,329|消耗鑽石@600,400|" + base)
        card = StoreCard("常規實驗計劃", 20, 3, "token", 578, 331, tab=3)
        other = parse("1@640,329|" + base)
        other.append(OCRBox("裝備研發圖紙SSR型", normalize_text("裝備研發圖紙SSR型"), 0.95, 530, 112, 740, 132))
        for pages, expected, confirmed in (
            ([one, three, reward], 3, True), ([one, gem], 0, False), ([gem], 0, False),
            ([other], 0, False),  # 打開的是別的商品
            ([parse("紐約@159,289|常規實驗計劃@578,331")], 0, False),  # 視窗沒有打開
        ):
            task, taps, queue = OpsiShopTask.__new__(OpsiShopTask), [], list(pages)

            def look(q=queue):
                boxes = q.pop(0) if len(q) > 1 else q[0]
                return GRAY, boxes, classify_screen(boxes)

            task.nav = SimpleNamespace(look=look, cancel_dialog=lambda *_a: True, vision=ScreenVision.__new__(ScreenVision))
            task.device = SimpleNamespace(tap=lambda x, y, t=taps, **_k: t.append((x, y)), sleep=lambda _s: None)
            from unittest.mock import patch

            def danger(_img, boxes, _vision):
                return "鑽石" if any("鑽石" in b.text for b in boxes) else None

            task.vision = None
            with patch("al_bot.game.tasks.opsi_shop.detect_dialog_gem_danger", danger):
                self.assertEqual(task._buy_card(card, "regular_plan", DEFAULT_CONFIG["opsi_shop"])[1], expected)
            self.assertEqual((790, 637) in taps, confirmed)

    def test_opsi_missions_with_research_rewards_go_first(self) -> None:
        """情報清單要捲完再挑：先做給憑證＋研發物資的任務，並捲回看得到它的位置."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask, mission_key

        def page(*names):
            rows = [self._b("作戰情報", 200, 28)]
            for i, name in enumerate(names):
                rows += [self._b(name, 617, 209 + 100 * i), self._b("檢視", 1071, 232 + 100 * i)]
            return rows

        pages = [page("航道維護·Ⅱ", "物資打撈·Ⅰ"), page("艦隊演習·Ⅱ", "補給兌換·Ⅰ"), page("商船護衛·Ⅰ")]
        for tried, expected in ((set(), "艦隊演習·Ⅱ"), ({"艦隊演習·Ⅱ"}, "商船護衛·Ⅰ"),
                                ({"艦隊演習·Ⅱ", "商船護衛·Ⅰ"}, "物資打撈·Ⅰ")):
            at = [0]
            task = OperationSirenTask.__new__(OperationSirenTask)

            def swipe(_x1, y1, _x2, y2, pos=at, **_k):
                pos[0] = max(0, min(2, pos[0] + (1 if y1 > y2 else -1)))

            task.device = SimpleNamespace(swipe=swipe, sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                look=lambda pos=at: (None, pages[pos[0]], SimpleNamespace(screen=Screen.OPSI_INFO))
            )
            _, name, btn = task._pick_info_mission(pages[0], {mission_key(n) + "#0" for n in tried}, {})
            self.assertEqual(name, expected)
            self.assertIn(btn, pages[at[0]])
        # 同名的兩個等級：第一個試過（被鎖）之後要輪到第二個
        twins = page("遠洋物資打撈·", "遠洋物資打撈·ⅡI")
        pages[:] = [twins, twins, twins]
        self.assertIs(task._pick_info_mission(twins, {mission_key("遠洋物資打撈") + "#0"}, {})[2], twins[4])
        pages[:] = [page("航道維護·Ⅱ", "物資打撈·Ⅰ")] * 3
        everything = {"航道維護·Ⅱ", "物資打撈·Ⅰ", "艦隊演習·Ⅱ", "商船護衛·Ⅰ"}
        at[0] = 0
        self.assertIsNone(task._pick_info_mission(pages[0], {mission_key(n) + "#0" for n in everything}, {}))

    def test_mission_zone_moves_toward_radar_target_when_nothing_in_view(self) -> None:
        """任務海域「視野內無可自律事件」：往雷達目標移動後重試；雷達上沒目標就放棄."""
        from al_bot.game.tasks.opsi import OperationSirenTask

        for outcomes, movable, expected, starts in (
            ([False, True], True, True, 2), ([False], False, False, 1), ([False] * 9, True, False, 8),
        ):
            task, started, results = OperationSirenTask.__new__(OperationSirenTask), [], iter(outcomes)
            task._ap_exhausted, task._was_interrupted, task._interruptions = False, False, 0
            task._time_exceeded = lambda: False
            task._start_auto_search = lambda _label, s=started: s.append(1) or True
            task._wait_auto_search_complete = lambda r=results, **_k: next(r)
            task._move_toward_target = lambda m=movable: m
            self.assertIs(task._run_auto_search_until_clear(zone_label="x", cfg={}, stats={}), expected)
            self.assertEqual(len(started), starts)

    def test_daily_auto_battle_notice_is_acknowledged(self) -> None:
        import numpy as np

        from al_bot.game.navigator import GameNavigator
        from al_bot.vision.matcher import ScreenVision

        boxes = parse("訊息@390,183|今日不再提示@783,181|INFORMATION@498,190|注意，自律戰鬥時可能出現以下情況@651,237|知道了@635,520")
        device = _Device()
        device.sleep = lambda _s: None  # type: ignore[method-assign]
        nav = GameNavigator(device, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav.handle_common_popups(np.zeros((720, 1280, 3), dtype=np.uint8), boxes))
        self.assertEqual(device.taps, [(635, 520)])

    def test_meta_keeps_fighting_from_the_beacon_list(self) -> None:
        """打完會回到信標列表，要直接接著打；以前回聊天室重找，打 1 次就結束."""
        import numpy as np

        from al_bot.game.screen import ScreenState
        from al_bot.game.tasks import meta_assist as m

        page = (
            "信標列表@135,27|世界@288,28|好友@406,28|挑戰次數@919,35|{n}/3@1042,37|世界@250,97|好友@212,178|"
            "世界@181,259|世界@158,378|世界@134,458|世界@106,539|{lv}@149,598|强度@114,603|HP:@232,611|開始挑戰@1132,656"
        )
        real = parse(page.format(n=1, lv=15))
        self.assertIs(classify_screen(real).screen, Screen.META_LIST)
        self.assertEqual(m.read_list_level(real), 15)
        self.assertEqual([y for _x, y in m.list_rows(real)], [122, 203, 284, 403, 483, 564])
        self.assertIsNone(m.level_from_digits("70155"))
        self.assertEqual(m.level_from_digits("強度3"), 3)

        def run(levels, attempts, wins):
            """levels：列表由上到下的等級；wins：每次開打是否真的打成."""
            world = {"at": 0, "left": attempts, "screen": Screen.META_LIST, "chat": 0}
            fights: list[int] = []

            def look():
                boxes = parse(page.format(n=world["left"], lv=levels[world["at"]]))
                return np.zeros((720, 1280, 3), np.uint8), boxes, ScreenState(world["screen"])

            def tap(_x, y, **_kw):
                world["at"] = max(0, min(len(levels) - 1, world["at"] + (1 if y > 350 else -1)))

            nav = type("Nav", (), {
                "look": staticmethod(look), "return_to_main": staticmethod(lambda: True), "vision": None,
                "device": type("D", (), {"tap": staticmethod(tap), "sleep": staticmethod(lambda _s: None)}),
                "tap_and_expect": staticmethod(lambda *_a, **_k: ScreenState(Screen.META_LIST)),
            })()
            task = m.MetaAssistTask(nav, {"meta_assist": {}})

            def enter():
                world["chat"] += 1
                return True

            def fight(_boxes):
                fights.append(levels[world["at"]])
                ok = wins.pop(0)
                world["left"] -= ok
                return ok

            task._enter_meta_chat_or_list = enter
            task._wait_and_pick_highest_meta = lambda **_k: m.MetaCandidate(levels[0], f"目標{world['chat']}", 900, 600)
            task._fight_selected_meta = fight
            res = task.run()
            return fights, world["chat"], res.details

        # 同一隻還在：連打三次，只進過一次聊天室
        self.assertEqual(run([15, 15], 3, [True] * 3), ([15, 15, 15], 1, {"cleared": 3, "remain": 0}))
        # 等級都不高：打完重看列表，選最高的那隻
        fights, chats, _ = run([3, 5, 9, 4, 2], 2, [True, True])
        self.assertEqual((fights, chats), ([3, 9], 1))
        # 打不進去（被別人打掉了）：換下一隻，不重打同一隻
        self.assertEqual(run([15, 15], 1, [False, True])[0:2], ([15, 15], 1))

    def test_meta_data_prompt_is_declined_and_search_restarts(self) -> None:
        """「座標數據已滿，是否立即解析」要按取消；自律被打斷後直接重新啟動，不算完成."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        prompt = parse(
            "訊息@382,215|INFORMATION@487,224|當前已經收集到指定數據量的座標數據，是否立即對其@640,340|"
            "進行解析？@420,375|取消@481,507|確定@790,507"
        )
        task, taps = OperationSirenTask.__new__(OperationSirenTask), []
        task._was_interrupted, task._interruptions = False, 0
        nav = GameNavigator.__new__(GameNavigator)
        nav.device = SimpleNamespace(tap=lambda x, y, **_k: taps.append((x, y)), sleep=lambda _s: None)
        task.nav = SimpleNamespace(
            handle_common_popups=lambda *_a: False, cancel_dialog=nav.cancel_dialog,
        )
        task.vision = SimpleNamespace(ocr=SimpleNamespace(find_first=lambda *_a, **_k: None))
        self.assertTrue(task._handle_opsi_popups(GRAY, prompt, {}, {}))
        self.assertEqual(taps, [(481, 507)])
        task._ensure_opsi_hud = lambda: True
        self.assertTrue(task._take_interruption())
        self.assertFalse(task._take_interruption())

    VOUCHER_SHOP = (
        "特别兌換@196,28|EXCHANGE@280,34|{0}@1226,139|本次活動兌換剩餘時間：8天@507,150|戰役訊息記錄..@374,313|5000@408,344|"
        "可兌换次數@346,378|1/1@428,379|檔案座標記錄..@943,314|800@982,344|可兌换次数@915,379|{1}@995,380|"
        "檔案座標記錄..@1132,314|800@1171,343|可兌換次数@1104,378|1/1@1185,379|物資@1091,521|250@1172,551|可兌換次數 10/10@1131,586"
    )

    def test_archive_logger_is_bought_once_and_only_when_allowed(self) -> None:
        """有未完成的檔案任務、券不夠、開錯商品、看不懂時都不買；成功以兌換券真的少 800 為準."""
        from types import SimpleNamespace
        from unittest import mock

        from al_bot.game.tasks import opsi_shop

        shop = self.VOUCHER_SHOP.format("2689", "1/1")
        ongoing = shop + "|已有正在進行中的檔案任務，無法繼續購買。@631,322"
        window = "兌换@385,197|EXCHANGE@471,212|檔案座標記錄儀2@616,276|取消@493,509|兌換@785,509"  # 實機版面
        oil = "兌换@385,197|EXCHANGE@471,212|戰役訊息記錄儀@616,276|取消@493,509|兌換@785,509"
        paid, unpaid = self.VOUCHER_SHOP.format("1889", "0/1"), shop
        for frames, expected, confirmed in (
            ([shop, ongoing], False, 0), ([shop, shop], False, 0), ([shop, oil], False, 0),
            ([self.VOUCHER_SHOP.format("700", "1/1")], False, 0), (["作戰總覽@197,28"], False, 0),
            ([shop, window, paid], True, 1), ([shop, window, unpaid], False, 1),
        ):
            with self.subTest(frames=[f[-24:] for f in frames]):
                task = opsi_shop.OpsiShopTask.__new__(opsi_shop.OpsiShopTask)
                queue, taps, buys = [parse(f) for f in frames], [], []
                task._opsi = SimpleNamespace(_open_from_hud=lambda *_a: True)
                task.device = SimpleNamespace(tap=lambda x, y, g=taps, **_k: g.append((x, y)), sleep=lambda _s: None)
                task.vision, task.purchases = SimpleNamespace(ocr=SimpleNamespace(scan=lambda *_a, **_k: [])), {}

                def look(q=queue):
                    boxes = q.pop(0)
                    return GRAY, boxes, classify_screen(boxes)

                task.nav = SimpleNamespace(look=look, cancel_dialog=lambda *_a: True)
                task._confirm_purchase = lambda _b, _n, g=buys: g.append(1) or True
                with mock.patch.object(opsi_shop, "detect_dialog_gem_danger", return_value=None):
                    self.assertIs(task._buy_archive_logger(), expected)
                self.assertEqual(len(buys), confirmed)
                if len(frames) > 1:
                    self.assertEqual(taps[1], (943, 240))
                self.assertEqual(bool(task.purchases), expected)
        self.assertEqual(len(opsi_shop.find_archive_loggers(parse(self.VOUCHER_SHOP.format("1889", "0/1")))), 1)

    def test_mission_order_and_disabled_kinds_follow_player_settings(self) -> None:
        from al_bot.config import DEFAULT_CONFIG, DEFAULT_OPSI_MISSION_ORDER
        from al_bot.game.tasks.opsi import is_mission_wanted, mission_rank

        names = ["遠洋物資回收·Ⅱ", "沒看過的任務", "艦隊演習·Ⅰ", "塞壬研究·Ⅱ", "商船護衛·I"]
        default = DEFAULT_CONFIG["opsi"]
        self.assertEqual(default["mission_priority"], DEFAULT_OPSI_MISSION_ORDER)
        ranked = sorted(names, key=lambda n: mission_rank(n, default))
        self.assertEqual(ranked[:2] + ranked[-1:], ["艦隊演習·Ⅰ", "商船護衛·I", "遠洋物資回收·Ⅱ"])
        # 玩家把物資回收拉到最前面；沒列到的種類照預設接在後面，亂填的名稱忽略
        mine = {"mission_priority": ["recovery", "不存在"], "mission_disabled": ["fleet_drill"]}
        self.assertEqual(min(names, key=lambda n: mission_rank(n, mine)), "遠洋物資回收·Ⅱ")
        self.assertFalse(is_mission_wanted("艦隊演習·Ⅰ", mine))
        self.assertTrue(is_mission_wanted("商船護衛·I", mine))
        # 要交黃幣的預設不做；交物資和魔王任務怎麼設都不自動做
        self.assertFalse(is_mission_wanted("塞壬研究·Ⅱ", default))
        self.assertTrue(is_mission_wanted("塞壬研究·Ⅱ", {"submit_coin_missions": True}))
        self.assertFalse(is_mission_wanted("物資交付·Ⅰ", {"submit_coin_missions": True}))
        self.assertFalse(is_mission_wanted("普通作戰：仲裁機關", {"submit_coin_missions": True}))

    def test_player_coin_floor_applies_to_every_purchase(self) -> None:
        from al_bot.game.tasks.opsi_shop import StoreCard, coin_keep, spendable

        card = StoreCard(name="能源補給箱", price=1000, left=4, currency="coin", cx=418, cy=265)
        self.assertEqual(spendable(card, "ap_box", {"coin": 12000}, 9000), 12000)
        self.assertEqual(spendable(card, "ap_box", {"coin": 12000}, 9000, 10000), 2000)
        self.assertEqual(spendable(card, "obscure_logger", {"coin": 12000}, 9000, 5000), 3000)
        self.assertEqual(spendable(card, "special_token", {"coin": 8000}, 0, 10000), 0)
        self.assertEqual((coin_keep({}), coin_keep({"coin_min_reserve": "5000"}), coin_keep({"coin_min_reserve": None})), (0, 5000, 0))

    def test_coin_missions_are_submitted_only_when_allowed(self) -> None:
        """實機：領獎要先交 1000 黃幣，取消後整份任務清單都被放棄."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        info = "作戰情報。@175,135|補給兌換·1@616,196|领取@1070,219|塞壬研究·@616,310|領取@1071,333|商船護衛·1@617,536|檢視@1071,559"
        ask = "訊息@388,196|INFORMATION@497,205|是否提交以下物品？@639,236|作戰補給憑證@421,361|取消@489,506|確定@790,507"
        token = ask.replace("作戰補給憑證", "特別兌換憑證")
        cases = (
            (True, ask, "1000", 2, 0),
            (False, ask, "1000", 0, 2),
            (True, ask, "9000", 0, 2),
            (True, ask, "看不清", 0, 2),
            (False, token, "20", 2, 0),  # 紫幣看自己的上限，和黃幣開關無關
            (True, token, "50", 0, 2),
            (True, ask.replace("作戰補給憑證@421,361", "作戰補給憑證@421,361|能源補給箱@560,361"), "1000", 0, 2),
        )
        for allowed, dialog, amount, submitted, cancelled in cases:
            task = OperationSirenTask.__new__(OperationSirenTask)
            st = {"claims": 2, "dialog": False, "ok": 0, "no": 0}
            picked: list[int] = []

            def look(s=st, d=dialog):
                rows = info if s["claims"] == 2 else info.split("|", 3)[0] + "|" + info.split("|", 3)[3]
                if s["claims"] == 0:
                    rows = "作戰情報。@175,135|商船護衛·1@617,536|檢視@1071,559"
                screen = Screen.DIALOG if s["dialog"] else Screen.OPSI_INFO
                return GRAY, parse(d if s["dialog"] else rows), SimpleNamespace(screen=screen, is_dialog=s["dialog"])

            def confirm(_w, s=st):
                s.update(dialog=False, ok=s["ok"] + 1, claims=s["claims"] - 1)
                return "confirmed"

            task._ap_exhausted = False
            task._missions_out_of_time = lambda: False
            task._open_from_hud = lambda *_a: True
            task._ensure_opsi_hud = lambda: True
            task._pick_info_mission = lambda boxes, *_a, p=picked: p.append(len(boxes)) or None
            task.nav = SimpleNamespace(
                look=look, confirm_dialogs=confirm, cancel_dialog=lambda *_a, s=st: s.update(dialog=False, no=s["no"] + 1)
            )
            task.device = SimpleNamespace(tap=lambda *_a, s=st, **_k: s.update(dialog=True), sleep=lambda _s: None)
            task.vision = SimpleNamespace(ocr=SimpleNamespace(scan=lambda *_a, a=amount, **_k: parse(f"{a}@50,50")))
            claimed, _ = task._run_info_missions({"submit_coin_missions": allowed, "max_token_submission": 20}, {})
            self.assertEqual((st["ok"], st["no"], claimed), (submitted, cancelled, submitted))
            self.assertEqual(len(picked), 1)  # 不管交不交，都要繼續挑後面的任務

    def test_bought_quantity_follows_balance_difference(self) -> None:
        from al_bot.game.tasks.opsi_shop import bought_quantity

        self.assertEqual(bought_quantity(1, 41, 6, 5), 7)  # 實機：花 35 憑證買 7 個，視窗數量沒讀到
        for before, after, price in ((None, 6, 5), (41, None, 5), (41, 6, None), (41, 41, 5), (41, 7, 5)):
            self.assertEqual(bought_quantity(2, before, after, price), 2)

    def test_ap_box_count_prefers_full_page_reading(self) -> None:
        """實機：整頁讀到「49」，放大的小圖卻沒讀到，被當成沒有箱子."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        task = OperationSirenTask.__new__(OperationSirenTask)
        scans: list[int] = []
        task.vision = SimpleNamespace(ocr=SimpleNamespace(scan=lambda *_a, **_k: scans.append(1) or []))
        page = parse("14689@403,375|49@594,375|能源補給箱..@553,416|能源補給箱..@725,416")
        self.assertEqual(task._read_ap_box_count(GRAY, 553, page), 49)
        self.assertEqual(scans, [])
        self.assertIsNone(task._read_ap_box_count(GRAY, 726, page))  # 讀不到就是讀不到，不能拿別格的數字
        self.assertEqual(len(scans), 5)

    def test_zone_is_entered_after_several_ap_refills(self) -> None:
        """實機：需要 40、只有 18，補兩箱後仍要再按一次進入；沒補到卻一直進不去才放棄."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        for refill_works in (True, False):
            task, state = OperationSirenTask.__new__(OperationSirenTask), {"ap": 18, "at": "card", "taps": 0}
            task._ap_exhausted, task._locked_zones = False, 0

            def look(s=state):
                screen = {"card": Screen.OPSI_OVERVIEW, "popup": Screen.DIALOG, "map": Screen.OPSI_MAP}[s["at"]]
                return None, [], SimpleNamespace(screen=screen, is_dialog=screen is Screen.DIALOG)

            def popups(_i, _b, _c, stats, s=state, ok=refill_works):
                if s["at"] != "popup":
                    return False
                s["at"] = "card"
                if ok:
                    s["ap"] += 20
                    stats["ap_boxes_used"] += 1
                return True

            def tap(*_a, s=state, **_k):
                s["taps"] += 1
                s["at"] = "map" if s["ap"] >= 40 else "popup"

            task._handle_opsi_popups = popups
            task.nav = SimpleNamespace(look=look)
            task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
            task.vision = SimpleNamespace(ocr=SimpleNamespace(find_first=lambda *_a, **_k: SimpleNamespace(cx=454, cy=303)))
            self.assertIs(task._enter_zone_on_overview("商船護衛", {}, {"ap_boxes_used": 0}), refill_works)
            self.assertEqual(state["taps"], 3 if refill_works else 2)

    def test_confirming_an_abyssal_zone_leaves_the_ap_dialog_open(self) -> None:
        """實機：確認進入深淵後接著跳行動力補充，被當成看不懂的彈窗取消，永遠進不去."""
        from al_bot.game.tasks.opsi import is_ap_refill_dialog

        ask = "訊息@388,196|INFORMATION@496,204|深淵海域作戰難度較高且不可重複進入，@631,326|取消@490,506|確定@790,507"
        refill = "資訊@320,149|INFORMATION@426,157|行動力小於200時，每10分鐘恢復1點行動力@476,229|石油@380,416|能源補給箱..@553,416|能源補給箱..@725,416|使用能源補給箱（小）後恢復行動力20點@640,468|取消@456,557|使用@823,558"
        for stop, expected in ((is_ap_refill_dialog, "confirmed"), (None, "blocked")):
            taps: list[tuple[int, int]] = []

            class _Dev:
                def sleep(self, _s):
                    pass

                def tap(self, x, y, t=taps, **_k):
                    t.append((x, y))

                def screenshot(self):
                    return GRAY

            nav = GameNavigator(_Dev(), ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
            nav.vision.ocr.scan = lambda *_a, t=taps, **_k: parse(refill if t else ask)  # type: ignore[method-assign]
            self.assertEqual(nav.confirm_dialogs("進入深淵", stop_when=stop), expected)
            self.assertEqual(taps[0], (790, 507))
            self.assertEqual(len(taps), 1 if stop else 2)

    def test_special_zone_is_left_only_after_it_is_cleared(self) -> None:
        """離開後不能再返回：目標完成才按「退出」並確認；沒打完就留著；一般海域不做任何事."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        hud = "NA海域東北C-隱秘海域@250,26|儲物艙@679,659|情報@813,659|作戰總覽@1038,659|退出@1220,669"
        done = parse(hud + "|從塞壬特殊通行裝置離開隱秘海域@1200,425")
        busy = parse(hud + "|破壞塞壬的塞壬增援點@1200,425")
        dialog = parse("訊息@388,196|是否確定從該處隱秘海域離開？@634,326|(離開後將無法再次返回)@640,363|取消@490,506|確定@790,507")
        normal = parse("地中海B@165,26|儲物艙@822,659|情報@956,659|作戰總覽@1182,659")
        for frames, expected, wanted in (
            ([done, dialog, normal], True, ["退出特殊海域", "confirm"]), ([busy], False, []), ([normal], True, []),
            ([done, normal], False, ["退出特殊海域"]),
        ):
            task, log, queue = OperationSirenTask.__new__(OperationSirenTask), [], list(frames)
            task._ensure_opsi_hud = lambda: True
            task.device = SimpleNamespace(
                tap=lambda *_a, label="", g=log, **_k: g.append(label), sleep=lambda _s: None
            )

            def look(q=queue):
                boxes = q.pop(0)
                return None, boxes, classify_screen(boxes)

            task.nav = SimpleNamespace(
                look=look, confirm_dialogs=lambda _w, g=log: g.append("confirm") or "confirmed"
            )
            self.assertIs(task._leave_special_zone_if_needed(), expected)
            self.assertEqual(log, wanted)

    def test_fleet_keeps_walking_while_mission_target_is_on_radar_edge(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from al_bot.game.tasks import opsi

        far, near = [("任務目標", 5, -4)], [("任務目標", 2, -2)]
        for seen, expected in (([far, far, near], 3), ([[("敵艦", 5, 4)]], 1), ([far] * 9, 5)):
            task, steps = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), []
            task._time_exceeded = lambda: False
            task._step_toward_target = lambda s=steps: s.append(1) or True
            task.nav = SimpleNamespace(capture=lambda: None)
            with mock.patch.object(opsi, "read_radar_targets", side_effect=seen):
                self.assertTrue(task._move_toward_target())
            self.assertEqual(len(steps), expected)

    def test_no_event_toast_is_seen_right_after_starting(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        for text, expected in (
            ("當前所選艦隊開始自律尋敵@640,265|當前所選艦隊視野內無可自律事件，無法繼續自律尋敵@640,322", False),
            ("當前所選艦隊開始自律尋敵@640,265", True),
        ):
            task = OperationSirenTask.__new__(OperationSirenTask)
            task.device = SimpleNamespace(sleep=lambda _s: None)
            task.nav = SimpleNamespace(
                find_and_tap=lambda **_k: object(), look=lambda t=text: (None, parse(t), None),
                confirm_dialogs=lambda _w: "none",
            )
            self.assertIs(task._start_auto_search("x"), expected)

    def test_strategic_search_suppresses_new_zones_before_farming(self) -> None:
        """先壓制普通海域；沒有目標了才改刷安全海域，停用刷圖時就結束."""
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        for farm, expected in ((True, ["普通海域", "普通海域", "安全海域", "安全海域"]), (False, ["普通海域", "普通海域"])):
            task, started = OperationSirenTask.__new__(OperationSirenTask), []
            task._ap_exhausted, task._was_interrupted, task._interruptions = False, False, 0
            task._until_ap_empty = task._pace = task._boxes_empty = False
            task.nav = SimpleNamespace(capture=lambda: None)
            task._ensure_opsi_hud = lambda: True
            task._leave_special_zone_if_needed = lambda: True
            task._read_ap = lambda _img: 100
            task._ensure_ap = lambda *_a: True
            task._move_toward_target = lambda: False
            task._start_strategic_search = lambda mode, s=started: s.append(mode) or True
            task._time_exceeded = lambda: False
            results = iter([True, False, True, False])
            task._wait_auto_search_complete = lambda r=results, **_k: next(r)
            task._deadline = 10**12
            rounds = task._run_strategic_rounds({"farm_safe_zone": farm, "safe_zone_max_loops": 10}, {})
            self.assertEqual(started, expected)
            self.assertEqual(rounds, 2 if farm else 1)

    def test_run_until_action_power_is_gone_ignores_round_limit(self) -> None:
        """最長時間設 0：不受輪數限制，打到行動力用完；但一直空轉時要停."""
        from al_bot.game.tasks import opsi

        for seconds, ap_rounds, expected in ((200, 25, 25), (5, 999, 5)):
            task, clock = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), [1000.0]
            task._ap_exhausted, task._was_interrupted, task._until_ap_empty, task._pace = False, False, True, False
            task._deadline, task._boxes_empty, done = 10**12, False, []
            task.nav = SimpleNamespace(capture=lambda: None)
            task._ensure_opsi_hud = task._leave_special_zone_if_needed = lambda: True
            task._read_ap = lambda _img: 100
            task._start_strategic_search = lambda _mode: True
            task._time_exceeded = lambda: False

            def ensure(*_a, t=task, d=done, limit=ap_rounds):
                t._ap_exhausted = len(d) >= limit
                return not t._ap_exhausted

            def wait(d=done, c=clock, s=seconds, **_k):
                d.append(1)
                c[0] += s
                return True

            task._ensure_ap, task._wait_auto_search_complete = ensure, wait
            with mock.patch.object(opsi.time, "time", lambda c=clock: c[0]):
                self.assertEqual(task._run_strategic_rounds({"safe_zone_max_loops": 10}, {}), expected)

    def test_button_names_are_not_matched_inside_sentences(self) -> None:
        from al_bot.game.tasks.opsi import find_exact_button

        empty = self._b("指揮官，當前沒有任務可以接取", 455, 361)
        self.assertIsNone(find_exact_button([empty], ("接取", "領取")))
        self.assertEqual(find_exact_button([empty, self._b("接取", 1000, 400)], ("接取", "領取")).cx, 1000)
        self.assertEqual(find_exact_button([self._b("使用1個", 640, 508)], ("使用", "使用1個"), min_y=440).cy, 508)

    def test_misread_ap_does_not_waste_a_box(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask

        def dialog(ap: str) -> list[OCRBox]:
            return [
                self._b("行動力小於200時，每10分鐘恢復1點行動力", 476, 229), self._b("行动力", 803, 229), self._b(ap, 937, 230),
                self._b("石油", 380, 416), self._b("能源補給箱..", 553, 416), self._b("能源補給箱..", 725, 416), self._b("取消", 456, 557), self._b("使用", 823, 558),
            ]

        # (地圖讀到, 視窗讀到) → (可以行動, 用掉的箱數)；「19K」是實機把 191 讀錯的結果
        for hud, shown, ok, used in (
            ("191", "191", True, 0), ("19K", "191", True, 0), ("19", "191", True, 0), ("19K", "?", False, 0),
        ):
            with self.subTest(hud=hud, shown=shown):
                task = OperationSirenTask.__new__(OperationSirenTask)
                boxes, spent = dialog(shown), []
                task.nav = SimpleNamespace(
                    look=lambda b=boxes: (None, b, None), capture=lambda: np.zeros((720, 1280, 3), np.uint8), cancel_dialog=lambda *_a: True
                )
                task.device = SimpleNamespace(tap=lambda *_a, **_k: None, sleep=lambda _s: None)
                task.vision = SimpleNamespace(ocr=SimpleNamespace(scan=lambda *_a, h=hud, **_k: [self._b(h, 916, 36)]))
                task._ensure_opsi_hud = lambda: True
                task._ap_exhausted = False
                task._use_ap_box_in_dialog = lambda _c, u=spent: u.append(1) or True
                self.assertIs(task._ensure_ap(40, {"auto_use_ap_box": True}, {"ap_boxes_used": 0}), ok)
                self.assertEqual(len(spent), used)
        # 53 點不夠打要塞（200），但還能壓制海域（40），不能當成行動力用完；30 點才是真的用完
        for shown, exhausted in (("53", False), ("30", True)):
            task._ap_exhausted, boxes[:] = False, dialog(shown)
            self.assertFalse(task._ensure_ap(200, {"auto_use_ap_box": False}, {"ap_boxes_used": 0}))
            self.assertIs(task._ap_exhausted, exhausted)

    def test_zones_are_spread_over_the_month(self) -> None:
        """每天約 2 個海域，重置前 5 天滿 50；進度夠了就留著補給箱，落後才用，追上後停用."""
        from al_bot.game.tasks import opsi

        due = [opsi.zones_due(d, 31 - d + 1) for d in range(1, 32)]
        self.assertEqual((due[0], due[12], due[25], due[30]), (2, 25, 50, 50))
        self.assertEqual(due, sorted(due))
        self.assertEqual(opsi.zones_due(23, 6), 50)  # 28 天的二月
        for count, day, left, allowed in (
            (29, 24, 8, True), (47, 24, 8, False), (50, 24, 8, False), (50, 27, 5, True), (None, 10, 22, True), (2, 1, 31, False),
        ):
            self.assertIs(opsi.boxes_allowed_today(count, day, left), allowed, (count, day, left))

        task, seen, counts = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), [], [1, 2, 3]
        task._ap_exhausted, task._was_interrupted, task._until_ap_empty, task._pace = False, False, True, True
        task._deadline, task._boxes_empty, task.nav = 10**12, False, SimpleNamespace(capture=lambda: None)
        task._ensure_opsi_hud = task._leave_special_zone_if_needed = lambda: True
        task._read_ap, task._start_strategic_search = (lambda _i: 100), (lambda _m: True)
        task._time_exceeded, task._wait_auto_search_complete = (lambda: False), (lambda **_k: True)
        task._read_suppressed = lambda: counts.pop(0)

        def ensure(_min, cfg, _stats, _top=0):
            seen.append(cfg["auto_use_ap_box"])
            return cfg["auto_use_ap_box"]

        task._ensure_ap = ensure
        with mock.patch.object(opsi, "date", SimpleNamespace(today=lambda: SimpleNamespace(day=1))), mock.patch.object(
            opsi, "days_to_reset", lambda: 31
        ):
            self.assertEqual(task._run_strategic_rounds({"auto_use_ap_box": True}, {}), 2)
        self.assertEqual(seen, [True, True, False])
        self.assertTrue(task._saving_boxes)

    def test_each_opsi_run_leaves_one_history_row(self) -> None:
        import tempfile

        from al_bot.game.tasks import opsi

        self.assertEqual(opsi.read_map_coins(parse("200/200@684,36|41@920,36|63742@1104,37")), 63742)
        self.assertEqual(opsi.read_map_coins(parse("67206十@1106,37")), 67206)
        self.assertIsNone(opsi.read_map_coins(parse("41@920,36|6s742@1104,37")))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logs" / "h.csv"
            for n in (27, None):
                opsi.append_history({"開始時間": "2026-12-24 18:37", "壓制前": n, "壓制後": 30}, path)
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            self.assertEqual(len(lines), 3)  # 標題只有一列
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))  # Excel 直接開不會亂碼
            opsi.append_history({}, Path(folder))  # 路徑不能寫也不會中斷執行

    def test_sweep_tops_up_early_and_still_uses_the_last_points(self) -> None:
        from al_bot.game.tasks import opsi

        for ap, box, ok, calls in ((53, True, True, 1), (53, False, True, 2), (30, False, False, 1)):
            task, log = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), []
            task._boxes_empty = task._ap_exhausted = False

            def ensure(need, _c, _s, top=0, t=task, a=ap, b=box, g=log):
                g.append((need, top))
                t._ap_exhausted = not b and a < need and a < 40
                return b or a >= need

            task._ensure_ap = ensure
            self.assertIs(task._ap_for_sweep({}, {}), ok)
            self.assertEqual(len(log), calls)
            if ok and not box:  # 箱子用完後，下一輪不再打開視窗找箱子
                log.clear()
                self.assertTrue(task._ap_for_sweep({}, {}))
                self.assertEqual(log, [(40, 0)])

    def test_boxes_are_topped_up_in_one_dialog(self) -> None:
        """一次補夠好幾個海域，不要每打一個就重開視窗；保留箱數與用完都要停."""
        from al_bot.game.tasks import opsi

        for stock, reserve, target, used, left_ap in (
            ({553: 20, 726: 5}, 0, 160, 7, 162), ({553: 3, 726: 5}, 0, 160, 5, 182), ({553: 6}, 3, 160, 3, 82), ({553: 9}, 0, 0, 1, 42),
        ):
            with self.subTest(stock=stock, reserve=reserve):
                task, ap, sel = opsi.OperationSirenTask.__new__(opsi.OperationSirenTask), [22], [553]
                box = {553: 20, 726: 50}
                left = dict(stock)

                def tap(x, _y, label="", a=ap, s=sel, n=left, b=box, **_k):
                    if label == "選擇能源補給箱":
                        s[0] = x
                    elif label == "使用能源補給箱":
                        n[s[0]] -= 1
                        a[0] += b[s[0]]

                task.device = SimpleNamespace(tap=tap, sleep=lambda _s: None)
                task.nav = SimpleNamespace(
                    look=lambda a=ap: (GRAY, [self._b("使用", 823, 558), self._b(str(a[0]), 937, 230)], ScreenState(Screen.DIALOG, ())),
                    cancel_dialog=lambda *_a: True,
                )
                task.vision, task._ap_refill_error = None, False
                task._read_ap_box_count = lambda _i, x, _b, n=left: n.get(x)
                with mock.patch.multiple(
                    opsi, is_ap_refill_dialog=lambda _b: True, ap_dialog_selected_box=lambda _b: True,
                    detect_dialog_gem_danger=lambda *_a: None, read_ap_in_dialog=lambda _b, a=ap: a[0],
                ):
                    self.assertEqual(task._use_ap_box_in_dialog({"ap_box_min_reserve": reserve}, target), used)
                self.assertEqual(ap[0], left_ap)
                self.assertFalse(task._ap_refill_error)

    def test_port_travel_requires_matching_zone_card(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.tasks.opsi import OperationSirenTask, find_port_icon

        view = np.zeros((720, 1280, 3), np.uint8)
        self.assertIsNone(find_port_icon(view))
        view[365:445, 650:720] = (240, 190, 130)  # 藍白色港口圖示
        x, y = find_port_icon(view)
        self.assertTrue(abs(x - 685) <= 3 and abs(y - 405) <= 3)

        region = self._b("區域總覽", 639, 662)
        for card, expected in (("紐約港", True), ("西大陸棚D", False)):
            task = OperationSirenTask.__new__(OperationSirenTask)
            boxes = [region, self._b(card, 247, 179)]
            entered: list[str] = []
            task.nav = SimpleNamespace(
                look=lambda b=boxes: (None, b, None), capture=lambda: view, save_debug_screenshot=lambda _n: None
            )
            task.device = SimpleNamespace(tap=lambda *_a, **_k: None, sleep=lambda _s: None)
            task.vision = SimpleNamespace(ocr=SimpleNamespace(find_first=lambda *_a, **_k: region))
            task._open_from_hud = lambda *_a: True
            task._ensure_opsi_hud = lambda: True
            task._enter_zone_on_overview = lambda name, *_a, e=entered: e.append(name) or True
            self.assertIs(task._travel_to_port("紐約港", {}, {}), expected)
            self.assertEqual(entered, ["紐約港"] if expected else [])

    def test_opsi_overview_is_not_the_opsi_map(self) -> None:
        overview = [self._b("作戰總覽", 197, 28), self._b("作戰情報", 1198, 129), self._b("區域總覽", 643, 664)]
        self.assertIsNot(classify_screen(overview).screen, Screen.OPSI_MAP)


class SupplyShopTests(unittest.TestCase):
    """2026-12-24 改版後的補給商店（實機文字）."""

    CARDS = (
        "軍火@281,111|軍需@466,111|艦隊@650,111|*活動期間(26.12.24- 27.01.13)每次更新必定出現外觀裝備箱@458,173|26513@1026,175|"
        "{name}@297,324|7000@307,373|威斯克科技箱T2@468,324|2000@474,373|快速完成工具@804,324|20@818,373"
    )
    DIALOG = "訊息@388,196|INFORMATION@497,204|{name}@649,267|查看詳情@439,413|取消@489,506|兌換@790,507"

    def _run(self, names: list[str], full_name: str):
        from types import SimpleNamespace

        from al_bot.game.tasks.event_shop import EventShopTask

        taps: list[str] = []
        page = {"now": "shop"}
        left = list(names)

        class Device:
            def tap(self, x, y, label="", **_kw):
                taps.append(f"{label}@{int(x)},{int(y)}")
                page["now"] = "dialog" if label.startswith("選購") else "shop"

            def sleep(self, _s):
                pass

            def swipe(self, *_a, **_kw):
                page["now"] = "end"

        def scan(_img=None, roi=None):
            if page["now"] == "dialog":
                return parse(self.DIALOG.format(name=full_name))
            if page["now"] == "end":
                return []
            return parse(self.CARDS.format(name=left.pop(0) if len(left) > 1 else left[0]))

        def buy(**_kw):
            taps.append("buy")
            page["now"] = "reward"
            return True

        def cancel(*_a):
            taps.append("cancel")
            page["now"] = "shop"
            return True

        vision = ScreenVision()
        vision.ocr.scan = scan  # type: ignore[method-assign]
        nav = SimpleNamespace(
            device=Device(), vision=vision, capture=lambda: GRAY, handle_common_popups=lambda *_a: False,
            look=lambda: (GRAY, [], ScreenState(Screen.REWARD)), find_and_tap=buy, cancel_dialog=cancel,
            return_to_main=lambda: None,
        )
        task = EventShopTask(nav, {"event_shop": {"buy_appearance_box": True, "buy_keywords": []}})  # type: ignore[arg-type]
        task._enter_supply_shop = lambda: True  # type: ignore[method-assign]
        return task.run(), taps

    def test_box_is_bought_even_when_its_scrolling_name_is_cut(self) -> None:
        result, taps = self._run(["備箱(浪漫心意)", "裝備箱(浪漫心意", "已售罄"], "外觀裝備箱(浪漫心意)")
        self.assertEqual(result.actions, 1)
        self.assertEqual(taps[:2], ["選購軍火商品-裝備箱(浪漫心意@297,299", "buy"])  # 不點頁首公告

    def test_nothing_is_tapped_when_there_are_not_enough_coins(self) -> None:
        from unittest import mock

        for coins, bought in ((100, 0), (90000, 1)):
            with mock.patch("al_bot.game.tasks.event_shop.read_shop_coins", return_value=coins):
                result, taps = self._run(["裝備箱(浪漫心意", "裝備箱(浪漫心意", "已售罄"], "外觀裝備箱(浪漫心意)")
            self.assertEqual((result.actions, "buy" in taps, "物資不夠" in result.summary), (bought, bool(bought), not bought))

    def test_other_boxes_are_cancelled_after_reading_the_full_name(self) -> None:
        result, taps = self._run(["裝備箱(某某", "裝備箱(某某", "已售罄"], "普通裝備箱(某某)")
        self.assertEqual(result.actions, 0)
        self.assertNotIn("buy", taps)
        self.assertIn("cancel", taps)


class CrashRecoveryTests(unittest.TestCase):
    """閃退後重新開啟，並從同一個任務接著做."""

    def _run(self, crashes: list[Exception], limit: int, *, ready_error: Exception | None = None):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from al_bot.config import ConfigManager
        from al_bot.engine import runner as engine
        from al_bot.game.tasks.base import TaskResult

        log: list[str] = []

        class Task:
            display_name = "測試任務"

            def __init__(self, _nav, _cfg):
                pass

            def run(self):
                log.append("run")
                if crashes:
                    raise crashes.pop(0)
                return TaskResult("測試任務", True, "完成")

        class Nav:
            def __init__(self, device, **_kw):
                self.device = device

            def ensure_game_ready(self, **_kw):
                log.append("ready")
                if ready_error is not None and log.count("ready") > 1:
                    raise ready_error

        ld = mock.Mock()
        ld.ensure_running.side_effect = lambda *_a, **_k: log.append("emulator")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(engine, "GameNavigator", Nav), \
                mock.patch.object(engine, "InstanceLock", mock.Mock()), \
                mock.patch.object(engine, "set_keep_awake", lambda on: log.append(f"awake {on}")), \
                mock.patch.dict(engine.TASK_REGISTRY, {"opsi": Task}):
            mgr = ConfigManager(Path(tmp) / "config.yaml")
            mgr.update({"emulator": {"max_crash_restarts": limit}, "daily_routine": {"missions": False}})
            bot = engine.BotRunner(mgr)
            bot._build_ldplayer = lambda: ld
            bot._build_device = lambda _ld: mock.Mock()
            bot._get_vision = lambda: None
            results = bot._run_worker(["opsi"], "測試")
        self.assertEqual((log.pop(0), log.pop()), ("awake True", "awake False"))
        return log, results, bot

    def test_same_task_continues_after_emulator_or_game_crash(self) -> None:
        from al_bot.device.adb import DeviceLostError
        from al_bot.game.navigator import GameCrashedError

        log, results, bot = self._run([DeviceLostError("模擬器已關閉或斷線"), GameCrashedError("遊戲閃退了")], 3)
        self.assertEqual(log, ["emulator", "ready", "run"] * 3)
        self.assertEqual([(r.success, r.summary) for r in results], [(True, "完成")])
        self.assertEqual(bot.last_error, "")

    def test_full_dock_is_cleaned_and_a_cleanup_error_does_not_end_the_run(self) -> None:
        """實機：整理船塢時又丟出「船塢已滿」，整批中斷，後面的任務都沒跑."""
        from unittest import mock

        from al_bot.engine import runner as engine
        from al_bot.game.navigator import DockFullError, GameCrashedError
        from al_bot.game.tasks.base import TaskResult

        for outcome, runs, ok in (
            (TaskResult("整理船塢", True, "強化 2 艘", actions=2), 2, [True, True]),
            (DockFullError("船塢已滿"), 1, [False, False]),
            (GameCrashedError("遊戲閃退了"), 2, [True]),
        ):
            with mock.patch.object(engine, "DockCleanupTask", mock.Mock()) as cleanup:
                cleanup.display_name = "整理船塢"
                cleanup.return_value.run.side_effect = [outcome]
                log, results, bot = self._run([DockFullError("船塢已滿")], 3)
            self.assertEqual((log.count("run"), [r.success for r in results], bot.state), (runs, ok, "idle"))

    def test_full_dock_dialog_is_closed_with_the_red_x(self) -> None:
        import numpy as np

        from al_bot.game.navigator import DockFullError, GameNavigator
        from al_bot.vision.matcher import ScreenVision

        boxes = parse("訊息@390,196|INFORMATION@498,204|船塢已滿，請前往整理或擴充@640,346|整理@440,508|拓展@640,508|強化@840,508")
        image = np.full((720, 1280, 3), 60, dtype=np.uint8)
        image[173:219, 859:929] = (70, 70, 205)
        image[180:212, 890:898] = 255
        device = _Device()
        device.sleep = lambda _s: None  # type: ignore[method-assign]
        nav = GameNavigator(device, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        with self.assertRaises(DockFullError):
            nav.handle_common_popups(image, boxes)
        self.assertEqual(len(device.taps), 1)
        self.assertTrue(859 <= device.taps[0][0] <= 929 and 173 <= device.taps[0][1] <= 219, device.taps)

    def test_restarts_are_limited_and_can_be_turned_off(self) -> None:
        from al_bot.game.navigator import GameCrashedError

        for limit in (0, 2):
            log, results, bot = self._run([GameCrashedError("遊戲閃退了") for _ in range(9)], limit)
            self.assertEqual((log.count("run"), results, bot.state), (limit + 1, [], "error"))
            self.assertIn("遊戲閃退了", bot.last_error)

    def test_logged_out_account_after_a_crash_still_stops(self) -> None:
        from al_bot.game.navigator import AccountLoginRequiredError, GameCrashedError

        log, _, bot = self._run([GameCrashedError("遊戲閃退了")], 3, ready_error=AccountLoginRequiredError("請先登入"))
        self.assertEqual(log.count("run"), 1)
        self.assertIn("請先登入", bot.last_error)

    def test_emulator_desktop_only_ever_taps_the_game_icon(self) -> None:
        """桌面的「遊戲儲值」曾被當成付費視窗，點「空白處」關閉時點開了廣告."""
        import numpy as np

        from al_bot.game.navigator import GameCrashedError, GameNavigator
        from al_bot.vision.matcher import ScreenVision

        ads = parse(
            "搜索熱門遊戲@485,66|System Apps@108,211|雷電商店@285,210|遊戲儲值@462,210|封魔道士：鬼鎮摸金@639,661"
        )
        taps: list[tuple[int, int]] = []

        class Device:
            def tap(self, x, y, **_kw):
                taps.append((x, y))

            def sleep(self, _s):
                pass

        nav = GameNavigator(Device(), ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertTrue(nav.handle_common_popups(blank, ads))
        self.assertEqual(taps, [])
        self.assertTrue(nav.handle_common_popups(blank, [*ads, *parse("碧藍航線@640,210")]))
        self.assertEqual(taps, [(640, 165)])
        nav._game_pkg = "com.game"
        with self.assertRaises(GameCrashedError):
            nav.handle_common_popups(blank, ads)
        self.assertEqual(len(taps), 1)

    def test_mission_rewards_are_claimed_again_before_midnight(self) -> None:
        """23:59 才打完演習就換日，之後達成的任務獎勵沒領到，也不會寄到信箱."""
        import tempfile
        from datetime import datetime
        from pathlib import Path
        from unittest import mock

        from al_bot.config import ConfigManager
        from al_bot.engine import runner as engine
        from al_bot.game.tasks.base import TaskResult, seconds_to_daily_reset

        self.assertEqual(seconds_to_daily_reset(datetime(2026, 12, 31, 23, 40)), 1200)

        def run(names, left, *, pauses=0, enabled=True):
            log, pause = [], [True] * pauses

            def fake(key):
                def go(_self):
                    log.append(key)
                    paused = key == "opsi" and bool(pause) and pause.pop()
                    return TaskResult(key, True, "", details={"paused_for_reset": paused})
                return type(key, (), {"display_name": key, "__init__": lambda *_a: None, "run": go})

            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(engine, "GameNavigator", mock.Mock()), \
                    mock.patch.object(engine, "InstanceLock", mock.Mock()), \
                    mock.patch.object(engine, "set_keep_awake", mock.Mock()), \
                    mock.patch.object(engine, "seconds_to_daily_reset", lambda: left), \
                    mock.patch.dict(engine.TASK_REGISTRY, {k: fake(k) for k in engine.TASK_REGISTRY}):
                mgr = ConfigManager(Path(tmp) / "config.yaml")
                mgr.update({"daily_routine": {"missions": enabled}})
                bot = engine.BotRunner(mgr)
                bot._build_ldplayer = bot._build_device = bot._get_vision = mock.Mock()
                bot._run_worker(names, "測試")
            self.assertEqual(bot.last_error, "")
            return " ".join(log).replace("mission_claim", "領")

        self.assertEqual(run(["daily_routine"], 7200), "daily_routine")
        self.assertEqual(run(["daily_routine", "pvp", "meta_assist", "opsi"], 7200), "daily_routine pvp meta_assist 領 opsi 領")
        self.assertEqual(run(["pvp", "meta_assist"], 600), "pvp 領 meta_assist 領")
        self.assertEqual(run(["pvp", "opsi"], 7200, pauses=1), "pvp 領 opsi 領 opsi 領")
        self.assertEqual(run(["pvp", "opsi"], 600, enabled=False), "pvp opsi")

    def test_leftover_filter_window_is_cancelled_not_backed_out(self) -> None:
        """篩選視窗的「排序」「稀有度」曾被當成頁名，一直點左上角沒有作用的返回."""
        import numpy as np

        from al_bot.game.navigator import GameNavigator
        from al_bot.vision.matcher import ScreenVision

        boxes = parse("排序@58,53|稀有度@287,55|等級@435,56|SORT@108,64|索引@58,126|全部@288,130|驅逐@729,129|陣營。@58,257|全陣營@288,259|稀有度@71,444|附加索引@85,516|無限制@288,519|可強化@730,519|取消@479,671|確定@801,671")
        state = classify_screen(boxes)
        self.assertIs(state.screen, Screen.FILTER)
        device = _Device()
        device.sleep = lambda _s: None  # type: ignore[method-assign]
        nav = GameNavigator(device, ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav._leave_overlay(np.zeros((720, 1280, 3), dtype=np.uint8), boxes, state))
        self.assertEqual(device.taps, [(479, 671)])

    def test_game_process_must_be_missing_twice(self) -> None:
        from types import SimpleNamespace

        from al_bot.game.navigator import GameCrashedError, GameNavigator

        nav = GameNavigator.__new__(GameNavigator)
        for answers, crashed in (([False, False], True), ([False, True], False), ([None], False), ([True], False)):
            left = list(answers)
            nav.device = SimpleNamespace(
                is_app_running=lambda _p: left.pop(0), sleep=lambda _s: None, screenshot=lambda: "frame"
            )
            nav._game_pkg, nav._alive_checked_at = "com.game", 0.0
            if crashed:
                with self.assertRaises(GameCrashedError):
                    nav.capture()
            else:
                self.assertEqual(nav.capture(), "frame")
                self.assertEqual(nav.capture(), "frame")  # 3 秒內不重複問
            self.assertEqual(left, [])


class ScreenshotRetryTests(unittest.TestCase):
    def _device(self, failures: int):
        from al_bot.device.adb import ADBDevice, DeviceError

        dev = ADBDevice.__new__(ADBDevice)
        dev.serial = "emulator-5554"
        dev._stop_checker = None
        calls: list[int] = []

        def capture_once():
            calls.append(1)
            if len(calls) <= failures:
                raise DeviceError("ADB 指令逾時：exec-out screencap -p")
            return "frame"

        dev._capture_once = capture_once
        dev.sleep = lambda sec: None
        return dev, calls, DeviceError

    def test_transient_timeout_is_retried(self) -> None:
        dev, calls, _ = self._device(failures=2)
        self.assertEqual(dev.capture_raw(), "frame")
        self.assertEqual(len(calls), 3)

    def test_permanent_failure_still_raises(self) -> None:
        dev, _, device_error = self._device(failures=99)
        with self.assertRaises(device_error):
            dev.capture_raw()

    def test_closed_emulator_stops_at_once(self) -> None:
        """模擬器被關掉時不再重試到底；只是逾時、裝置還在清單上時照樣重試."""
        from al_bot.device.adb import CAPTURE_ATTEMPTS, DeviceLostError

        dev, calls, _ = self._device(failures=99)
        dev.list_devices = lambda: []
        with self.assertRaises(DeviceLostError):
            dev.capture_raw()
        self.assertEqual(len(calls), 3)
        dev, calls, device_error = self._device(failures=99)
        dev.list_devices = lambda: [("emulator-5554", "device")]
        with self.assertRaises(device_error) as caught:
            dev.capture_raw()
        self.assertNotIsInstance(caught.exception, DeviceLostError)
        self.assertEqual(len(calls), CAPTURE_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
