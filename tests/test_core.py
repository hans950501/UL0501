"""核心模組與進階自訂策略單元測試."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

import cv2
import numpy as np

from al_bot.config import ConfigManager
from al_bot.device.adb import ADBDevice
from al_bot.device.ldplayer import LDPlayerController
from al_bot.engine.runner import BotRunner, sort_tasks_by_order
from al_bot.game.navigator import (
    DockFullError,
    GameNavigator,
    detect_dialog_gem_danger,
    find_red_dialog_close_x,
    is_oil_commission_confirm_dialog,
    is_probability_info_popup,
)
from al_bot.game.tasks.daily_hard import detect_campaign_chapter, is_hard_mode_screen, parse_stage_code
from al_bot.game.tasks.daily_raids import (
    inspect_daily_raid_card,
    is_daily_raid_carousel,
)
from al_bot.game.tasks.daily_routine import (
    BookCandidate,
    build_tactical_grid_candidates,
    choose_tactical_book,
    extract_level_from_text,
    group_commission_cards,
    resolve_dorm_food_slot,
    score_commission_card,
    score_guild_submission,
)
from al_bot.game.tasks.dock_cleanup import (
    DockShipInfo,
    should_abort_retire_confirm_dialog,
    should_retire_ship,
)
from al_bot.game.tasks.event_shop import should_buy_event_item
from al_bot.game.tasks.meta_assist import MetaCandidate, parse_meta_level, pick_best_meta_candidate
from al_bot.game.tasks.opsi_shop import (
    classify_opsi_shop_item,
    is_opsi_item_sold_out,
    score_opsi_shop_item,
)
from al_bot.game.tasks.pvp import PvpOpponent, choose_pvp_opponent
from al_bot.game.tasks.research import ResearchCandidate, score_research_project
from al_bot.vision.matcher import ScreenVision
from al_bot.vision.ocr import OCRBox, OCREngine
from al_bot.vision.text_norm import normalize_text, text_matches
from al_bot.web.server import start_web_server


def _box(text: str, cx: int, cy: int, half_w: int = 40, half_h: int = 12) -> OCRBox:
    return OCRBox(text, normalize_text(text), 0.99, cx - half_w, cy - half_h, cx + half_w, cy + half_h)


class _FakeDevice:
    def __init__(self) -> None:
        self.taps: list[tuple[int, int, str]] = []
        self.backs: int = 0

    def tap(self, x, y, *, label="", **kwargs):
        self.taps.append((int(x), int(y), label))
        return int(x), int(y)

    def press_back(self):
        self.backs += 1

    def sleep(self, sec):
        pass


class TestCoreModules(unittest.TestCase):
    def test_text_norm_tw_cn_equivalence(self) -> None:
        self.assertEqual(normalize_text("戰術研修"), normalize_text("战术研修"))
        self.assertEqual(normalize_text("隱秘海域"), normalize_text("隐秘海域"))
        self.assertEqual(normalize_text("自律尋敵"), normalize_text("自律寻敌"))
        self.assertEqual(normalize_text("行動力儲備箱"), normalize_text("行动力储备箱"))
        self.assertTrue(text_matches("点击【快速作战】进行扫荡", ("快速作戰",)))
        self.assertTrue(text_matches("塞壬深渊海域 Lv.128", ("深淵海域",)))
        self.assertFalse(text_matches("主線出擊", ("大型作戰",)))

    def test_announcement_popup_clicks_real_x_coord(self) -> None:
        """回歸測試：確保新版活動公告彈窗會準確點擊右上角 X (1203, 93)，不會卡在舊座標."""
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_boxes = [
            OCRBox("活動公告", "活动公告", 0.99, 360, 75, 450, 110),
            OCRBox("系統公告", "系统公告", 0.99, 580, 75, 680, 110),
            OCRBox("X", "x", 0.90, 1190, 80, 1216, 106),
            OCRBox("今日不再顯示", "今日不再显示", 0.99, 1120, 650, 1250, 676),
        ]
        handled = nav.handle_common_popups(blank, boxes=fake_boxes)
        self.assertTrue(handled)
        self.assertEqual(len(dev.taps), 1)
        self.assertEqual((dev.taps[0][0], dev.taps[0][1]), (1203, 93))

    def test_event_list_page_with_checkin_tab_goes_home(self) -> None:
        """回歸測試：活動總覽頁左側「每月簽到」分頁不可被當成簽到彈窗而反覆點下方空白處."""
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_boxes = [
            OCRBox("活動總覽", "活动总览", 0.99, 120, 10, 230, 42),
            OCRBox("EVENT LIST", "eventlist", 0.95, 250, 25, 320, 43),
            OCRBox("每月簽到", "每月签到", 0.99, 30, 505, 140, 540),
            OCRBox("敬請期待", "敬请期待", 0.99, 260, 620, 320, 690),
        ]
        handled = nav.handle_common_popups(blank, boxes=fake_boxes)
        self.assertTrue(handled)
        self.assertEqual(len(dev.taps), 1)
        self.assertEqual((dev.taps[0][0], dev.taps[0][1]), (1234, 34))
        self.assertFalse(nav.is_main_page(blank, boxes=fake_boxes))

    def test_project_root_uses_exe_folder_when_frozen(self) -> None:
        """打包成 exe 後，設定與日誌要放在 exe 旁邊，而不是唯讀的 _internal 內."""
        import sys
        from unittest import mock

        from al_bot import config as cfg_module

        source_root = cfg_module._project_root()
        self.assertTrue((source_root / "al_bot").is_dir())
        fake_exe = Path(tempfile.gettempdir()) / "AzurLaneBot" / "AzurLaneBot.exe"
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(sys, "executable", str(fake_exe)):
            self.assertEqual(cfg_module._project_root(), fake_exe.resolve().parent)

    def test_commission_scoring_and_level_parse(self) -> None:
        rules = {
            "always_pick_keywords": ["高階科研", "魔方"],
            "urgent_furniture_coin_min": 12,
            "normal_priority": "oil",
        }
        sc_major, is_major = score_commission_card("高階科研自主訓練 08:00", is_urgent=False, rules=rules)
        sc_furn, _ = score_commission_card("限時緊急委託 家具幣 18 02:00", is_urgent=True, rules=rules)
        sc_furn_low, _ = score_commission_card("限時緊急委託 家具幣 6 02:00", is_urgent=True, rules=rules)
        sc_oil_high, _ = score_commission_card("油田運輸 石油 180 02:00", is_urgent=False, rules=rules)
        sc_oil_low, _ = score_commission_card("短時油田 石油 60 01:00", is_urgent=False, rules=rules)
        sc_coin, _ = score_commission_card("商船護航 物資 500 02:00", is_urgent=False, rules=rules)

        self.assertTrue(is_major)
        self.assertGreater(sc_major, sc_furn)
        self.assertGreater(sc_furn, sc_oil_high)
        self.assertGreater(sc_oil_high, sc_oil_low)
        self.assertGreater(sc_oil_low, sc_coin)
        self.assertLess(sc_furn_low, sc_oil_high)

        self.assertEqual(extract_level_from_text("Lv.125"), 125)
        self.assertEqual(extract_level_from_text("LV 118"), 118)

    def test_tactical_class_book_rules(self) -> None:
        rules = {
            "ur_use_rainbow_book": True,
            "non_ur_forbid_rainbow": True,
            "prefer_bonus_book": True,
            "fallback_purple_bonus_before_plain_gold": True,
        }
        books_all = [
            BookCandidate("rainbow", True, 100, 300, "T4彩加成"),
            BookCandidate("gold", True, 200, 300, "T3金加成"),
            BookCandidate("gold", False, 300, 300, "T3金無加成"),
            BookCandidate("purple", True, 400, 300, "T2紫加成"),
        ]
        # 1. 彩船（UR）直接用彩色教科書
        pick_ur = choose_tactical_book("rainbow", books_all, rules)
        self.assertIsNotNone(pick_ur)
        assert pick_ur is not None
        self.assertEqual(pick_ur.tier, "rainbow")

        # 2. 金船（SSR）禁止用彩色書，選金色有加成
        pick_ssr = choose_tactical_book("gold", books_all, rules)
        self.assertIsNotNone(pick_ssr)
        assert pick_ssr is not None
        self.assertEqual((pick_ssr.tier, pick_ssr.has_bonus), ("gold", True))

        # 3. 金船且金色有加成用完時：不消耗無加成金書，改選紫色有加成！
        books_no_gold_bonus = [
            BookCandidate("rainbow", True, 100, 300, "T4彩加成"),
            BookCandidate("gold", False, 300, 300, "T3金無加成"),
            BookCandidate("purple", True, 400, 300, "T2紫加成"),
        ]
        pick_fallback = choose_tactical_book("gold", books_no_gold_bonus, rules)
        self.assertIsNotNone(pick_fallback)
        assert pick_fallback is not None
        self.assertEqual((pick_fallback.tier, pick_fallback.has_bonus), ("purple", True))

    def test_research_scoring_rules(self) -> None:
        cfg = {
            "priority_order": [
                "rainbow_project",
                "ur_ship",
                "free_coin",
                "ssr_ship",
                "equipment_project",
                "coin_project",
                "cube_project",
            ],
            "disabled_types": ["cube_project"],
            "ur_ship_keywords": ["埃吉爾", "普利茅斯", "決戰方案"],
            "ssr_ship_keywords": ["定向", "安克雷奇", "柴郡"],
        }
        c_rainbow = ResearchCandidate(0, "UL-001 彩項目 0.5小時", "rainbow", 150, 300)
        c_ur = ResearchCandidate(1, "D-312 埃吉爾 物資 5000", "gold", 400, 300)
        c_free = ResearchCandidate(2, "G-101 免費 基礎研究 資金募集", "blue", 650, 300)
        c_ssr = ResearchCandidate(3, "D-205 定向 安克雷奇 物資 3000", "purple", 750, 300)
        c_cube = ResearchCandidate(4, "H-205 心智魔方 3", "purple", 900, 300)

        s_rainbow = score_research_project(c_rainbow, cfg)
        s_ur = score_research_project(c_ur, cfg)
        s_free = score_research_project(c_free, cfg)
        s_ssr = score_research_project(c_ssr, cfg)
        s_cube = score_research_project(c_cube, cfg)

        self.assertGreater(s_rainbow, s_ur)
        self.assertGreater(s_ur, s_free)
        self.assertGreater(s_free, s_ssr)
        self.assertLess(s_cube, 0)

    def test_guild_whitelist_and_blacklist(self) -> None:
        prio = ["物資", "食物", "防空砲強化部件T2", "主砲強化部件T2"]
        black = ["石油", "主砲強化部件T3", "防空砲強化部件T3"]
        # 細分部位與等級：主砲T3禁止，但主砲T2允許！
        self.assertIsNone(score_guild_submission("提交 主砲強化部件 T3 x6", prio, black))
        self.assertIsNone(score_guild_submission("提交 防空強化部件 T3 x6", prio, black))
        self.assertIsNone(score_guild_submission("捐獻 石油 300", prio, black))

        s_coin = score_guild_submission("提交 物資 1500", prio, black)
        s_food = score_guild_submission("提交 魚雷天婦羅 x3", prio, black)
        s_aa2 = score_guild_submission("提交 防空砲強化部件 T2 x6", prio, black)
        s_gun2 = score_guild_submission("提交 主砲強化部件 T2 x6", prio, black)
        self.assertIsNotNone(s_coin)
        self.assertIsNotNone(s_food)
        self.assertIsNotNone(s_aa2)
        self.assertIsNotNone(s_gun2)
        assert s_coin is not None and s_food is not None and s_aa2 is not None and s_gun2 is not None
        self.assertGreater(s_coin, s_food)
        self.assertGreater(s_food, s_aa2)
        self.assertGreater(s_aa2, s_gun2)

    def test_hard_pvp_meta_and_event_shop_rules(self) -> None:
        self.assertEqual(parse_stage_code("13-4"), (13, "13-4"))
        self.assertEqual(parse_stage_code("11-4"), (11, "11-4"))

        ops = [
            PvpOpponent(0, 32000, 2000, 200, 340),
            PvpOpponent(1, 24000, 1800, 500, 340),
            PvpOpponent(2, 27000, 2100, 800, 340),
        ]
        pick_low = choose_pvp_opponent(ops, {"max_enemy_power": 30000, "opponent_strategy": "lowest_power"})
        self.assertIsNotNone(pick_low)
        assert pick_low is not None
        self.assertEqual(pick_low.slot, 1)

        # META 支援：遇 Lv.15 / TIER.15 秒選；初期只有 Lv.1/3/5 不設下限，直接選當下最高 Lv.5！
        self.assertEqual(parse_meta_level("Lv.15 餘燼"), 15)
        self.assertEqual(parse_meta_level("[雷根斯堡·META]TIER.15"), 15)
        self.assertEqual(parse_meta_level("TIER 12"), 12)
        self.assertEqual(parse_meta_level("強度 8"), 8)
        best15, instant15 = pick_best_meta_candidate(
            [MetaCandidate(5, "Lv.5", 300, 200), MetaCandidate(15, "Lv.15", 300, 300)]
        )
        self.assertTrue(instant15)
        assert best15 is not None
        self.assertEqual(best15.level, 15)

        best5, instant5 = pick_best_meta_candidate(
            [MetaCandidate(1, "Lv.1", 300, 150), MetaCandidate(3, "Lv.3", 300, 220), MetaCandidate(5, "Lv.5", 300, 300)]
        )
        self.assertFalse(instant5)
        assert best5 is not None
        self.assertEqual(best5.level, 5)

        # 普通補給商店（軍火）外觀裝備箱開關 + 避開鑽石商品
        shop_off = {"buy_appearance_box": False, "avoid_gem_items": True, "buy_keywords": ["心智魔方"]}
        shop_on = {"buy_appearance_box": True, "avoid_gem_items": True, "buy_keywords": ["心智魔方"]}
        self.assertFalse(should_buy_event_item("外觀裝備箱 物資 7000", shop_off))
        self.assertTrue(should_buy_event_item("外觀裝備箱 物資 7000", shop_on))
        self.assertFalse(should_buy_event_item("外觀裝備箱 鑽石 200", shop_on))
        self.assertTrue(should_buy_event_item("心智魔方 物資 2000", shop_off))
        self.assertFalse(should_buy_event_item("外觀裝備箱 已售罄", shop_on))

    def test_dock_cleanup_keep_rules_and_safety_brake(self) -> None:
        keep_rules = {
            "keep_locked": True,
            "keep_bulin_ur": True,
            "keep_bulin_ssr": True,
            "keep_bulin_sr": True,
            "keep_rarity_ur": True,
            "keep_rarity_ssr": True,
            "keep_rarity_sr": False,
            "keep_rarity_r": False,
            "keep_meta": True,
            "keep_level_min": 2,
            "keep_keywords": ["獨角獸"],
        }
        # 1. 已鎖定 -> 絕不退役
        ok, _ = should_retire_ship(DockShipInfo("卡辛 Lv.1", "common", 1, True, 150, 250), keep_rules)
        self.assertFalse(ok)
        # 2. 彩/金/紫布里（即使 keep_rarity_sr=False，紫布里仍受專屬保護！）
        for name, rar in [
            ("特裝型布里MKIII Lv.1", "rainbow"),
            ("試作型布里MKII Lv.1", "gold"),
            ("泛用型布里 Lv.1", "purple"),
        ]:
            ok, _ = should_retire_ship(DockShipInfo(name, rar, 1, False, 150, 250), keep_rules)
            self.assertFalse(ok, f"{name} 應受布里保護不退役")
        # 3. 金船 / 彩船 / META / 自訂船名 / Lv.2以上 / 未知稀有度 -> 絕不退役
        for ship in [
            DockShipInfo("企業 Lv.1", "gold", 1, False, 150, 250),
            DockShipInfo("武藏 Lv.1", "rainbow", 1, False, 150, 250),
            DockShipInfo("海倫娜META Lv.1", "purple", 1, False, 150, 250),
            DockShipInfo("獨角獸 Lv.1", "purple", 1, False, 150, 250),
            DockShipInfo("白露 Lv.5", "blue", 5, False, 150, 250),
            DockShipInfo("不明船 Lv.1", "unknown", 1, False, 150, 250),
        ]:
            ok, _ = should_retire_ship(ship, keep_rules)
            self.assertFalse(ok, f"{ship.name} 不應被退役")

        # 4. 未鎖定 Lv.1 白船 / 藍船 / 一般紫船（當 keep_rarity_sr=False）-> 允許退役
        for ship in [
            DockShipInfo("卡辛 Lv.1", "common", 1, False, 150, 250),
            DockShipInfo("波特蘭 Lv.1", "blue", 1, False, 150, 250),
            DockShipInfo("拉菲 Lv.1", "purple", 1, False, 150, 250),
        ]:
            ok, _ = should_retire_ship(ship, keep_rules)
            self.assertTrue(ok, f"{ship.name} 應允許安全退役")

        # 5. 二次確認彈窗緊急煞車
        self.assertTrue(should_abort_retire_confirm_dialog("包含超稀有艦船，是否確定退役？", keep_rules))
        self.assertFalse(should_abort_retire_confirm_dialog("確認退役這 6 艘艦船？", keep_rules))

    def test_config_auto_backup_preserves_user_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            mgr = ConfigManager(cfg_path)
            mgr.update({"daily_hard": {"target_stage": "13-4"}})
            mgr.update({"event_shop": {"buy_appearance_box": True}})
            backups = list((Path(tmp) / "backups").glob("config_*.yaml"))
            self.assertGreaterEqual(len(backups), 1)
            mgr2 = ConfigManager(cfg_path)
            self.assertEqual(mgr2.get("daily_hard", "target_stage"), "13-4")
            self.assertTrue(mgr2.get("event_shop", "buy_appearance_box"))
            self.assertEqual(mgr2.get("dock_cleanup", "mode"), "auto_clean")

    def test_main_page_popup_guard(self) -> None:
        # 確認公告彈窗存在時，is_main_page 必定回傳 False，不會跳過關閉公告
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        blurred_with_notice = [
            OCRBox("活動公告", "活动公告", 0.99, 360, 75, 450, 110),
            OCRBox("出擊", "出击", 0.85, 1150, 520, 1220, 560),
            OCRBox("船塢", "船坞", 0.85, 260, 660, 310, 695),
        ]
        self.assertFalse(nav.is_main_page(blank, boxes=blurred_with_notice))

    def test_opsi_shop_recommended_and_custom_rules(self) -> None:
        from al_bot.config import DEFAULT_CONFIG, DEFAULT_OPSI_SHOP_ORDER, OPSI_SHOP_RECOMMENDED_ENABLED

        shop_cfg = {
            "priority_order": list(DEFAULT_OPSI_SHOP_ORDER),
            "enabled_items": list(OPSI_SHOP_RECOMMENDED_ENABLED),
            "custom_buy_keywords": ["高能電池"],
        }
        self.assertEqual(classify_opsi_shop_item("特種裝備設計圖"), "ur_design_plan")
        self.assertEqual(classify_opsi_shop_item("通用強化部件 T4"), "t4_general")
        self.assertEqual(classify_opsi_shop_item("艦載機強化部件 T4"), "t4_aircraft")
        self.assertEqual(classify_opsi_shop_item("塞壬深淵座標記錄儀"), "abyssal_logger")
        self.assertEqual(classify_opsi_shop_item("海域座標記錄.."), "obscure_logger")
        for gold in ("超空泡發生器", "可塑性機械臂", "奈米陶瓷鋁合..", "結晶化熱強鋼"):
            self.assertEqual(classify_opsi_shop_item(gold), "gear_lab_gold_mat")
        self.assertEqual(classify_opsi_shop_item("META結晶"), "meta_crystal")
        for name, price, item_id in (
            ("機密實驗計劃", 100, "top_secret_plan"), ("裝備研發圖紙..", 50, "ssr_design_plan"),
            ("裝備研發圖紙..", 300, "ur_design_plan"), ("裝備研發圖紙UR型", 300, "ur_design_plan"),
            ("裝備研發物資..", 5, "research_crate_low"), ("裝備研發物資..", 20, "research_crate"),
            ("裝備研發物資..", None, "research_crate_low"), ("裝備研發物資箱T3", 20, "research_crate"),
            ("常規實驗計劃", 20, "regular_plan"), ("試作型突破部..", 100, "breakthrough_parts"),
            ("未知裝備部件..", 20, "t4_general"), ("特別兌換憑證", 100, "special_token"),
            ("META通用戰術教材T1", 1, "meta_crystal"),
        ):
            self.assertEqual(classify_opsi_shop_item(name, price), item_id, name)
        # 推薦順序：先金後紫，同色時裝備研發在裝備強化前面，效能樣本最後
        order = DEFAULT_OPSI_SHOP_ORDER
        gold = ("top_secret_plan", "ssr_design_plan", "gear_lab_gold_mat", "research_crate", "t4_general")
        purple = ("regular_plan", "research_crate_low", "gear_lab_purple_mat", "t3_parts")
        self.assertLess(max(map(order.index, gold)), min(map(order.index, purple)))
        self.assertLess(order.index("gear_lab_gold_mat"), order.index("t4_general"))
        self.assertEqual(OPSI_SHOP_RECOMMENDED_ENABLED[-1], "tuning_sample")
        self.assertEqual(classify_opsi_shop_item("大世界維修箱"), "repair_kit")

        sc_custom, id_c = score_opsi_shop_item("高能電池素材", shop_cfg)
        sc_ur, id_ur = score_opsi_shop_item("特種裝備設計圖", shop_cfg)
        sc_t4, id_t4 = score_opsi_shop_item("通用強化部件 T4", shop_cfg)
        sc_repair, _ = score_opsi_shop_item("大世界維修箱", shop_cfg)
        sc_sold, _ = score_opsi_shop_item("特種裝備設計圖 已售罄", shop_cfg)

        self.assertEqual(id_c, "custom_keyword")
        self.assertEqual(id_ur, "ur_design_plan")
        self.assertEqual(id_t4, "t4_general")
        self.assertGreater(sc_custom, sc_ur)
        self.assertGreater(sc_ur, sc_t4)
        # 系統推薦預設排除大世界維修箱，且已售罄為 0
        self.assertEqual(sc_repair, 0)
        self.assertEqual(sc_sold, 0)

        # 確認 config.example.yaml 語法完整可解析
        example_path = Path(__file__).resolve().parent.parent / "config" / "config.example.yaml"
        self.assertTrue(example_path.exists(), example_path)
        example_mgr = ConfigManager(example_path)
        self.assertTrue(example_mgr.get("opsi_shop", "enabled"))
        self.assertIn("ur_design_plan", example_mgr.get("opsi_shop", "enabled_items"))
        self.assertIn("opsi_shop", DEFAULT_CONFIG)

    def test_global_zero_gem_spend_guard(self) -> None:
        """驗證全域零鑽石防護：文字與紅尖尖圖示彈窗均強制攔截並點擊取消，絕不按確定."""
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, stop_on_dock_full=False, save_error_screenshots=False)  # type: ignore[arg-type]

        # 情境 1：船塢擴充 / 購買皇家料理含鑽石文字彈窗
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        gem_text_boxes = [
            OCRBox("是否花費200鑽石擴充船塢？", "是否花费200钻石扩充船坞", 0.98, 420, 300, 860, 340),
            OCRBox("取消", "取消", 0.99, 430, 480, 530, 520),
            OCRBox("確定", "确定", 0.99, 750, 480, 850, 520),
        ]
        self.assertIsNotNone(detect_dialog_gem_danger(blank, gem_text_boxes, vis))
        handled = nav.handle_common_popups(blank, boxes=gem_text_boxes)
        self.assertTrue(handled)
        # 確認沒有點「確定(800, 500)」，而是點安全取消/關閉
        self.assertTrue(all(x < 700 for x, _, _ in dev.taps))

        # 情境 1b：開啟 stop_on_dock_full 時，「擴充船塢」鑽石彈窗必須先取消（零鑽石），再拋出 DockFullError 觸發自動整理
        dev_dock = _FakeDevice()
        nav_dock = GameNavigator(dev_dock, vis, stop_on_dock_full=True, save_error_screenshots=False)  # type: ignore[arg-type]
        with self.assertRaises(DockFullError):
            nav_dock.handle_common_popups(blank, boxes=gem_text_boxes)
        self.assertEqual(len(dev_dock.taps), 1)
        self.assertTrue(all(x < 700 for x, _, _ in dev_dock.taps))

        # 情境 2：無「鑽石」文字、僅有紅尖尖洋紅圖示的彈窗（例如軍火商店 80 鑽石教材確認視窗）
        gem_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 在彈窗中央繪製 BGR (110, 20, 235) -> HSV H≈167 高飽和洋紅鑽石圖示
        gem_img[310:335, 580:605] = (110, 20, 235)
        icon_only_boxes = [
            OCRBox("確認購買 80？", "确认购买80", 0.95, 520, 300, 740, 340),
            OCRBox("取消", "取消", 0.99, 430, 480, 530, 520),
            OCRBox("確定", "确定", 0.99, 750, 480, 850, 520),
        ]
        reason = detect_dialog_gem_danger(gem_img, icon_only_boxes, vis)
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("鑽石", reason)

    def test_navigation_excludes_dorm_living_room_and_wrong_pages(self) -> None:
        """回歸測試：後宅/生活區彈窗/3D互動房/出擊頁不可誤判為母港，且退出方式安全."""
        vis = ScreenVision()
        # 使用中灰底圖避免觸發 return_to_main() 的全黑畫面略過邏輯
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)

        class _ScriptedOCR:
            def __init__(self, boxes):
                self._boxes = boxes

            def scan(self, image, roi=None):
                return list(self._boxes)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = self._boxes if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _OneStepDevice(_FakeDevice):
            def screenshot(self):
                return blank

        # 1. 真實母港底部導航列 -> is_main_page 為 True
        main_boxes = [
            OCRBox("商店", "商店", 0.99, 100, 665, 150, 695),
            OCRBox("船塢", "船坞", 0.99, 255, 665, 310, 695),
            OCRBox("生活區", "生活区", 0.99, 550, 665, 620, 695),
            OCRBox("科研", "科研", 0.99, 725, 665, 780, 695),
            OCRBox("任務", "任务", 0.99, 885, 665, 935, 695),
            OCRBox("出擊", "出击", 0.99, 1140, 500, 1230, 540),
        ]
        nav = GameNavigator(_OneStepDevice(), vis, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav.is_main_page(blank, boxes=main_boxes))
        self.assertFalse(nav.is_battle_menu(blank, boxes=main_boxes))

        # 2. 出擊頁 / 任務頁（文字不在底部列）-> 絕不可誤判為母港
        battle_boxes = [
            OCRBox("主線", "主线", 0.99, 280, 480, 400, 530),
            OCRBox("大型作戰", "大型作战", 0.99, 600, 400, 760, 450),
            OCRBox("每日任務", "每日任务", 0.99, 660, 595, 760, 630),
            OCRBox("委託任務", "委托任务", 0.99, 820, 595, 930, 630),
            OCRBox("演習", "演习", 0.99, 990, 595, 1060, 630),
        ]
        self.assertFalse(nav.is_main_page(blank, boxes=battle_boxes))
        self.assertTrue(nav.is_battle_menu(blank, boxes=battle_boxes))

        tasklist_boxes = [
            OCRBox("TASKLIST", "tasklist", 0.99, 120, 20, 250, 50),
            OCRBox("任務", "任务", 0.99, 80, 150, 150, 190),
            OCRBox("科研", "科研", 0.99, 450, 300, 520, 340),
        ]
        self.assertFalse(nav.is_main_page(blank, boxes=tasklist_boxes))

        # 3. 後宅：is_main_page 為 False，return_to_main 必點左上黃色 < (62, 50)，嚴禁點右上 (1234, 34)
        dorm_boxes = [
            OCRBox("舒適度 376", "舒适度376", 0.99, 880, 35, 1010, 65),
            OCRBox("目前樓層 1F", "目前楼层1f", 0.99, 1070, 35, 1200, 65),
            OCRBox("食量 35581/40000", "食量35581/40000", 0.99, 200, 645, 340, 675),
        ]
        dev_dorm = _OneStepDevice()
        vis_dorm = ScreenVision()
        vis_dorm.ocr = _ScriptedOCR(dorm_boxes)  # type: ignore[assignment]
        nav_dorm = GameNavigator(dev_dorm, vis_dorm, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav_dorm.is_dorm_page(blank, boxes=dorm_boxes))
        self.assertFalse(nav_dorm.is_main_page(blank, boxes=dorm_boxes))
        self.assertFalse(nav_dorm.return_to_main(max_steps=2))
        self.assertTrue(dev_dorm.taps)
        self.assertTrue(all((x, y) == (62, 50) for x, y, _ in dev_dorm.taps))
        self.assertFalse(any((x, y) == (1234, 34) for x, y, _ in dev_dorm.taps))

        # 4. 生活區彈窗：is_main_page 為 False，return_to_main 點左側安全區 (50, 360)，不碰右側宿舍計劃
        living_boxes = [
            OCRBox("學院", "学院", 0.99, 190, 370, 260, 410),
            OCRBox("後宅", "后宅", 0.99, 390, 370, 460, 410),
            OCRBox("養成計劃", "养成计划", 0.99, 1020, 260, 1140, 295),
            OCRBox("宿舍計劃", "宿舍计划", 0.99, 1020, 580, 1140, 620),
            # 模擬半透明背景仍掃到底部列文字
            OCRBox("商店", "商店", 0.60, 100, 665, 150, 695),
            OCRBox("船塢", "船坞", 0.60, 255, 665, 310, 695),
            OCRBox("生活區", "生活区", 0.60, 550, 665, 620, 695),
        ]
        dev_living = _OneStepDevice()
        vis_living = ScreenVision()
        vis_living.ocr = _ScriptedOCR(living_boxes)  # type: ignore[assignment]
        nav_living = GameNavigator(dev_living, vis_living, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav_living.is_living_overlay(blank, boxes=living_boxes))
        self.assertFalse(nav_living.is_main_page(blank, boxes=living_boxes))
        self.assertFalse(nav_living.return_to_main(max_steps=1))
        self.assertEqual([(x, y) for x, y, _ in dev_living.taps], [(50, 360)])

        # 5. 3D 角色互動房：右上角有「隱藏」、無底部列 -> 點左上安全牆面 (220, 220)
        room_boxes = [
            OCRBox("隱藏", "隐藏", 0.99, 1160, 25, 1220, 55),
            OCRBox("怨仇", "怨仇", 0.99, 110, 555, 180, 585),
        ]
        dev_room = _OneStepDevice()
        vis_room = ScreenVision()
        vis_room.ocr = _ScriptedOCR(room_boxes)  # type: ignore[assignment]
        nav_room = GameNavigator(dev_room, vis_room, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav_room.is_interactive_room(blank, boxes=room_boxes))
        self.assertFalse(nav_room.is_main_page(blank, boxes=room_boxes))
        self.assertFalse(nav_room.return_to_main(max_steps=1))
        self.assertEqual([(x, y) for x, y, _ in dev_room.taps], [(220, 220)])

        # 6. 章節辨識 helper（支援 11-4、11—4、第11章、CH.11）
        self.assertEqual(detect_campaign_chapter([OCRBox("11—4", "11—4", 0.95, 600, 300, 680, 340)]), 11)
        self.assertEqual(detect_campaign_chapter([OCRBox("11–4 撕裂黑夜!", "11–4撕裂黑夜!", 0.93, 960, 460, 1050, 495)]), 11)
        self.assertEqual(detect_campaign_chapter([OCRBox("第 11 章", "第11章", 0.95, 200, 40, 320, 70)]), 11)
        self.assertEqual(detect_campaign_chapter([OCRBox("CH.11", "ch.11", 0.95, 200, 40, 320, 70)]), 11)
        self.assertIsNone(detect_campaign_chapter([OCRBox("TASKLIST", "tasklist", 0.95, 100, 30, 200, 60)]))

        # 7. 主線困難模式地圖頁（底部同樣有作戰檔案/每日任務/委託任務/演習）絕不可被 is_battle_menu 誤判為出擊選單！
        campaign_hard_boxes = [
            OCRBox("WEIGH ANCHOR", "weighanchor", 0.97, 170, 25, 290, 52),
            OCRBox("第11章", "第11章", 0.99, 130, 75, 210, 105),
            OCRBox("上一章", "上一章", 0.99, 30, 425, 85, 455),
            OCRBox("下一章", "下一章", 0.99, 1205, 425, 1265, 455),
            OCRBox("11–4 撕裂黑夜!", "11–4撕裂黑夜!", 0.92, 950, 460, 1060, 495),
            OCRBox("3/3", "3/3", 0.99, 95, 600, 140, 632),
            OCRBox("普通", "普通", 0.99, 90, 640, 145, 672),
            OCRBox("作戰檔案", "作战档案", 0.99, 210, 645, 310, 678),
            OCRBox("每日任務", "每日任务", 0.99, 825, 645, 925, 678),
            OCRBox("委託任務", "委托任务", 0.99, 985, 645, 1085, 678),
            OCRBox("演習", "演习", 0.99, 1170, 645, 1240, 678),
        ]
        self.assertFalse(nav.is_battle_menu(blank, boxes=campaign_hard_boxes))
        self.assertTrue(is_hard_mode_screen(campaign_hard_boxes))
        campaign_normal_boxes = [
            OCRBox("第11章", "第11章", 0.99, 130, 75, 210, 105),
            OCRBox("困難", "困难", 0.99, 90, 640, 145, 672),
            OCRBox("作戰檔案", "作战档案", 0.99, 210, 645, 310, 678),
        ]
        self.assertFalse(is_hard_mode_screen(campaign_normal_boxes))

    def test_daily_hard_switches_chapter_before_toggling_hard_mode(self) -> None:
        """回歸測試：從第 14 章進入時，必須先切回第 11 章再點困難模式（避免未開放困難章節點不動）."""
        from al_bot.game.tasks.daily_hard import DailyHardTask

        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        scenes = [
            # 剛進主線（第 14 章，普通，非 battle_menu）
            [OCRBox("第14章", "第14章", 0.99, 130, 75, 210, 105), OCRBox("上一章", "上一章", 0.99, 30, 425, 85, 455)],
            # 讀章節 loop 1：第 14 章 -> 點上一章
            [OCRBox("第14章", "第14章", 0.99, 130, 75, 210, 105), OCRBox("上一章", "上一章", 0.99, 30, 425, 85, 455)],
            # 讀章節 loop 2：第 11 章
            [OCRBox("第11章", "第11章", 0.99, 130, 75, 210, 105), OCRBox("困難", "困难", 0.99, 90, 640, 145, 672)],
            # 檢查模式：第 11 章仍為普通 -> 點困難
            [OCRBox("第11章", "第11章", 0.99, 130, 75, 210, 105), OCRBox("困難", "困难", 0.99, 90, 640, 145, 672)],
            # 驗證已切為困難模式（出現 3/3 與 普通）
            [
                OCRBox("第11章", "第11章", 0.99, 130, 75, 210, 105),
                OCRBox("3/3", "3/3", 0.99, 95, 600, 140, 632),
                OCRBox("普通", "普通", 0.99, 90, 640, 145, 672),
            ],
        ]

        class _SeqOCR:
            def __init__(self):
                self.idx = 0

            def _cur(self):
                return scenes[min(self.idx, len(scenes) - 1)]

            def scan(self, image, roi=None):
                cur = self._cur()
                self.idx += 1
                return list(cur)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = self._cur() if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _StubNav:
            def __init__(self):
                self.device = _FakeDevice()
                self.vision = ScreenVision()
                self.vision.ocr = _SeqOCR()  # type: ignore[assignment]

            def open_battle_menu(self):
                return True

            def find_and_tap(self, **kwargs):
                self.device.tap(340, 360, label=kwargs.get("label", ""))
                return object()

            def capture(self):
                return blank

            def is_battle_menu(self, img, boxes):
                return False

            def save_debug_screenshot(self, tag, img=None):
                return None

        nav = _StubNav()
        task = DailyHardTask(nav, {"daily_hard": {"target_stage": "11-4"}})  # type: ignore[arg-type]
        self.assertTrue(task._enter_main_campaign_hard(11))
        labels = [lbl for _, _, lbl in nav.device.taps]
        self.assertEqual(labels, ["進入主線關卡", "上一章(OCR)", "切換困難模式"])

    def test_guild_probability_info_popup_not_treated_as_gem_spend(self) -> None:
        """回歸測試：大艦隊補給包『少量鑽石0.20%』純機率說明視窗點紅X關閉，不可誤報為消費彈窗."""
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        info_boxes = [
            OCRBox("訊息", "讯息", 0.99, 360, 180, 420, 212),
            OCRBox("指揮部派發的補給包，必定可獲得以下道具", "指挥部派发的补给包必定可获得以下道具", 0.99, 380, 235, 760, 265),
            OCRBox("有機率額外獲得以下道具(所有機率單獨計算)", "有机率额外获得以下道具", 0.99, 380, 305, 760, 335),
            OCRBox("少量鑽石0.20%", "少量钻石0.20%", 0.99, 380, 445, 510, 478),
        ]
        self.assertTrue(is_probability_info_popup(blank, info_boxes, vis))
        self.assertIsNone(detect_dialog_gem_danger(blank, info_boxes, vis))
        self.assertTrue(nav.handle_common_popups(blank, boxes=info_boxes))
        self.assertEqual([(x, y) for x, y, _ in dev.taps], [(889, 194)])

        # 若彈窗裡同時有『確定 / 購買 / 花費』，依然必須強制攔截！
        fake_spend = info_boxes + [OCRBox("確定", "确定", 0.99, 750, 480, 850, 520)]
        self.assertFalse(is_probability_info_popup(blank, fake_spend, vis))
        self.assertIsNotNone(detect_dialog_gem_danger(blank, fake_spend, vis))

    def test_daily_raid_card_status_detection(self) -> None:
        """回歸測試：每日副本列表不可把別張卡的 0/3 當成本卡已打完，且能辨識『今日未開放』."""
        boxes = [
            OCRBox("DAILYRAID", "dailyraid", 0.99, 120, 5, 200, 25),
            OCRBox("3/3", "3/3", 0.99, 215, 110, 255, 138),
            OCRBox("商船護送", "商船护送", 0.99, 220, 360, 325, 392),
            OCRBox("3/3", "3/3", 0.99, 420, 80, 460, 108),
            OCRBox("今日未開放", "今日未开放", 0.99, 415, 275, 535, 305),
            OCRBox("海域突進", "海域突进", 0.99, 425, 365, 545, 400),
            OCRBox("0/3", "0/3", 0.99, 835, 140, 875, 168),
            OCRBox("戰術研修", "战术研修", 0.99, 830, 350, 940, 378),
        ]
        self.assertTrue(is_daily_raid_carousel(boxes))
        t_escort = next(b for b in boxes if b.text == "商船護送")
        t_maritime = next(b for b in boxes if b.text == "海域突進")
        t_tactical = next(b for b in boxes if b.text == "戰術研修")
        self.assertEqual(inspect_daily_raid_card(boxes, t_escort, frame_size=(1024, 536)), "open")
        self.assertEqual(inspect_daily_raid_card(boxes, t_maritime, frame_size=(1024, 536)), "locked")
        self.assertEqual(inspect_daily_raid_card(boxes, t_tactical, frame_size=(1024, 536)), "done")

    def test_ensure_game_ready_returns_from_battle_menu(self) -> None:
        """回歸測試：啟動時若遊戲停在『出擊』等子頁面，不可盲點 safe_blank 等到 90 秒逾時，必須返回母港."""
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        scenes = [
            # 第 1 幀：出擊頁
            [
                OCRBox("MAX: 14400", "max:14400", 0.99, 640, 2, 740, 20),
                OCRBox("主線", "主线", 0.99, 280, 480, 400, 530),
                OCRBox("大型作戰", "大型作战", 0.99, 600, 400, 760, 450),
                OCRBox("每日任務", "每日任务", 0.99, 660, 595, 760, 630),
                OCRBox("委託任務", "委托任务", 0.99, 820, 595, 930, 630),
            ],
            # 第 2 幀：回到母港
            [
                OCRBox("商店", "商店", 0.99, 100, 665, 150, 695),
                OCRBox("船塢", "船坞", 0.99, 255, 665, 310, 695),
                OCRBox("生活區", "生活区", 0.99, 550, 665, 620, 695),
                OCRBox("出擊", "出击", 0.99, 1140, 500, 1230, 540),
            ],
        ]

        class _SeqOCR:
            def __init__(self):
                self.i = 0

            def scan(self, image, roi=None):
                cur = scenes[min(self.i, len(scenes) - 1)]
                self.i += 1
                return list(cur)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = scenes[min(self.i - 1, len(scenes) - 1)] if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _ReadyDevice(_FakeDevice):
            def screenshot(self):
                return blank

        dev = _ReadyDevice()
        vis = ScreenVision()
        vis.ocr = _SeqOCR()  # type: ignore[assignment]
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        nav.ensure_game_ready(auto_start=False, timeout_sec=10)
        self.assertEqual([(x, y) for x, y, _ in dev.taps], [(58, 48)])

    def test_pause_dialog_resumes_and_in_battle_does_not_tap_pause(self) -> None:
        """回歸測試：戰鬥中不可誤判『今日不再提示』為公告去點右上暫停；遇暫停彈窗須點『繼續戰鬥』."""
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        vis = ScreenVision()

        # 1. 『今日不再提示』不可誤觸公告彈窗關閉 X (1203, 93)
        dev1 = _FakeDevice()
        nav1 = GameNavigator(dev1, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        hint_boxes = [OCRBox("今日不再提示", "今日不再提示", 0.99, 580, 510, 700, 535)]
        self.assertFalse(nav1.handle_common_popups(blank, boxes=hint_boxes))
        self.assertEqual(dev1.taps, [])

        # 2. 暫停彈窗 -> 點擊『繼續戰鬥』而非『退出戰鬥』
        pause_boxes = [
            OCRBox("暫停", "暂停", 0.99, 320, 160, 400, 195),
            OCRBox("退出戰鬥", "退出战斗", 0.99, 440, 485, 580, 535),
            OCRBox("繼續戰鬥", "继续战斗", 0.99, 680, 485, 830, 535),
        ]
        dev2 = _FakeDevice()
        nav2 = GameNavigator(dev2, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav2.is_pause_dialog(blank, boxes=pause_boxes))
        self.assertTrue(nav2.handle_common_popups(blank, boxes=pause_boxes))
        self.assertEqual([(x, y) for x, y, _ in dev2.taps], [(755, 510)])

        # 3. 戰鬥中（左上『停止自律』）-> return_to_main 絕不可點擊右上暫停 (1234, 34)
        battle_boxes = [OCRBox("停止自律", "停止自律", 0.99, 30, 15, 130, 45)]

        class _BattleOCR:
            def scan(self, image, roi=None):
                return list(battle_boxes)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = battle_boxes if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _BattleDev(_FakeDevice):
            def screenshot(self):
                return blank

        dev3 = _BattleDev()
        vis3 = ScreenVision()
        vis3.ocr = _BattleOCR()  # type: ignore[assignment]
        nav3 = GameNavigator(dev3, vis3, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertTrue(nav3.is_in_battle(blank, boxes=battle_boxes))
        self.assertFalse(nav3.return_to_main(max_steps=2))
        self.assertEqual(dev3.taps, [])

    def test_daily_hard_multiple_sorties_clicks_max_before_sortie(self) -> None:
        """回歸測試：出現『連續作戰』視窗時必須先點 MAX 再點『出擊』."""
        from al_bot.game.tasks.daily_hard import DailyHardTask, is_multiple_sorties_dialog

        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        dlg_boxes = [
            OCRBox("連續作戰", "连续作战", 0.99, 130, 140, 310, 180),
            OCRBox("作戰次數", "作战次数", 0.99, 220, 275, 420, 315),
            OCRBox("MAX", "max", 0.99, 880, 275, 958, 315),
            OCRBox("出擊", "出击", 0.99, 760, 560, 960, 635),
        ]
        self.assertTrue(is_multiple_sorties_dialog(dlg_boxes))

        class _SortieOCR:
            def scan(self, image, roi=None):
                return list(dlg_boxes)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = dlg_boxes if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _StubNav:
            def __init__(self):
                self.device = _FakeDevice()
                self.vision = ScreenVision()
                self.vision.ocr = _SortieOCR()  # type: ignore[assignment]

            def capture(self):
                return blank

            def look(self):
                return blank, list(dlg_boxes), None

            def handle_common_popups(self, img, boxes):
                return False

            def find_and_tap(self, **kwargs):
                self.device.tap(860, 597, label=kwargs.get("label", ""))
                return object()

        nav = _StubNav()
        task = DailyHardTask(nav, {"daily_hard": {"target_stage": "11-4"}})  # type: ignore[arg-type]
        self.assertTrue(task._confirm_sortie_with_max("11-4"))
        self.assertEqual([lbl for _, _, lbl in nav.device.taps], ["連續作戰MAX", "困難11-4連續出擊"])

    def test_zero_gem_guard_closes_buy_coin_dialog_via_red_x(self) -> None:
        """回歸測試：無『取消』鈕的『購買物資（鑽石）』視窗必須點擊右上紅 X 關閉，不可點確定或無限卡在 safe_blank."""
        import cv2

        canvas = np.full((720, 1280, 3), 80, dtype=np.uint8)
        # 在 (930, 175) 畫出一個 72x49 的鮮紅關閉按鈕並加上白色 X（BGR 橘紅 H≈4）
        cv2.rectangle(canvas, (894, 151), (966, 200), (60, 70, 220), thickness=-1)
        cv2.line(canvas, (916, 163), (944, 187), (255, 255, 255), thickness=2)
        cv2.line(canvas, (944, 163), (916, 187), (255, 255, 255), thickness=2)

        self.assertEqual(find_red_dialog_close_x(canvas), (930, 176))
        dev = _FakeDevice()
        vis = ScreenVision()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        buy_coin_boxes = [
            OCRBox("是否花費 100 鑽石購買 3000 物資", "是否花费100钻石购买3000物资", 0.99, 440, 415, 840, 445),
            OCRBox("商店", "商店", 0.99, 420, 495, 560, 545),
            OCRBox("確定", "确定", 0.99, 680, 495, 840, 545),
        ]
        self.assertTrue(nav.handle_common_popups(canvas, boxes=buy_coin_boxes))
        self.assertEqual([(x, y) for x, y, _ in dev.taps], [(930, 176)])

        # 實測回歸：就算對話文字含『否』且落在舊版 dialog_buttons (y=422)，也絕不可誤當取消鈕點擊內文！
        dev_low = _FakeDevice()
        nav_low = GameNavigator(dev_low, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        low_text_boxes = [
            OCRBox("是否花費 100 鑽石購買 3000 物資", "是否花费100钻石购买3000物资", 0.96, 456, 408, 824, 437),
            OCRBox("商店", "商店", 0.99, 420, 495, 560, 545),
            OCRBox("確定", "确定", 0.99, 680, 495, 840, 545),
        ]
        self.assertTrue(nav_low.handle_common_popups(canvas, boxes=low_text_boxes))
        self.assertEqual([(x, y) for x, y, _ in dev_low.taps], [(930, 176)])

    def test_research_queue_full_and_room_top_left_return(self) -> None:
        """回歸測試：科研『隊列詳情』滿 5/5 不誤點『停止研發』；3D 互動房對話結束優先點左上『返回』."""
        from al_bot.game.tasks.research import ResearchTask

        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        queue_boxes = [
            OCRBox("隊列詳情", "队列详情", 0.99, 130, 38, 220, 68),
            OCRBox("進行中", "进行中", 0.99, 190, 555, 270, 585),
            OCRBox("等待進行", "等待进行", 0.99, 400, 555, 485, 585),
            OCRBox("等待進行", "等待进行", 0.99, 620, 555, 705, 585),
            OCRBox("等待進行", "等待进行", 0.99, 840, 555, 925, 585),
            OCRBox("等待進行", "等待进行", 0.99, 1060, 555, 1145, 585),
        ]

        class _FixedOCR:
            def __init__(self, bxs):
                self._bxs = bxs

            def scan(self, image, roi=None):
                return list(self._bxs)

            def find_first(self, image, keywords, roi=None, boxes=None):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                pool = self._bxs if boxes is None else boxes
                for b in pool:
                    if roi is not None and not (roi[0] <= b.cx <= roi[2] and roi[1] <= b.cy <= roi[3]):
                        continue
                    if text_matches(b.text, kws):
                        return b
                return None

        class _Dev(_FakeDevice):
            def screenshot(self):
                return blank

        dev_q = _Dev()
        vis_q = ScreenVision()
        vis_q.ocr = _FixedOCR(queue_boxes)  # type: ignore[assignment]
        nav_q = GameNavigator(dev_q, vis_q, save_error_screenshots=False)  # type: ignore[arg-type]
        task = ResearchTask(nav_q, {"research": {"enabled": True}})
        claimed, is_full = task._check_research_queue()
        self.assertEqual(claimed, 0)
        self.assertTrue(is_full)

        # 3D 互動房對話結束後：就算奇數步也必須點左上『返回』，不可點右上設定齒輪
        room_done_boxes = [OCRBox("返回", "返回", 0.99, 65, 35, 125, 65)]
        dev_r = _Dev()
        vis_r = ScreenVision()
        vis_r.ocr = _FixedOCR(room_done_boxes)  # type: ignore[assignment]
        nav_r = GameNavigator(dev_r, vis_r, save_error_screenshots=False)  # type: ignore[arg-type]
        self.assertFalse(nav_r.return_to_main(max_steps=3))
        self.assertTrue(all((x, y) == (95, 50) for x, y, _ in dev_r.taps))

    def test_oil_commission_confirm_exempt_only_without_gem_danger(self) -> None:
        """實測高階委託會彈出『本次委託需要花費 1200 石油』，僅豁免純石油彈窗，含鑽石/花費仍一律攔截."""
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        vis = ScreenVision()
        oil_boxes = [
            OCRBox("本次委託需要花費", "本次委托需要花费", 0.99, 460, 340, 660, 375),
            OCRBox("1200石油", "1200石油", 0.99, 680, 340, 790, 375),
            OCRBox("取消", "取消", 0.99, 410, 490, 520, 540),
            OCRBox("確定", "确定", 0.99, 710, 490, 820, 540),
        ]
        self.assertTrue(is_oil_commission_confirm_dialog(blank, oil_boxes, vis))
        self.assertIsNone(detect_dialog_gem_danger(blank, oil_boxes, vis))

        # 若同時含鑽石或購買字樣 -> 絕對不可豁免！
        gem_oil_boxes = oil_boxes + [OCRBox("鑽石", "钻石", 0.99, 550, 380, 620, 410)]
        self.assertFalse(is_oil_commission_confirm_dialog(blank, gem_oil_boxes, vis))
        self.assertIsNotNone(detect_dialog_gem_danger(blank, gem_oil_boxes, vis))

        # 普通『花費 500』（非委託石油） -> 仍然攔截！
        generic_spend_boxes = [
            OCRBox("是否花費 500", "是否花费 500", 0.99, 480, 340, 720, 375),
            OCRBox("取消", "取消", 0.99, 410, 490, 520, 540),
            OCRBox("確定", "确定", 0.99, 710, 490, 820, 540),
        ]
        self.assertFalse(is_oil_commission_confirm_dialog(blank, generic_spend_boxes, vis))
        self.assertIsNotNone(detect_dialog_gem_danger(blank, generic_spend_boxes, vis))

        # 含『本次委託需要花費 石油』但畫面出現洋紅鑽石圖示 -> 仍然攔截！
        with_gem_icon = blank.copy()
        with_gem_icon[300:340, 600:640] = (120, 20, 230)  # HSV 約 H=166 高飽和洋紅
        self.assertFalse(is_oil_commission_confirm_dialog(with_gem_icon, oil_boxes, vis))
        self.assertIsNotNone(detect_dialog_gem_danger(with_gem_icon, oil_boxes, vis))

    def test_tactical_grid_candidates_match_real_exp_labels(self) -> None:
        """實測戰術學院 2x6 網格以位置區分 T4/T3/T2/T1，並以 EXP200%/EXP150% 判斷加成."""
        boxes = [
            OCRBox("EXP200%", "exp200%", 0.99, 220, 300, 298, 326),
            OCRBox("EXP150%", "exp150%", 0.99, 658, 300, 734, 326),
            OCRBox("EXP150%", "exp150%", 0.99, 225, 412, 305, 438),
            OCRBox("EXP150%", "exp150%", 0.99, 658, 412, 734, 438),
            OCRBox("0", "0", 0.99, 710, 378, 730, 400),  # 模擬金加成書歸零
        ]
        cands = build_tactical_grid_candidates(boxes)
        self.assertEqual(len(cands), 12)
        # 非彩船禁彩書，且金加成歸零 -> 必選紫加成（T2 r1c0）而不是無加成金書！
        chosen = choose_tactical_book(
            "gold",
            cands,
            {
                "ur_use_rainbow_book": True,
                "non_ur_forbid_rainbow": True,
                "prefer_bonus_book": True,
                "fallback_purple_bonus_before_plain_gold": True,
            },
        )
        assert chosen is not None
        self.assertEqual((chosen.tier, chosen.has_bonus, chosen.cx, chosen.cy), ("purple", True, 261, 458))

    def test_dorm_food_slot_exact_mapping(self) -> None:
        """實測後宅顯示『食物1000..20000』，須精準區分 1000 vs 10000 並點圖示中央."""
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        vis = ScreenVision()
        food_boxes = [
            OCRBox("食物1000", "食物1000", 0.99, 400, 495, 476, 525),
            OCRBox("食物3000", "食物3000", 0.99, 650, 495, 726, 525),
            OCRBox("食物5000", "食物5000", 0.99, 775, 495, 851, 525),
            OCRBox("食物10000", "食物10000", 0.99, 895, 495, 979, 525),
        ]
        self.assertEqual(resolve_dorm_food_slot("氧氣可樂", food_boxes, vis.ocr, blank), (438, 445))
        self.assertEqual(resolve_dorm_food_slot("魚雷天婦羅", food_boxes, vis.ocr, blank), (688, 445))
        self.assertEqual(resolve_dorm_food_slot("海軍咖哩", food_boxes, vis.ocr, blank), (813, 445))

    def test_opsi_port_store_sold_out_and_truncated_names(self) -> None:
        """實測藍港商店顯示『效能樣本-恢..』與『可兌換次數 6/6』（0/6 為已售罄）."""
        self.assertTrue(is_opsi_item_sold_out("效能樣本-恢.. 可兌換次數 0/4"))
        self.assertFalse(is_opsi_item_sold_out("效能樣本-恢.. 可兌換次數 4/4"))
        self.assertEqual(classify_opsi_shop_item("效能樣本-攻.. 可兌換次數 4/4"), "tuning_sample")
        self.assertIsNone(classify_opsi_shop_item("效能樣本-攻.. 可兌換次數 0/4"))

    def test_retire_confirm_dialog_checks_bulin_names_directly(self) -> None:
        """實測退役確認彈窗直接顯示艦船名稱卡片（如『泛用型布里』），須依 keep_bulin_* 煞車."""
        self.assertTrue(
            should_abort_retire_confirm_dialog("哥倫比亞 泛用型布里 泛用型布里", {"keep_bulin_sr": True})
        )
        self.assertFalse(
            should_abort_retire_confirm_dialog("哥倫比亞 泛用型布里 泛用型布里", {"keep_bulin_sr": False})
        )
        self.assertTrue(
            should_abort_retire_confirm_dialog("試作型布里MKII", {"keep_bulin_ssr": True, "keep_bulin_sr": False})
        )
        self.assertTrue(
            should_abort_retire_confirm_dialog("特裝型布里MKIII", {"keep_bulin_ur": True, "keep_bulin_sr": False})
        )

    def test_academy_page_is_not_living_overlay_and_time_sensitive_order(self) -> None:
        """回歸測試：學院地圖含『指揮喵』建築，絕不可誤判為生活區彈窗；且時效性任務排在最前面."""
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        vis = ScreenVision()
        dev = _FakeDevice()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        academy_boxes = [
            OCRBox("學院", "学院", 0.99, 120, 35, 195, 70),
            OCRBox("ACADEMY", "academy", 0.99, 200, 45, 290, 68),
            OCRBox("指揮喵", "指挥喵", 0.99, 110, 270, 215, 310),
            OCRBox("戰術學院", "战术学院", 0.99, 700, 155, 840, 195),
            OCRBox("補給商店", "补给商店", 0.99, 980, 180, 1130, 220),
        ]
        self.assertFalse(nav.is_living_overlay(blank, boxes=academy_boxes))

        # 排程順序：時效性（daily_routine -> research -> event_shop -> opsi_shop）必須早於 daily_raids / opsi
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(Path(tmp) / "config.yaml")
            order = BotRunner(mgr)._normalize_task_names(["all"])
            self.assertEqual(order[:4], ["daily_routine", "research", "event_shop", "opsi_shop"])
            self.assertLess(order.index("opsi_shop"), order.index("daily_raids"))
            self.assertLess(order.index("daily_raids"), order.index("opsi"))

    def test_custom_task_order_persists_and_appends_missing(self) -> None:
        """使用者自訂任務執行順序須生效，且舊設定缺少的新任務會補在後方不遺漏."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(Path(tmp) / "config.yaml")
            custom = ["event_shop", "pvp", "daily_routine"]
            mgr.update({"schedule": {"task_order": custom}})
            runner = BotRunner(mgr)
            resolved = runner._normalize_task_names(["all"])
            self.assertEqual(resolved[:3], ["event_shop", "pvp", "daily_routine"])
            self.assertIn("research", resolved)
            self.assertIn("opsi", resolved)

            self.assertEqual(sort_tasks_by_order(["opsi", "research"], ["research", "opsi"]), ["research", "opsi"])

    def test_academy_collect_via_shortcut_drawer(self) -> None:
        """抽屜領取以「數字有沒有消失」判定結果，不可以按過就回報領到."""
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        main_boxes = [
            _box("出擊", 1160, 540), _box("商店", 125, 677), _box("船塢", 278, 677), _box("生活區", 583, 677),
            _box("研發", 760, 677), _box("任務", 910, 677), _box("建造", 1060, 677), _box("大艦隊", 1212, 677),
        ]
        drawer = [
            _box("海軍食堂", 138, 179), _box("合作社", 326, 179), _box("大講堂", 500, 179),
            _box("軍事委託", 126, 271), _box("戰術學院", 127, 413), _box("軍部研究室", 140, 555),
            _box("前往", 465, 292), _box("前往", 465, 434), _box("前往", 465, 576),
        ]

        class _Dev(_FakeDevice):
            opened = False
            oil, coin, book = 3600, 324, 0

            def screenshot(self):
                return blank

            def tap(self, x, y, *, label="", **kwargs):
                super().tap(x, y, label=label)
                if label.startswith("展開"):
                    self.opened = True
                elif label.startswith("關閉快捷"):
                    self.opened = False
                elif label == "領取合作社":
                    self.coin = 0

        dev = _Dev()

        class _OCR(OCREngine):
            def scan(self, image, roi=None):
                if not dev.opened:
                    return list(main_boxes)
                amounts = [(dev.oil, 141), (dev.coin, 314), (dev.book, 480)]
                return drawer + [_box(str(n), x, 88) for n, x in amounts if n]

        vis = ScreenVision()
        vis.ocr = _OCR()
        nav = GameNavigator(dev, vis, save_error_screenshots=False)  # type: ignore[arg-type]
        nav.return_to_main = lambda max_steps=12: True  # type: ignore[method-assign]
        res = DailyRoutineTask(nav, {"daily_routine": {"academy_collect": True}})._run_academy_collect()
        self.assertEqual(res, "海軍食堂沒領到(3600，可能已達持有上限)、合作社+324、大講堂已點(沒讀到待領數字)")
        # 抽屜留給接下來的委託直接用；要回母港的步驟由 return_to_main 關閉
        self.assertNotIn("關閉快捷抽屜", [lbl for _, _, lbl in dev.taps])

    def test_daily_routine_retries_once_and_reports_failed_steps(self) -> None:
        from al_bot.game.tasks.daily_routine import DailyRoutineTask

        cfg = {"daily_routine": {k: False for k in ("academy_collect", "commission", "tactical_class", "dorm")}}
        nav = GameNavigator(_FakeDevice(), ScreenVision(), save_error_screenshots=False)  # type: ignore[arg-type]
        nav.return_to_main = lambda max_steps=12: True  # type: ignore[method-assign]
        task = DailyRoutineTask(nav, cfg)
        guild = iter(["未進入大艦隊", "後勤提交1次"])
        task._run_guild = lambda rules: next(guild)  # type: ignore[method-assign]
        task._run_missions = lambda: "未找到任務頁"  # type: ignore[method-assign]
        task._run_mail = lambda: "無未讀郵件"  # type: ignore[method-assign]
        res = task.run()
        self.assertFalse(res.success)
        self.assertEqual(res.details["大艦隊"], "後勤提交1次")
        self.assertIn("任務領獎 未完成", res.summary)

    def test_hard_and_meta_remaining_attempts(self) -> None:
        """剩餘次數只能讀指定位置；別處的 0/3（例如其他任務進度）不可當成次數用完."""
        from al_bot.game.tasks.daily_hard import read_hard_remaining
        from al_bot.game.tasks.meta_assist import read_meta_attempts

        self.assertEqual(read_hard_remaining([_box("0/3", 700, 300), _box("3/3", 116, 690)]), 3)
        self.assertIsNone(read_hard_remaining([_box("0/3", 700, 300)]))
        self.assertEqual(read_meta_attempts([_box("挑戰次數", 920, 34), _box("2/3", 1045, 36), _box("0/3", 300, 400)]), 2)
        self.assertIsNone(read_meta_attempts([_box("0/3", 300, 400)]))

    def test_research_queue_counts_only_finished_items(self) -> None:
        from al_bot.game.tasks.research import count_finished_queue_items

        titles = [_box(t, x, 339) for t, x in (("小型項目", 198), ("小型項目", 427), ("大型项目", 1110))]
        status = [_box("進行中", 235, 566), _box("等待進行", 452, 566), _box("等待進行", 1136, 565)]
        self.assertEqual(count_finished_queue_items(titles + status), 0)
        self.assertEqual(count_finished_queue_items(titles + status[1:]), 1)
        self.assertEqual(count_finished_queue_items([]), 0)

    def test_pvp_reads_attempts_and_power_rows(self) -> None:
        """實機演習頁文字：次數在右上角；戰力只能取主力+先鋒，不可混入等級/名次."""
        from al_bot.game.tasks.pvp import read_pvp_attempts, scan_pvp_opponents

        boxes = [
            _box("Lv.108", 280, 92), _box("1297", 254, 352), _box("主力：", 142, 272), _box("11065", 265, 274),
            _box("先鋒：", 143, 303), _box("13848", 264, 303),
            _box("9432", 513, 274), _box("11063", 510, 303), _box("1374", 499, 353),
            _box("14876", 754, 274), _box("1401", 739, 352),  # 第三位先鋒戰力沒讀到
            _box("2/10", 1185, 152), _box("702", 505, 504), _box("93485", 493, 594),
        ]
        self.assertEqual(read_pvp_attempts(boxes), 2)
        ops = scan_pvp_opponents(boxes)
        self.assertEqual([(o.slot, o.total_power) for o in ops], [(0, 24913), (1, 20495)])
        self.assertEqual(choose_pvp_opponent(ops, {"max_enemy_power": 30000, "opponent_strategy": "highest_rank"}).slot, 0)
        self.assertEqual(choose_pvp_opponent(ops, {"max_enemy_power": 30000}).slot, 1)

    def test_guild_logistics_reads_columns_and_never_submits_t3(self) -> None:
        """後勤卡是直欄；T3 部件（紫底）、看不出等級、次數為 0 時都不可提交."""
        from al_bot.game.tasks.daily_routine import (
            choose_guild_card, read_guild_cards, read_guild_submissions_left,
        )

        boxes = [
            _box("今日可完成：0次", 928, 392),
            _box("物資籌備", 511, 434), _box("材料籌備Ⅲ", 710, 434), _box("材料籌備", 909, 434),
            _box("提交", 512, 624), _box("提交", 710, 624), _box("提交", 909, 624), _box("已領取", 1156, 637),
        ]
        self.assertEqual(read_guild_submissions_left(boxes), 0)
        self.assertIsNone(read_guild_submissions_left(boxes[1:]))

        def paint(hsv2, hsv3):
            hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
            hsv[460:560, 670:750], hsv[460:560, 870:950] = hsv2, hsv3
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        prio = ["主砲強化部件T2", "物資", "通用強化部件T2"]
        black = ["心智魔方", "主砲強化部件T3"]
        purple, blue, murky = (124, 97, 171), (102, 145, 210), (114, 120, 180)

        cards = read_guild_cards(boxes, paint(purple, purple))
        self.assertEqual([(c.name[:2], c.tier, c.cx) for c in cards], [("物資", None, 512), ("材料", 3, 710), ("材料", 3, 909)])
        self.assertEqual(choose_guild_card(cards, prio, black).cx, 512)
        # 藍色 T2 比物資優先；但標題寫 Ⅲ 卻是藍底 -> 矛盾，不採用
        cards = read_guild_cards(boxes, paint(blue, blue))
        self.assertIsNone(cards[1].tier)
        self.assertEqual(choose_guild_card(cards, prio, black).cx, 909)
        # 看不出等級、清單外的項目都不交
        cards = read_guild_cards(boxes, paint(murky, murky))
        self.assertIsNone(choose_guild_card(cards, ["主砲強化部件T2"], black))

    def test_group_commission_cards_keeps_running_status_and_oil_range(self) -> None:
        """實測委託卡片高度 ~140px，必須把 Lv.50 標題與下方『進行中』合為同一張卡片."""
        boxes = [
            OCRBox("Lv.50", "lv50", 0.99, 180, 95, 225, 118),
            OCRBox("高階科研任務", "高阶科研任务", 0.99, 440, 125, 580, 155),
            OCRBox("進行中", "进行中", 0.99, 360, 175, 430, 200),
            OCRBox("Lv.15", "lv15", 0.99, 180, 235, 225, 258),
            OCRBox("日常資源開發IV", "日常资源开发iv", 0.99, 440, 270, 580, 298),
            OCRBox("OIL 02:00:00 360 120~200", "oil 02:00:00 360 120~200", 0.99, 440, 315, 760, 342),
            OCRBox("Lv.40", "lv40", 0.99, 180, 375, 225, 398),
            OCRBox("日常資源開發VI", "日常资源开发vi", 0.99, 440, 410, 580, 438),
            OCRBox("OIL 02:00:00 360 140~220", "oil 02:00:00 360 140~220", 0.99, 440, 455, 760, 482),
        ]
        cards = group_commission_cards(boxes)
        self.assertEqual(len(cards), 3)
        c0_txt = " ".join(b.text for b in cards[0][0])
        self.assertIn("高階科研任務", c0_txt)
        self.assertIn("進行中", c0_txt)
        s_iv, _ = score_commission_card(" ".join(b.text for b in cards[1][0]), is_urgent=False, rules={"normal_priority": "oil"})
        s_vi, _ = score_commission_card(" ".join(b.text for b in cards[2][0]), is_urgent=False, rules={"normal_priority": "oil"})
        self.assertGreater(s_vi, s_iv)

    def test_adb_coordinate_scaling(self) -> None:
        ld = LDPlayerController(r"C:\LDPlayer\LDPlayer14")
        dev = ADBDevice(ld, instance_index=0)
        dev.screen_width = 1920
        dev.screen_height = 1080
        self.assertEqual(dev.scale_point(640, 360), (960, 540))
        self.assertEqual(dev.scale_point(1280, 720), (1919, 1079))

    def test_config_deep_merge_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            mgr = ConfigManager(cfg_path)
            self.assertTrue(cfg_path.exists())
            mgr.update({"opsi": {"safe_zone_corrosion": 3}, "daily_hard": {"target_stage": "13-4"}})
            mgr2 = ConfigManager(cfg_path)
            self.assertEqual(mgr2.get("opsi", "safe_zone_corrosion"), 3)
            self.assertEqual(mgr2.get("daily_hard", "target_stage"), "13-4")
            self.assertIn("rainbow_project", mgr2.get("research", "priority_order"))

    def test_template_crop_and_match_chinese_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="碧藍測試_") as tmp:
            vision = ScreenVision(templates_dir=Path(tmp))
            rng = np.random.default_rng(42)
            canvas = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
            saved = vision.save_template_crop(canvas, "test_btn", 300, 200, 380, 250)
            self.assertTrue(saved.exists())
            matched = vision.match_template(canvas, "test_btn", threshold=0.95)
            self.assertIsNotNone(matched)
            assert matched is not None
            self.assertEqual((matched.cx, matched.cy), (340, 225))

    def test_windows_schedule_is_shown_from_task_xml(self) -> None:
        """使用者開了 Windows 排程，控制台卻只看內建排程而顯示「已停用」."""
        from al_bot.engine.windows_tasks import next_run, parse_task_xml

        xml = (
            '<?xml version="1.0" encoding="UTF-16"?>\n<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
            "<Settings>{off}<WakeToRun>true</WakeToRun></Settings><Triggers>"
            "<CalendarTrigger><StartBoundary>2026-12-24T12:00:00+08:00</StartBoundary><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>"
            "<CalendarTrigger><StartBoundary>2026-12-24T08:00:00+08:00</StartBoundary><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>"
            "</Triggers><Actions><Exec><Command>x.exe</Command><Arguments>--run daily_routine research</Arguments></Exec></Actions></Task>"
        )
        on = parse_task_xml("AzurLaneAutoDaily", xml.format(off=""))
        self.assertEqual(
            on,
            {"name": "AzurLaneAutoDaily", "enabled": True, "times": ["08:00", "12:00"],
             "tasks": ["每日例行收菜", "軍部科研室"], "task_ids": ["daily_routine", "research"], "wake": True, "sleep": False},
        )
        off = parse_task_xml("x", xml.format(off="<Enabled>false</Enabled>"))
        self.assertFalse(off["enabled"])
        self.assertEqual(next_run([on, off], datetime(2026, 12, 24, 9, 0)), "2026-12-24 12:00")
        self.assertEqual(next_run([on], datetime(2026, 12, 24, 23, 0)), "2026-12-25 08:00")
        self.assertIsNone(next_run([off], datetime(2026, 12, 24, 9, 0)))
        self.assertIsNone(parse_task_xml("x", "錯誤: 找不到檔案"))

    def test_schedule_from_console_is_checked_before_touching_windows(self) -> None:
        from al_bot.engine import windows_tasks as wt

        day = {"name": "AzurLaneAutoDaily", "enabled": True, "times": ["12:00", "8:00"], "tasks": ["research", "daily_routine"], "wake": True}
        self.assertEqual(
            wt.check_schedule(day),
            {"name": "AzurLaneAutoDaily", "enabled": True, "times": ["08:00", "12:00"],
             "tasks": ["daily_routine", "research"], "wake": True, "sleep": False},
        )
        self.assertEqual(wt.check_schedule(day, ["research"])["tasks"], ["research", "daily_routine"])
        every = {**day, "tasks": list(wt.DEFAULT_TASK_ORDER)}
        self.assertEqual(wt.check_schedule(every)["tasks"], ["all"])
        bad = ({"times": ["25:00"]}, {"times": ["08:00 & calc"]}, {"times": []}, {"tasks": ["x; calc"]}, {"name": "別人的排程"})
        with patch.object(wt.subprocess, "run") as run:
            for change in bad:
                with self.assertRaises(ValueError):
                    wt.apply_schedules([day, {**day, **change}])
            run.assert_not_called()

        night = {"name": "AzurLaneAutoNight", "enabled": False, "times": ["22:00"], "tasks": [], "wake": False}
        done = SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(wt.sys, "platform", "win32"), patch.object(
            wt, "read_windows_tasks", return_value=[{"name": "AzurLaneAutoNight"}]
        ), patch.object(wt.subprocess, "run", return_value=done) as run:
            wt.apply_schedules([{**day, "sleep": True}, night])
        register, disable = (c.args[0] for c in run.call_args_list)
        self.assertEqual(
            register[-8:],
            ["-Times", "08:00,12:00", "-Tasks", "daily_routine research", "-TaskName", "AzurLaneAutoDaily", "-Wake", "-SleepAfter"],
        )
        self.assertEqual(disable, ["schtasks", "/change", "/tn", "AzurLaneAutoNight", "/disable"])

    def test_sleep_after_run_only_when_nobody_needs_the_computer(self) -> None:
        from al_bot.engine import auto_sleep

        def run(ticks, *, busy=False, others=(), cancel=False):
            closed: list[bool] = []
            runner = SimpleNamespace(
                was_busy=busy, other_running_emulators=lambda: list(others), close_emulator_if_started=lambda: closed.append(True)
            )
            left = list(ticks)
            with patch.object(auto_sleep, "last_input_tick", lambda: left.pop(0)), patch.object(
                auto_sleep, "ask_to_cancel", lambda: cancel
            ), patch.object(auto_sleep, "suspend", return_value=True) as suspend:
                slept = auto_sleep.sleep_when_unattended(runner, 5)
            self.assertEqual((suspend.called, bool(closed)), (slept, slept))
            return slept

        self.assertTrue(run([5, 5]))
        self.assertFalse(run([9]))  # 執行期間動過滑鼠
        self.assertFalse(run([5, 9]))  # 倒數時動了滑鼠
        self.assertFalse(run([5, 5], cancel=True))
        self.assertFalse(run([5, 5], others=["LDPlayer-2"]))
        self.assertFalse(run([5, 5], busy=True))
        self.assertFalse(auto_sleep.sleep_when_unattended(SimpleNamespace(), None))

    def test_log_rotation_survives_another_process_holding_the_file(self) -> None:
        """控制台開著時，排程跑過半夜 12 點，之後的日誌全部寫不進檔案."""
        import logging
        from logging.handlers import TimedRotatingFileHandler

        from al_bot.logger import rotate_log

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "al_bot.log"
            handler = TimedRotatingFileHandler(str(path), when="midnight", backupCount=14, encoding="utf-8")
            handler.rotator = rotate_log
            other = path.open("a", encoding="utf-8")
            try:
                handler.emit(logging.makeLogRecord({"msg": "昨天"}))
                handler.rolloverAt = int(time.time())
                handler.emit(logging.makeLogRecord({"msg": "今天"}))
                other.write("控制台\n")
                other.flush()
                self.assertEqual(path.read_text(encoding="utf-8").split(), ["今天", "控制台"])
                old = [p for p in Path(tmp).iterdir() if p != path]
                self.assertEqual([p.read_text(encoding="utf-8").strip() for p in old], ["昨天"])
            finally:
                other.close()
                handler.close()

    def test_web_server_api_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(Path(tmp) / "config.yaml")
            runner = BotRunner(mgr)
            server = start_web_server(mgr, runner, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("進階自訂規則", html)

                with urlopen(f"http://127.0.0.1:{port}/api/config") as resp:
                    cfg = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("research", cfg)
                    self.assertIn("meta_assist", cfg)
                    self.assertIn("event_shop", cfg)
                    self.assertIn("_meta", cfg)
                    self.assertIn("主砲強化部件T3", cfg["_meta"]["guild_items"])
                    self.assertIn("食物", cfg["_meta"]["guild_items"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
