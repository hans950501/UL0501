"""設定檔管理模組：載入、合併預設值、驗證與儲存 YAML 設定."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any

import yaml


def _project_root() -> Path:
    """使用者資料（設定、日誌、範本）的根目錄.

    原始碼執行時是倉庫根目錄；PyInstaller 打包後是 exe 所在資料夾，
    這樣設定與日誌會留在 exe 旁邊，而不是寫進唯讀的 _internal 資料夾。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _project_root()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"
LOGS_DIR = PROJECT_ROOT / "logs"

# 軍部研究室可拖曳排序之標準項目 ID 與顯示名稱
RESEARCH_TYPES: list[dict[str, str]] = [
    {"id": "rainbow_project", "label": "彩色科研項目（UL / 彩底 / 0.5h 彩）"},
    {"id": "ur_ship", "label": "彩船研究（決戰方案 DR 定向 / 彩船）"},
    {"id": "ssr_ship", "label": "金船研究（最高方案 PR 定向 / 金船）"},
    {"id": "free_coin", "label": "不耗素材可拿金幣 / 免費基礎研究"},
    {"id": "equipment_project", "label": "裝備圖紙研究（裝備研發 / Q 系列）"},
    {"id": "coin_project", "label": "一般消耗物資研究（物資類）"},
    {"id": "cube_project", "label": "消耗心智魔方研究（H 系列）"},
]

# 大世界港口商店可自訂掃貨之標準項目（專為裝備強化 +13 與裝備研發設計）
OPSI_SHOP_ITEMS: list[dict[str, str]] = [
    {"id": "ur_design_plan", "label": "🌈 彩裝備設計圖（UR / 特種裝備設計圖）"},
    {"id": "t4_general", "label": "🔧 T4 通用強化部件（+13 金通用菜）"},
    {"id": "t4_aircraft", "label": "✈️ T4 艦載機強化部件（+13 金飛機菜）"},
    {"id": "t4_main_gun", "label": "💥 T4 主砲強化部件（+13 金主砲菜）"},
    {"id": "t4_torpedo", "label": "🚀 T4 魚雷強化部件（+13 金魚雷菜）"},
    {"id": "t4_aa_gun", "label": "🛡️ T4 防空砲強化部件（+13 金防空菜）"},
    {"id": "gear_lab_gold_mat", "label": "🥇 金色裝備研發素材（電子元件/合金/炸藥/耐壓殼等）"},
    {"id": "abyssal_logger", "label": "👹 塞壬深淵座標記錄儀（打王刷大量研發素材/金菜）"},
    {"id": "obscure_logger", "label": "🗺️ 塞壬隱秘座標記錄儀（清隱秘海域刷素材）"},
    {"id": "ssr_design_plan", "label": "📐 金裝備設計圖（SSR 裝備研發設計圖）"},
    {"id": "gear_lab_purple_mat", "label": "🟣 紫色裝備研發素材（基礎電子元件/特種鋼等）"},
    {"id": "ap_box", "label": "⚡ 行動力儲備箱（EN 補給箱，刷更多素材圖）"},
    {"id": "tuning_sample", "label": "📊 適性樣本（拉高攻擊/耐久/恢復適性）"},
    {"id": "t3_parts", "label": "🔩 T3 紫色強化部件（+10 裝備強化紫菜）"},
    {"id": "ssr_cat_box", "label": "🐱 SSR 指揮喵金箱"},
    {"id": "meta_crystal", "label": "🔥 META 強化結晶 / 信標素材"},
    {"id": "repair_kit", "label": "🩹 大世界維修箱（通常不需購買）"},
    {"id": "coin_clear_all", "label": "🧹 其他低價黃幣清倉雜物（防有限池卡格子）"},
]

# 系統推薦（老萌新裝備強化 & 裝備研發專精預設清單）
OPSI_SHOP_RECOMMENDED_ENABLED: list[str] = [
    "ur_design_plan",
    "t4_general",
    "t4_aircraft",
    "t4_main_gun",
    "t4_torpedo",
    "t4_aa_gun",
    "gear_lab_gold_mat",
    "abyssal_logger",
    "obscure_logger",
    "ssr_design_plan",
    "gear_lab_purple_mat",
    "ap_box",
    "tuning_sample",
    "t3_parts",
]

DEFAULT_OPSI_SHOP_ORDER: list[str] = [item["id"] for item in OPSI_SHOP_ITEMS]

# 任務完成順序（預設以具時效性／冷卻計時的任務優先，玩家可於 Web UI 自由拖曳調整）
TASK_ORDER_ITEMS: list[dict[str, str]] = [
    {"id": "daily_routine", "label": "每日例行收菜", "desc": "委託 / 戰術學院 / 後宅 / 大艦隊 / 任務 / 郵件"},
    {"id": "research", "label": "軍部科研室", "desc": "領取完成項目並啟動新研發"},
    {"id": "event_shop", "label": "普通補給商店（軍火）", "desc": "刷新物資與外觀裝備箱"},
    {"id": "opsi_shop", "label": "大世界四港掃貨", "desc": "藍港補給商店裝備研發素材"},
    {"id": "daily_raids", "label": "每日挑戰副本", "desc": "快速挑戰一鍵掃蕩"},
    {"id": "daily_hard", "label": "每日困難關卡", "desc": "主線困難連續作戰"},
    {"id": "pvp", "label": "每日演習", "desc": "依戰力挑選對手"},
    {"id": "meta_assist", "label": "世界頻道 META", "desc": "餘燼信標支援"},
    {"id": "opsi", "label": "大型作戰（大世界）", "desc": "長時段自律清圖與海域掃蕩"},
]

DEFAULT_TASK_ORDER: list[str] = [item["id"] for item in TASK_ORDER_ITEMS]

# 大艦隊後勤細分提交項目清單（所有部件依部位與 T3/T2/T1 拆開，食物統一為一項）
GUILD_LOGISTICS_ITEMS: list[str] = [
    "物資",
    "食物",
    "石油",
    "心智魔方",
    "通用強化部件T1",
    "主砲強化部件T1",
    "魚雷強化部件T1",
    "防空砲強化部件T1",
    "艦載機強化部件T1",
    "通用強化部件T2",
    "主砲強化部件T2",
    "魚雷強化部件T2",
    "防空砲強化部件T2",
    "艦載機強化部件T2",
    "通用強化部件T3",
    "主砲強化部件T3",
    "魚雷強化部件T3",
    "防空砲強化部件T3",
    "艦載機強化部件T3",
    "驅逐改造圖紙T1",
    "巡洋改造圖紙T1",
    "戰列改造圖紙T1",
    "航母改造圖紙T1",
    "驅逐改造圖紙T2",
    "巡洋改造圖紙T2",
    "戰列改造圖紙T2",
    "航母改造圖紙T2",
    "科技箱T1",
    "科技箱T2",
    "科技箱T3",
]

DEFAULT_GUILD_BLACKLIST: list[str] = [
    "石油",
    "心智魔方",
    "通用強化部件T3",
    "主砲強化部件T3",
    "魚雷強化部件T3",
    "防空砲強化部件T3",
    "艦載機強化部件T3",
    "科技箱T3",
]

DEFAULT_GUILD_PRIORITY: list[str] = [
    item for item in GUILD_LOGISTICS_ITEMS if item not in DEFAULT_GUILD_BLACKLIST
]

DEFAULT_CONFIG: dict[str, Any] = {
    "emulator": {
        "ldplayer_dir": r"C:\LDPlayer\LDPlayer14",
        "instance_index": 0,
        "adb_serial": "",
        "auto_launch": True,
        "auto_close_after_run": False,
        "boot_timeout_sec": 120,
        "package_name": "com.hkmanjuu.azurlane.gp",
        "auto_start_game": True,
    },
    "runtime": {
        "action_delay_min": 0.45,
        "action_delay_max": 0.95,
        "click_jitter_px": 5,
        "screenshot_interval_sec": 1.2,
        "ocr_confidence": 0.55,
        "template_threshold": 0.80,
        "save_error_screenshots": True,
        "stop_on_dock_full": True,
        "low_cpu_sleep_sec": 1.5,
    },
    "schedule": {
        "enabled": True,
        "daily_times": ["00:20", "12:30", "20:00"],
        "run_daily_raids": True,
        "run_daily_routine": True,
        "run_daily_hard": True,
        "run_research": True,
        "run_pvp": True,
        "run_meta_assist": True,
        "run_event_shop": True,  # 普通補給商店（軍火/外觀裝備箱）
        "run_opsi_shop": True,  # 大世界四港自動掃貨（裝備強化/研發素材）
        "run_opsi": True,
        "opsi_times": ["00:20", "20:00"],
        "task_order": copy.deepcopy(DEFAULT_TASK_ORDER),
    },
    "daily_raids": {
        "enabled": True,
        "use_quick_battle": True,
        "targets": {
            "tactical_training": True,
            "escort_mission": True,
            "maritime_attack": True,
            "fierce_assault": True,
            "supply_line_disruption": True,
        },
        "max_attempts_per_raid": 3,
    },
    "daily_hard": {
        "enabled": True,
        "target_stage": "12-4",
        "max_runs": 3,
        "use_clearing_mode": True,
    },
    "daily_routine": {
        "enabled": True,
        "academy_collect": True,  # 母港快捷抽屜自動領取：海軍食堂（石油）/ 合作社（物資）/ 大講堂（經驗書）
        "commission": True,
        "commission_rules": {
            "always_pick_keywords": ["高階科研", "高階", "魔方", "鑽石"],
            "major_use_last_fleet": True,
            "major_swap_max_level": 125,
            "urgent_furniture_coin_min": 12,
            "normal_priority": "oil",
        },
        "tactical_class": True,
        "tactical_rules": {
            "ur_use_rainbow_book": True,
            "non_ur_forbid_rainbow": True,
            "prefer_bonus_book": True,
            "fallback_purple_bonus_before_plain_gold": True,
            "auto_pick_next_ship": True,
        },
        "dorm": True,
        "dorm_food_clicks": 5,
        # 預設僅列非鑽石後宅食物（皇家料理/滿漢全席庫存為 0 時會問是否花鑽石，故預設排除）
        "dorm_food_priority": ["海軍咖哩", "氧氣可樂", "魚雷天婦羅", "西瓜"],
        "guild": True,
        "guild_rules": {
            "submit_priority": copy.deepcopy(DEFAULT_GUILD_PRIORITY),
            "submit_blacklist": copy.deepcopy(DEFAULT_GUILD_BLACKLIST),
            "do_guild_operation": True,
        },
        "missions": True,
        "mail": True,
    },
    "research": {
        "enabled": True,
        # 拖曳排序優先順序（越前面越優先）
        "priority_order": [
            "rainbow_project",
            "ur_ship",
            "free_coin",
            "ssr_ship",
            "equipment_project",
            "coin_project",
            "cube_project",
        ],
        # 不希望執行的類型（例如預設排除消耗魔方）
        "disabled_types": ["cube_project"],
        "ur_ship_keywords": [
            "腓特烈", "吾妻", "德雷克", "埃吉爾", "白龍", "普利茅斯", "布雷斯特",
            "奇爾沙治", "興登堡", "那不勒斯", "納希莫夫", "決戰方案", "海上傳奇", "DR",
        ],
        "ssr_ship_keywords": [
            "定向", "最高方案", "PR", "君主", "路易", "羅恩", "伊吹", "出雲", "海王星",
            "西雅圖", "喬治亞", "北風", "加斯科涅", "柴郡", "美因茨", "奧丁", "香檳",
            "安克雷奇", "奧古斯特", "馬可波羅", "哈爾濱", "契卡洛夫", "魯普雷希特",
            "四萬十", "菲利克斯", "弗蘭德爾", "大山", "哈爾福德", "巴亞爾",
        ],
        "use_free_refresh": True,
    },
    "pvp": {
        "enabled": True,
        "reserve_attempts": 0,
        "opponent_strategy": "lowest_power",
        "max_enemy_power": 30000,
        "allow_refresh_opponents": True,
        "max_refreshes": 3,
    },
    "meta_assist": {
        "enabled": True,
        "max_assists_per_run": 3,
        # 預設 15 等自動秒選（前端隱藏，不設最低等級以免初期 Lv.1/3/5 漏打）
        "instant_pick_level": 15,
        "wait_window_sec": 20,
        "refresh_interval_sec": 3.0,
        "also_clear_own_beacon": False,
    },
    "event_shop": {
        # 普通補給商店（軍火商店 / 明石商店）：部分活動期間會刷新外觀裝備箱
        "enabled": True,
        "buy_appearance_box": False,  # 普通補給商店（軍火）出現外觀裝備箱/外觀科技箱時是否購買
        "buy_keywords": ["心智魔方", "教科書", "心智單元"],
        "appearance_box_keywords": ["外觀裝備箱", "外觀科技箱", "外觀箱", "裝備外觀箱"],
        "avoid_gem_items": True,  # 絕對不購買需要消耗紅尖尖（鑽石）的商品
        "max_purchases": 10,
    },
    "dock_cleanup": {
        # 船塢滿載時的執行方案："auto_clean"（先強化再退役並自動續刷）| "stop"（安全中止）
        "mode": "auto_clean",
        "max_cleanups_per_run": 3,  # 單次代打批次最多觸發自動整理幾次（防死循環）
        "enhance_common_first": True,  # 優先將白色（普通 N）艦船進船塢篩選「可強化」強化掉
        "max_enhance_ships": 5,  # 若第 1 艘強化達上限仍有白色船，最多連續切換幾艘接力強化
        "retire_after_enhance": True,  # 強化後將其餘不符合保留條件的多餘艦船退役
        "max_retire_batches": 3,  # 單次整理最多執行幾批退役
        # 不退役安全保護條件（命中任一條件絕不退役！）
        "keep_rules": {
            "keep_locked": True,  # 已鎖定的艦船不退役（強烈建議遊戲內開啟『初次獲得自動鎖定』）
            "keep_bulin_ur": True,  # 彩布里（特裝型布里MKIII）不退役
            "keep_bulin_ssr": True,  # 金布里（試作型布里MKII）不退役
            "keep_bulin_sr": True,  # 紫布里（泛用型布里）不退役
            "keep_rarity_ur": True,  # 彩色（UR / 海上傳奇 / 決戰方案）不退役
            "keep_rarity_ssr": True,  # 金色（SSR / 超稀有）不退役
            "keep_rarity_sr": False,  # 紫色（SR / 精銳）不退役
            "keep_rarity_r": False,  # 藍色（R / 稀有）不退役
            "keep_meta": True,  # META 艦船不退役
            "keep_level_min": 2,  # 等級 >= 此值（預設 Lv.2 以上，僅退 Lv.1 新撈重複船）不退役
            "keep_keywords": [],  # 自訂額外保護船名關鍵字（逗號分隔）
        },
    },
    "opsi_shop": {
        "enabled": True,
        "visit_all_four_ports": True,  # 自動巡航四大藍港（紐約港/利物浦/直布羅陀/聖彼得堡）掃貨
        "priority_order": copy.deepcopy(DEFAULT_OPSI_SHOP_ORDER),
        "enabled_items": copy.deepcopy(OPSI_SHOP_RECOMMENDED_ENABLED),
        "custom_buy_keywords": [],  # 玩家可額外自訂想買的特定裝備研發材料名稱
        "max_purchases_per_port": 16,
    },
    "opsi": {
        "enabled": True,
        "max_runtime_minutes": 45,
        "fleet_index": 1,
        "auto_use_ap_box": True,
        "ap_box_min_reserve": 0,
        "auto_use_tuning_items": True,  # 自動從儲物艙使用適性樣本/資訊記錄儀（提升適性以穩刷高侵蝕）
        "port_missions": True,  # 情報每日任務（接取/領取/前往）＋ 港口商店優先搶購裝備研發素材與金菜
        "clear_obscure_zones": True,  # 儲物艙清理隱秘海域（裝備研發素材/金菜）
        "clear_abyssal_zones": True,  # 儲物艙清理深淵海域（高價值裝備研發素材/彩設計圖）
        "clear_stronghold": True,  # 清理塞壬要塞（透過情報「前往」或總覽紅漩渦定位）
        "use_strategic_search": True,  # 優先使用遊戲內建「計劃作戰」自動連續清圖與貓點打撈裝備研發素材
        "farm_safe_zone": True,
        "safe_zone_corrosion": 5,
        "safe_zone_max_loops": 10,
        "auto_repair_at_port": True,
    },
    "web": {
        "host": "127.0.0.1",
        "port": 8765,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


class ConfigManager:
    """線程安全的設定管理類別."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_CONFIG_PATH
        self.data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.load()

    def load(self) -> dict[str, Any]:
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                self.data = _deep_merge(DEFAULT_CONFIG, loaded)
        else:
            self.save()
        return self.data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 每次儲存前自動備份使用者設定至 config/backups/（保留最近 10 份，避免意外覆蓋遺失）
        if self.path.exists():
            try:
                from datetime import datetime
                import shutil

                backup_dir = self.path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_file = backup_dir / f"{self.path.stem}_{ts}.yaml"
                if not backup_file.exists():
                    shutil.copy2(self.path, backup_file)
                # 僅保留最新 10 份備份
                backups = sorted(backup_dir.glob(f"{self.path.stem}_*.yaml"))
                for old in backups[:-10]:
                    old.unlink(missing_ok=True)
            except Exception:
                pass
        with self.path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.data,
                f,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        self.data = _deep_merge(self.data, patch)
        self.save()
        return self.data

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.data
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur
