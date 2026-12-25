"""每日例行任務模組（強化自訂規則版）：
- 軍事委託：高階科研必刷、沿用上次隊伍且滿 125 等自動換人、限時家具幣 12+ 優先、其他以石油最多優先
- 戰術學院：彩船用彩書、金以下禁彩書、優先有加成（金加成用完改紫加成不耗無加成金書）、練好自動換下一艘船
- 後宅：自訂優先餵食道具順序（海軍咖哩/氧氣可樂等）與收愛心
- 大艦隊：後勤提交白名單優先與黑名單禁交 + 艦隊作戰
- 任務與郵件：一鍵領獎與紅點領郵件
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

import cv2
import numpy as np

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.screen import Screen, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import normalize_text, text_matches

logger = get_logger("task.daily_routine")


# =====================================================================
# 純邏輯決策函式（便於獨立單元測試與高度可預測行為）
# =====================================================================
@dataclass(frozen=True)
class BookCandidate:
    """戰術學院單本教科書候選資料."""

    tier: str  # "rainbow" | "gold" | "purple" | "blue"
    has_bonus: bool
    cx: int
    cy: int
    label: str = ""
    count: int = 1


# 後宅食物名稱 -> 實測底部標籤文字與圖示中央座標（1280x720，避開右上角黃色 + 補買鈕）
DORM_FOOD_SLOTS: dict[str, tuple[str, tuple[int, int]]] = {
    "氧氣可樂": ("食物1000", (438, 445)),
    "冷卻水": ("食物2000", (563, 445)),
    "魚雷天婦羅": ("食物3000", (688, 445)),
    "海軍咖哩": ("食物5000", (813, 445)),
    "皇家料理": ("食物10000", (937, 445)),
    "滿漢全席": ("食物20000", (1062, 445)),
}


def resolve_dorm_food_slot(
    food_name: str,
    boxes: list[Any],
    ocr,
    image,
) -> tuple[int, int] | None:
    """依食物名稱優先比對實測標籤（食物1000..20000），回傳圖示中央安全點擊座標."""
    mapping = DORM_FOOD_SLOTS.get(food_name)
    if mapping is not None:
        label_text, fallback_xy = mapping
        # 嚴格比對完整數字結尾，避免「食物1000」誤中「食物10000」
        for b in boxes:
            if b.text.replace(" ", "") == label_text and 470 <= b.cy <= 545:
                return (b.cx, max(400, b.cy - 65))
        if ocr.find_first(image, "食物1000", boxes=boxes) is not None or ocr.find_first(
            image, "食物5000", boxes=boxes
        ) is not None:
            return fallback_xy
    hit = ocr.find_first(image, food_name, boxes=boxes)
    if hit is not None:
        return (hit.cx, max(380, hit.cy - 65))
    return None


def extract_level_from_text(text: str) -> int | None:
    """從文字（如 Lv.125 / LV125 / 125級）中解析艦船等級."""
    m = re.search(r"(?:lv\.?\s*|等級\s*)(\d{1,3})", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"(\d{2,3})\s*[級级]", text)
    if m2:
        return int(m2.group(1))
    return None


def group_commission_cards(boxes: list[Any]) -> list[tuple[list[Any], int]]:
    """
    依實測委託卡片標題（Lv. / MISSION）將 OCR 文字框穩定分組為單張卡片（高度約 138px），
    避免舊版 65px 距離把「高階科研任務」與下方的「進行中 07:50:45」拆成兩列！
    回傳 [(card_boxes, center_y), ...]。
    """
    anchors_raw = sorted(
        (
            b.y1
            for b in boxes
            if (re.search(r"lv\.?\s*\d+", b.text, flags=re.IGNORECASE) or "MISSION" in b.text.upper())
            and 85 <= b.y1 < 610
        )
    )
    anchors: list[int] = []
    for y in anchors_raw:
        if not anchors or abs(y - anchors[-1]) > 45:
            anchors.append(y)

    if not anchors:
        # 備援：以固定卡片列高 135px 切分
        rows: list[list[Any]] = []
        for b in sorted(boxes, key=lambda x: (x.cy, x.cx)):
            if not rows or abs(b.cy - rows[-1][0].cy) > 115:
                rows.append([b])
            else:
                rows[-1].append(b)
        return [(r, int(sum(b.cy for b in r) / len(r))) for r in rows]

    cards: list[tuple[list[Any], int]] = []
    for i, ay in enumerate(anchors):
        y_top = ay - 18
        y_bot = (anchors[i + 1] - 18) if (i + 1 < len(anchors)) else min(675, ay + 128)
        card_boxes = [b for b in boxes if y_top <= b.cy < y_bot]
        if card_boxes:
            cards.append((card_boxes, min(635, ay + 58)))
    return cards


def score_commission_card(
    card_text: str,
    *,
    is_urgent: bool,
    rules: dict[str, Any],
) -> tuple[int, bool]:
    """
    對軍事委託卡片進行評分，回傳 (score, is_major_research)。
    優先級：
    1. 必選關鍵字（如高階科研、魔方、鑽石）：+10000
    2. 限時委託且含大量家具幣（>= urgent_furniture_coin_min，預設 12）：+5000 + 數量*10
    3. 一般優先序（預設 oil 石油最多優先，其次可設 coin / cube / short）
    """
    norm = normalize_text(card_text)
    if not norm:
        return 0, False

    always_kws = rules.get("always_pick_keywords", ["高階科研", "高階", "魔方", "鑽石"]) or []
    is_major = text_matches(card_text, ("高階科研", "高階", "自主訓練", "夜間委託"))
    if text_matches(card_text, always_kws):
        return 10000 + (500 if is_major else 0), is_major

    # 限時委託大量家具幣優先（例如家具幣 12+）
    furn_min = int(rules.get("urgent_furniture_coin_min", 12))
    if is_urgent and text_matches(card_text, KW["commission_furniture"]):
        nums = [int(n) for n in re.findall(r"\d+", card_text)]
        # 過濾掉像是時間 02:00 的小數或超大異常數字，取合理家具幣數量
        coin_candidates = [n for n in nums if furn_min <= n <= 500]
        if coin_candidates:
            best_furn = max(coin_candidates)
            return 5000 + best_furn * 10, False

    # 一般排序條件
    priority = str(rules.get("normal_priority", "oil")).lower()
    nums = [int(n) for n in re.findall(r"\d+", card_text)]
    max_num = max([n for n in nums if n <= 5000], default=0)

    if priority == "oil":
        if text_matches(card_text, ("石油", "燃料", "油田", "油", "OIL")):
            # 優先取範圍獎勵上限（如 140~220 -> 220），避免 EXP 360 壓過石油差異導致平手
            rng_nums = [int(m.group(2)) for m in re.finditer(r"(\d{2,4})\s*[~～\-]\s*(\d{2,4})", card_text)]
            oil_score = max(rng_nums) if rng_nums else max_num
            return 1000 + oil_score, is_major
        return 100 + min(max_num, 50), is_major

    if priority == "coin":
        if text_matches(card_text, ("物資", "金幣", "商船", "護航")):
            return 1000 + max_num, is_major
        return 100 + min(max_num, 50), is_major

    if priority == "cube":
        if text_matches(card_text, ("魔方", "心智")):
            return 1500 + max_num, is_major
        return 100, is_major

    if priority == "short":
        # 偵測形如 01:00 / 02:00 / 1小時 的短時委託
        m_hr = re.search(r"0?(\d)\s*[:：時小時]", card_text)
        hrs = int(m_hr.group(1)) if m_hr else 8
        return max(100, 1000 - hrs * 100), is_major

    return 100, is_major


def read_book_tier(image: np.ndarray, cx: int, cy: int) -> str | None:
    """依書框左右兩側的底色判斷教科書等級；空格或看不清楚時回傳 None.

    某種書用完後，後面的書會往前遞補，所以不能用位置推等級。
    """
    hues = []
    # 書本是斜的：左上與右側中段露出底色
    for x, y in ((cx - 43, cy - 20), (cx + 44, cy + 2)):
        patch = image[y - 12 : y + 12, x - 3 : x + 3]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        vivid = hsv[(hsv[:, 1] > 40) & (hsv[:, 2] > 90)]
        if len(vivid) < len(hsv) // 2:
            return None
        hues.append(float(np.median(vivid[:, 0])))
    left, right = hues
    if abs(left - right) > 25:
        return "rainbow"  # 彩書左青右粉，其他等級兩側同色
    hue = (left + right) / 2
    if 12 <= hue <= 36:
        return "gold"
    if 116 <= hue <= 150:
        return "purple"
    return "blue" if 90 <= hue < 116 else None


def build_tactical_grid_candidates(boxes: list[Any], image: np.ndarray | None = None) -> list[BookCandidate]:
    """
    依台服戰術學院實測 2x6 教科書網格（1280x720）建立候選清單：
    - 上排（cy=342）：T4 彩書（欄 0..2） / T3 金書（欄 3..5）
    - 下排（cy=458）：T2 紫書（欄 0..2） / T1 藍書（欄 3..5）
    有給 image 時以書框顏色為準（位置會因某種書用完而遞補），空格不列入。
    搭配 OCR 讀到的 EXP200% / EXP150% 加成標籤與右下角數量判斷（僅明確讀到 "0" 視為無庫存）。
    """
    cols = (261, 409, 556, 703, 850, 997)
    rows = (342, 458)
    bonus_boxes = [
        b for b in boxes
        if text_matches(b.text, KW["tactical_bonus"]) and 280 <= b.cy <= 465
    ]
    candidates: list[BookCandidate] = []
    for r_idx, ry in enumerate(rows):
        for c_idx, cx in enumerate(cols):
            if r_idx == 0:
                tier = "rainbow" if c_idx < 3 else "gold"
            else:
                tier = "purple" if c_idx < 3 else "blue"
            if image is not None:
                seen = read_book_tier(image, cx, ry)
                if seen is None:
                    continue
                tier = seen
            has_bonus = any(
                abs(bb.cx - cx) <= 68 and (ry - 68) <= bb.cy <= (ry - 18)
                for bb in bonus_boxes
            )
            count = 1
            for b in boxes:
                if (cx + 4) <= b.cx <= (cx + 58) and (ry + 16) <= b.cy <= (ry + 50):
                    cleaned = b.text.strip().replace(":", "")
                    if cleaned.isdigit():
                        count = int(cleaned)
                        break
            candidates.append(
                BookCandidate(
                    tier=tier,
                    has_bonus=has_bonus,
                    cx=cx,
                    cy=ry,
                    label=f"{tier}_r{r_idx}c{c_idx}",
                    count=count,
                )
            )
    return candidates


def choose_tactical_book(
    ship_rarity: str,
    books: list[BookCandidate],
    rules: dict[str, Any],
) -> BookCandidate | None:
    """
    依艦船稀有度與自訂規則挑選最佳戰術學院教科書：
    - 彩船（rainbow / UR）允許直接用彩色書（T4）
    - 金船（gold / SSR）及以下禁止用彩色書（non_ur_forbid_rainbow=True）
    - 優先選有同屬性 150% 加成的書；金色有加成用完時，優先降級為「紫色有加成」而不消耗「無加成金色書」
    """
    usable = [b for b in books if b.count > 0]
    if not usable:
        return None

    is_ur = ship_rarity == "rainbow"
    ur_allow_rainbow = bool(rules.get("ur_use_rainbow_book", True))
    non_ur_forbid_rainbow = bool(rules.get("non_ur_forbid_rainbow", True))
    prefer_bonus = bool(rules.get("prefer_bonus_book", True))
    purple_bonus_over_plain_gold = bool(rules.get("fallback_purple_bonus_before_plain_gold", True))

    if not is_ur and non_ur_forbid_rainbow:
        usable = [b for b in usable if b.tier != "rainbow"]
    elif is_ur and not ur_allow_rainbow:
        usable = [b for b in usable if b.tier != "rainbow"]

    if not usable:
        return None

    def rank_key(b: BookCandidate) -> int:
        # 數值越大越優先
        if is_ur and ur_allow_rainbow and b.tier == "rainbow":
            return 1000 if (b.has_bonus and prefer_bonus) else 950

        if prefer_bonus and purple_bonus_over_plain_gold:
            # 嚴格遵守：金加成 > 紫加成 > 藍加成 > 無加成金 > 無加成紫 > 無加成藍
            order = {
                ("gold", True): 800,
                ("purple", True): 700,
                ("blue", True): 500,
                ("gold", False): 400,
                ("purple", False): 300,
                ("blue", False): 200,
            }
            return order.get((b.tier, b.has_bonus), 0)

        tier_score = {"rainbow": 900, "gold": 600, "purple": 400, "blue": 200}.get(b.tier, 0)
        bonus_score = 50 if (b.has_bonus and prefer_bonus) else 0
        return tier_score + bonus_score

    return max(usable, key=rank_key)


# 細分大艦隊後勤項目的精準比對規則（部位 + 等級分開判定，食物統一合併為單一項目）
_GUILD_ITEM_PATTERNS: dict[str, tuple[tuple[str, ...], ...]] = {
    "物資": (("物資", "金幣"),),
    "石油": (("石油", "燃料"),),
    "心智魔方": (("心智魔方", "魔方"),),
    "食物": (("食物", "海軍咖哩", "魚雷天婦羅", "氧氣可樂", "皇家料理", "滿漢全席", "口糧", "西瓜"),),
    "通用強化部件T1": (("通用",), ("T1",)),
    "通用強化部件T2": (("通用",), ("T2",)),
    "通用強化部件T3": (("通用",), ("T3",)),
    "主砲強化部件T1": (("主砲", "主炮"), ("T1",)),
    "主砲強化部件T2": (("主砲", "主炮"), ("T2",)),
    "主砲強化部件T3": (("主砲", "主炮"), ("T3",)),
    "魚雷強化部件T1": (("魚雷",), ("T1",)),
    "魚雷強化部件T2": (("魚雷",), ("T2",)),
    "魚雷強化部件T3": (("魚雷",), ("T3",)),
    "防空砲強化部件T1": (("防空",), ("T1",)),
    "防空砲強化部件T2": (("防空",), ("T2",)),
    "防空砲強化部件T3": (("防空",), ("T3",)),
    "艦載機強化部件T1": (("艦載機", "艦載"), ("T1",)),
    "艦載機強化部件T2": (("艦載機", "艦載"), ("T2",)),
    "艦載機強化部件T3": (("艦載機", "艦載"), ("T3",)),
    "驅逐改造圖紙T1": (("驅逐",), ("T1",)),
    "驅逐改造圖紙T2": (("驅逐",), ("T2",)),
    "巡洋改造圖紙T1": (("巡洋",), ("T1",)),
    "巡洋改造圖紙T2": (("巡洋",), ("T2",)),
    "戰列改造圖紙T1": (("戰列",), ("T1",)),
    "戰列改造圖紙T2": (("戰列",), ("T2",)),
    "航母改造圖紙T1": (("航母",), ("T1",)),
    "航母改造圖紙T2": (("航母",), ("T2",)),
    "科技箱T1": (("科技箱", "裝備箱"), ("T1",)),
    "科技箱T2": (("科技箱", "裝備箱"), ("T2",)),
    "科技箱T3": (("科技箱", "裝備箱"), ("T3",)),
}


def guild_item_matches(item_text: str, rule_name: str) -> bool:
    """判斷大艦隊後勤捐獻說明文字是否符合細分項目名稱（例如 主砲強化部件T3 / 食物）."""
    groups = _GUILD_ITEM_PATTERNS.get(rule_name)
    if groups is not None:
        return all(text_matches(item_text, grp) for grp in groups)
    return text_matches(item_text, rule_name)


def score_guild_submission(
    item_text: str,
    priority_list: list[str],
    blacklist: list[str],
) -> int | None:
    """
    評估大艦隊後勤捐獻項目：
    - 命中黑名單（細分部位/等級，如 主砲強化部件T3、石油、心智魔方）回傳 None（絕對不提交）
    - 依白名單拖曳順序給予遞減權重（10000 - idx * 50），未列項目給予 0
    """
    for blk in blacklist or []:
        if blk and guild_item_matches(item_text, blk):
            return None
    for idx, prio in enumerate(priority_list or []):
        if prio and guild_item_matches(item_text, prio):
            return 10000 - idx * 50
    return 0


@dataclass(frozen=True)
class GuildCard:
    """大艦隊後勤的一張籌備卡；tier 為材料等級（1~3），讀不出來時為 None."""

    name: str
    tier: int | None
    cx: int
    cy: int


def read_guild_submissions_left(boxes: list[Any]) -> int | None:
    """讀取「今日可完成：N次」；讀不到回傳 None（不可當成還有次數）."""
    for b in boxes:
        m = re.search(r"可完成\D{0,2}(\d+)", b.text)
        if m:
            return int(m.group(1))
    return None


def read_guild_cards(boxes: list[Any], image: Any = None) -> list[GuildCard]:
    """後勤三張卡是直欄排列：以『提交』按鈕為準，往上找同一欄的標題."""
    cards: list[GuildCard] = []
    for btn in boxes:
        if btn.norm_text not in ("提交", "捐献") or not 380 <= btn.cx <= 1040 or btn.cy < 560:
            continue
        title = next((b for b in boxes if abs(b.cx - btn.cx) <= 70 and 415 <= b.cy <= 455), None)
        if title is None:
            continue
        name = title.text.strip()
        tier: int | None = None
        if "材料" in normalize_text(name):
            # OCR 常把 III 讀漏，等級以圖示底色為準：灰=T1、藍=T2、紫=T3；與標題數字矛盾就不採用
            tier = _guild_icon_tier(image, btn.cx) if image is not None else None
            if any(mark in name for mark in ("Ⅲ", "III", "ⅡI", "IⅡ")) and tier != 3:
                tier = None
        cards.append(GuildCard(name, tier, btn.cx, btn.cy))
    return cards


def _guild_icon_tier(image: Any, cx: int) -> int | None:
    import cv2
    import numpy as np

    patch = image[474:482, cx - 34 : cx + 34]
    if patch.size == 0:
        return None
    hue, sat, _ = (float(np.median(c)) for c in cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)))
    if sat < 50:
        return 1
    # 實測：紫色中位色相 124~131、藍色 102~103；中間地帶一律當作看不出來
    if 118 <= hue <= 160:
        return 3
    if 95 <= hue <= 110:
        return 2
    return None


_GUILD_PARTS = ("主砲", "魚雷", "防空砲", "艦載機", "通用")


def choose_guild_card(
    cards: list[GuildCard], priority_list: list[str], blacklist: list[str]
) -> GuildCard | None:
    """挑選可提交的卡；卡面不寫部件種類，只要該等級有任何一種在黑名單就不交."""
    best: tuple[int, GuildCard] | None = None
    for card in cards:
        if "材料" in normalize_text(card.name):
            if card.tier is None:
                logger.info("後勤「%s」看不出等級，不提交", card.name)
                continue
            scores = [
                score_guild_submission(f"{part}強化部件T{card.tier}", priority_list, blacklist)
                for part in _GUILD_PARTS
            ]
            score = None if any(s is None for s in scores) else max(s for s in scores if s is not None)
        else:
            score = score_guild_submission(card.name, priority_list, blacklist)
        if not score:
            logger.info("後勤「%s」(T%s) 在黑名單或不在清單內，不提交", card.name, card.tier or "-")
            continue
        if best is None or score > best[0]:
            best = (score, card)
    return best[1] if best else None


def commission_key(title: str, duration: str) -> str:
    """認同一張委託用的代號：名稱（不含結尾的等級）＋任務時長.

    等級的羅馬數字每次讀到的常不一樣（Ⅲ 讀成 IⅢ、III 讀成 I），拿來比對會以為委託不見了。
    """
    return f"{re.sub(r'[\sIVXl1|Ⅰ-Ⅻⅰ-ⅻ]+$', '', title) or title}|{duration}"


@dataclass(frozen=True)
class CommissionChoice:
    """委託列表上一張可派遣的卡片；page 是從頂端往下捲動的次數."""

    title: str
    key: str
    urgent: bool
    page: int
    cx: int
    cy: int
    score: int
    is_major: bool


# 任務頁左側分頁由上到下：全部、主線、支線、每日、每週、活動
MISSION_TAB_ROWS = (175, 273, 372, 470, 569, 667)


# =====================================================================
# 每日例行任務主類別
# =====================================================================
class DailyRoutineTask(BaseTask):
    """執行碧藍航線每日例行維護（完整支援各項自訂條件）."""

    task_id = "daily_routine"
    display_name = "每日例行收菜"

    _commission_detail = False  # 有沒有哪張委託的詳情還展開著

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("daily_routine", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過每日例行")

        dorm_food = list(cfg.get("dorm_food_priority") or ["海軍咖哩", "皇家料理", "氧氣可樂"])
        steps: list[tuple[str, str, Callable[[], str]]] = [
            ("academy_collect", "學院資源領取", self._run_academy_collect),
            ("commission", "委託收發", lambda: self._run_commission(cfg.get("commission_rules", {}))),
            ("tactical_class", "戰術學院", lambda: self._run_tactical_class(cfg.get("tactical_rules", {}))),
            (
                "dorm",
                "後宅補糧",
                lambda: self._run_dorm(food_clicks=int(cfg.get("dorm_food_clicks", 5)), food_priority=dorm_food),
            ),
            ("guild", "大艦隊", lambda: self._run_guild(cfg.get("guild_rules", {}))),
            ("missions", "任務領獎", self._run_missions),
            ("mail", "郵件領取", self._run_mail),
        ]
        steps_done: dict[str, str] = {}
        failed: list[str] = []
        for key, name, func in steps:
            if not cfg.get(key, True):
                continue
            res = func()
            if res.startswith("未"):
                # 沒進到頁面多半是動畫或臨時彈窗造成，回母港重來一次通常就好
                logger.warning("【%s】%s，回母港後重試一次", name, res)
                self.nav.return_to_main()
                res = func()
                if res.startswith("未"):
                    failed.append(name)
            steps_done[name] = res

        self.nav.return_to_main()
        head = f"每日例行（{'、'.join(failed)} 未完成）：" if failed else "每日例行完成："
        summary = head + "、".join(f"{k}({v})" for k, v in steps_done.items())
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=not failed,
            summary=summary,
            actions=len(steps_done) - len(failed),
            details=steps_done,
        )

    # ------------------------------------------------------------------
    # 0. 母港快捷抽屜自動領取：海軍食堂（石油）/ 合作社（物資）/ 大講堂（經驗書）
    # ------------------------------------------------------------------
    def _run_academy_collect(self) -> str:
        logger.info("【每日例行】展開母港左側快捷抽屜，領取海軍食堂 / 合作社 / 大講堂...")
        if not self.nav.return_to_main():
            return "未回到母港"
        if self.nav.tap_and_expect(POS["main_shortcut_tab"], {Screen.DRAWER}, label="展開左側快捷抽屜") is None:
            return "未開啟快捷抽屜"

        # 實測：要點建築上方的資源泡泡；點到建築本體沒有反應
        targets = [
            ("海軍食堂", POS["shortcut_canteen"]),
            ("合作社", POS["shortcut_merchant"]),
            ("大講堂", POS["shortcut_lecture"]),
        ]
        results: list[str] = []
        for label, (bx, by) in targets:
            _, boxes, state = self.nav.look()
            if state.screen is not Screen.DRAWER:
                logger.warning("領取%s前畫面變成 %s，停止領取", label, state)
                break
            before = self._read_drawer_amount(boxes, bx)
            self.device.tap(bx, by, label=f"領取{label}")
            self.device.sleep(0.7)
            img, boxes, _ = self.nav.look()
            capped = find_text(boxes, "達到上限") is not None
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.7)
                _, boxes, _ = self.nav.look()
            after = self._read_drawer_amount(boxes, bx)
            if capped:
                results.append(f"{label}已達上限")
            elif before and after == before:
                results.append(f"{label}沒領到({before}，可能已達持有上限)")
            elif before:
                results.append(f"{label}+{before - (after or 0)}")
            else:
                results.append(f"{label}已點(沒讀到待領數字)")
            logger.info("快捷抽屜：%s", results[-1])

        # 抽屜留著給接下來的委託用；要回母港的步驟會自己關
        return "、".join(results) if results else "無可領取項目"

    @staticmethod
    def _read_drawer_amount(boxes: list[Any], x: int) -> int | None:
        """讀取抽屜泡泡下方的待領數量（數字常黏著招牌變成「SHO1512」，只取結尾的數字）；沒有數字代表沒有東西可領."""
        near = (b.text.strip() for b in boxes if abs(b.cx - x) <= 55 and 70 <= b.cy <= 108)
        return next((int(m.group()) for m in (re.search(r"\d+$", s) for s in near) if m), None)

    # ------------------------------------------------------------------
    # 1. 軍事委託收發（高階科研必刷 + 125等自動換人 + 家具幣12+優先 + 石油優先）
    # ------------------------------------------------------------------
    def _run_commission(self, rules: dict[str, Any]) -> str:
        logger.info("【每日例行】開始依自訂規則處理軍事委託...")
        self._commission_claims = 0
        if not self._open_commission_page():
            return "未進入委託頁"

        self._claim_finished_commissions()
        dispatched = 0
        free: int | None = None
        failed: set[str] = set()
        waiting: list[CommissionChoice] | None = None  # 看過一次就記住，派完再照順序挑，不用每派一個就重看兩個頁籤
        fresh = False  # 清單是不是剛看完、還沒派過任何一個
        for _ in range(12):
            free = self._read_free_fleets()
            if free is None:
                if not self._open_commission_page():
                    break
                free = self._read_free_fleets()
            if free is None:
                logger.warning("讀不到『可派出艦隊』數字，停止派遣")
                break
            if free <= 0:
                logger.info("可派出艦隊已全部派出")
                break
            if not waiting and not fresh:
                waiting, fresh = self._list_commissions(rules, failed), True
            if not waiting:
                logger.info("還有 %d 隊可派，但列表上沒有可派的委託", free)
                break
            choice = waiting.pop(0)
            logger.info("派遣委託（剩 %d 隊，分數=%d）：%s", free, choice.score, choice.title)
            if self._dispatch_commission(choice, rules, free):
                dispatched += 1
                fresh = False
            else:
                failed.add(f"{choice.key}|{choice.score}")
                logger.warning("委託「%s」沒有派成功，改試下一個", choice.title)
                if not self._open_commission_page():
                    break
        left = "艦隊全數出動" if free == 0 else f"剩{free}隊未派" if free is not None else "未讀到剩餘艦隊"
        return f"領取{self._commission_claims}/派遣{dispatched}({left})"

    def _open_commission_page(self) -> bool:
        """優先用快捷抽屜直達委託頁，失敗才走出擊選單."""
        self._commission_tab, self._commission_scrolled = None, 0  # 重新進頁面時清單在最上面
        self._commission_detail = False
        arrived = {Screen.COMMISSION, Screen.COMMISSION_RESULT, Screen.REWARD}
        # 有完成的委託時，第一次點入口只會跳結算並留在抽屜，要結算完再進一次
        for _ in range(3):
            if not self.nav.open_from_drawer("軍事委託", arrived, label="軍事委託"):
                break
            if self._settle_commission_results() is Screen.COMMISSION:
                return True
        if not self.nav.open_battle_menu():
            return False
        if self.nav.tap_and_expect(POS["battle_commission"], arrived, label="進入委託介面") is None:
            return False
        return self._settle_commission_results() is Screen.COMMISSION

    def _settle_commission_results(self) -> Screen:
        """逐張關閉「委託成功」與「獲得道具」，順便計入領取數；回傳最後停在哪個畫面."""
        previous: Screen | None = None
        for _ in range(24):
            img, boxes, state = self.nav.look()
            if state.screen is Screen.COMMISSION_RESULT:
                if previous is not Screen.COMMISSION_RESULT:
                    self._commission_claims += 1
                    logger.info("收取完成的委託（第 %d 個）", self._commission_claims)
                self.device.tap(*POS["safe_blank"], label="關閉委託結算")
            elif state.screen is Screen.REWARD:
                self.device.tap(*POS["safe_blank"], label="關閉獲得道具")
            elif state.screen is Screen.UNKNOWN and previous in (Screen.COMMISSION_RESULT, Screen.REWARD):
                pass  # 兩張結算之間的過場
            else:
                return state.screen
            if state.screen is not Screen.UNKNOWN:
                previous = state.screen
            self.device.sleep(1.2)
        return state.screen

    def _read_free_fleets(self) -> int | None:
        """讀取右上角「可派出艦隊 X/Y」的 X；不在委託頁時回傳 None."""
        for _ in range(3):
            img, boxes, state = self.nav.look()
            if state.screen is Screen.COMMISSION:
                for b in boxes:
                    m = re.fullmatch(r"\s*(\d)\s*/\s*(\d)\s*", b.text)
                    if m and b.cx >= 980 and b.cy <= 70:
                        return int(m.group(1))
            elif not self.nav.handle_common_popups(img, boxes):
                self.device.tap(*POS["safe_blank"], label="關閉委託結算")
            self.device.sleep(1.0)
        return None

    def _select_commission_tab(self, urgent: bool) -> bool:
        """切到「緊急 / 每日」頁籤；已經在那一頁就不再點，往下捲過才捲回最上方."""
        if self._commission_detail:
            # 派完會停在那張委託的詳情、看不到其他委託；重按同一個頁籤關不掉，要先切到另一個
            self._commission_detail = False
            if self._commission_tab == urgent and not self._select_commission_tab(not urgent):
                return False
        if self._commission_tab == urgent:
            if self._commission_scrolled:
                self._scroll_commissions(up=True)
            return True
        _, boxes, _ = self.nav.look()
        tab = find_text(boxes, "緊急" if urgent else "每日", (0, 120, 110, 330))
        if tab is None:
            return False
        self.device.tap(tab.cx, tab.cy, label="委託頁籤-緊急" if urgent else "委託頁籤-每日")
        self.device.sleep(0.9)
        self._commission_tab = urgent
        if self._commission_scrolled:
            self._scroll_commissions(up=True)
        return True

    def _scroll_commissions(self, *, up: bool) -> None:
        if up:
            for _ in range(self._commission_scrolled):
                self.device.swipe(640, 250, 640, 620, duration_ms=350)
                self.device.sleep(0.6)
            self._commission_scrolled = 0
        else:
            self.device.swipe(640, 560, 640, 250, duration_ms=500)
            self.device.sleep(0.9)
            self._commission_scrolled += 1

    def _claim_finished_commissions(self) -> None:
        for urgent in (False, True):
            if not self._select_commission_tab(urgent):
                continue
            for _ in range(12):
                _, boxes, state = self.nav.look()
                if state.screen is not Screen.COMMISSION:
                    if self._settle_commission_results() is not Screen.COMMISSION:
                        return
                    continue
                done = find_text(boxes, ("已完成", "完成"), (150, 90, 1240, 690))
                if done is None:
                    break
                self.device.tap(done.cx, done.cy, label="收取已完成委託")
                self.device.sleep(1.4)

    def _list_commissions(self, rules: dict[str, Any], failed: set[str]) -> list[CommissionChoice]:
        """兩個頁籤（含往下捲動的部分）各看一次，回傳尚未進行的委託，評分高的在前面."""
        found: dict[str, CommissionChoice] = {}
        for urgent in (True, False):
            if not self._select_commission_tab(urgent):
                continue
            seen: set[str] = set()
            for page in range(3):
                choices, all_keys = self._scan_commission_cards(rules, urgent, page)
                for c in choices:
                    known = f"{c.key}|{c.score}"  # 同名同時長但獎勵不同的是不同委託
                    if known not in failed:
                        found.setdefault(known, c)
                if not all_keys - seen:
                    break  # 捲到底了
                seen |= all_keys
                self._scroll_commissions(up=False)
        return sorted(found.values(), key=lambda c: -c.score)

    def _scan_commission_cards(
        self, rules: dict[str, Any], urgent: bool, page: int
    ) -> tuple[list[CommissionChoice], set[str]]:
        _, boxes, state = self.nav.look()
        if state.screen is not Screen.COMMISSION:
            return [], set()
        area = [b for b in boxes if 150 <= b.cx <= 1240 and 85 <= b.cy <= 700]
        choices: list[CommissionChoice] = []
        keys: set[str] = set()
        for row, cy in group_commission_cards(area):
            text = " ".join(b.text for b in row)
            # 限時委託左邊還有一個每秒在變的倒數，要取中間的任務時長，才認得出是同一張
            time_box = next((b for b in row if b.cx >= 380 and re.search(r"\d{2}:\d{2}:\d{2}", b.text)), None)
            if time_box is None:
                continue  # 被畫面邊緣切掉的卡片，捲動後再看
            title_box = min(
                (b for b in row if 380 <= b.cx <= 600 and 15 <= time_box.cy - b.cy <= 65 and "MISSION" not in b.text.upper()),
                key=lambda b: abs(time_box.cy - b.cy - 43),
                default=None,
            )
            title = title_box.text if title_box else "未知委託"
            running = text_matches(text, ("進行中", "已完成"))
            keys.add(f"{title}|{'run' if running else time_box.text}")
            if running:
                continue
            score, is_major = score_commission_card(text, is_urgent=urgent, rules=rules)
            choices.append(
                CommissionChoice(title, commission_key(title, time_box.text), urgent, page, time_box.cx, time_box.cy, score, is_major)
            )
        return choices, keys

    def _dispatch_commission(self, choice: CommissionChoice, rules: dict[str, Any], free_before: int) -> bool:
        """重新找到選定的卡片、展開、編隊、開始；以可派出艦隊數減少作為成功依據."""
        if not self._select_commission_tab(choice.urgent):
            return False
        target = None
        for page in range(4):  # 派出其他委託後順序會變，不能只看當初那一頁
            cards, _ = self._scan_commission_cards(rules, choice.urgent, page)
            # 獎勵也一樣才是同一張（只差等級的同名委託時長常常相同）；標題一模一樣的優先
            same = [c for c in cards if c.key == choice.key and c.score == choice.score]
            target = next((c for c in same if c.title == choice.title), same[0] if same else None)
            if target is not None:
                break
            self._scroll_commissions(up=False)
        if target is None:
            logger.info("列表上找不到「%s」了，最後看到：%s", choice.title, "、".join(c.title for c in cards) or "沒有可派的")
            return False
        self._commission_detail = True
        self.device.tap(target.cx, target.cy, label=f"展開委託-{target.title}")
        self.device.sleep(1.3)

        # 高階委託先用上次陣容，成員被占用而派不出去時再改用推薦
        use_last = choice.is_major and bool(rules.get("major_use_last_fleet", True))
        for mode in (("上次陣容", "推薦") if use_last else ("推薦",)):
            _, boxes, _ = self.nav.look()
            btn = find_text(boxes, mode, (820, 200, 1260, 700))
            if btn is None:
                logger.info("這種委託沒有「%s」按鈕", mode)
                continue
            self.device.tap(btn.cx, btn.cy, label=f"委託編隊-{mode}")
            self.device.sleep(1.0)
            swap_lv = int(rules.get("major_swap_max_level", 125))
            if choice.is_major and swap_lv > 0:
                self._swap_max_level_ships_in_commission(swap_lv)
            _, boxes, _ = self.nav.look()
            start = find_text(boxes, "開始", (960, 200, 1260, 700))
            if start is None:
                continue
            self.device.tap(start.cx, start.cy, label="開始委託")
            self.device.sleep(1.1)
            # 可能跳出「需要花費 N 石油」；任何鑽石或付費視窗一律取消
            if self.nav.confirm_dialogs("開始委託") == "blocked":
                return False
            free_now = self._read_free_fleets()
            if free_now is not None and free_now < free_before:
                return True
            logger.info("用「%s」按開始後可派出艦隊沒有減少（%s）", mode, free_now)
        return False

    def _swap_max_level_ships_in_commission(self, max_level: int) -> int:
        """掃描委託編隊欄位，將所有等級 >= max_level（如 125 等）的艦船替換為未滿等艦船."""
        swapped = 0
        for _ in range(6):
            img = self.nav.capture()
            # 編隊艦船區域通常在畫面中段 y=240..540
            boxes = self.vision.ocr.scan(img, roi=(140, 220, 1140, 560))
            max_slot = None
            for b in boxes:
                lv = extract_level_from_text(b.text)
                if lv is not None and lv >= max_level:
                    max_slot = (b, lv)
                    break

            if max_slot is None:
                break

            box, lv = max_slot
            logger.info("高階委託偵測到 Lv.%d 滿等艦船（>= %d），自動點擊替換成未滿等艦船...", lv, max_level)
            self.device.tap(box.cx, max(260, box.cy - 30), label=f"替換Lv{lv}艦船")
            self.device.sleep(1.6)

            # 在船塢選船畫面尋找第一艘等級 < max_level 的艦船
            dock_img = self.nav.capture()
            dock_boxes = self.vision.ocr.scan(dock_img, roi=(60, 120, 1220, 620))
            replacement = None
            for db in dock_boxes:
                dlv = extract_level_from_text(db.text)
                if dlv is not None and 1 <= dlv < max_level:
                    replacement = (db, dlv)
                    break

            if replacement is None:
                logger.warning("船塢頁第一屏未找到未滿 %d 等的替換艦船，返回原編隊", max_level)
                self.device.tap(*POS["top_back"], label="返回委託編隊")
                self.device.sleep(1.2)
                break

            r_box, r_lv = replacement
            logger.info("選取 Lv.%d 艦船作為替換", r_lv)
            self.device.tap(r_box.cx, min(580, r_box.cy + 40), label=f"選取Lv{r_lv}替換船")
            self.device.sleep(0.9)
            self.nav.find_and_tap(
                keywords=KW["confirm"],
                roi=(850, 550, 1270, 715),
                timeout=3.0,
                label="確認替換艦船",
            )
            self.device.sleep(1.3)
            swapped += 1

        if swapped:
            logger.info("高階委託共自動替換 %d 艘滿等艦船", swapped)
        return swapped

    # ------------------------------------------------------------------
    # 2. 戰術學院（彩船用彩書 / 金以下禁彩書 / 優先加成降級 / 練完自動換船）
    # ------------------------------------------------------------------
    def _run_tactical_class(self, rules: dict[str, Any]) -> str:
        logger.info("【每日例行】開始依自訂選書規則檢查戰術學院...")
        if not self._open_tactical_page():
            return "未進入戰術學院"
        handled = 0

        # Step A: 收取已完成的技能訓練，並依規則選擇教科書或換下一艘船
        for _ in range(6):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                handled += 1
                self.device.sleep(1.0)
                continue

            # 若跳出技能學習完成對話框（實測：「...是否繼續學習該技能？」僅有取消 / 確定）
            cont_prompt = self.vision.ocr.find_first(img, KW["tactical_continue"], boxes=boxes)
            if cont_prompt is not None:
                # 判斷該技能是否已練滿（Lv.10 / MAX / 滿級）
                skill_maxed = self.vision.ocr.find_first(img, ("MAX", "滿級", "Lv.10", "LV10"), boxes=boxes) is not None
                if skill_maxed and rules.get("auto_pick_next_ship", True):
                    logger.info("偵測到艦船技能已滿級，關閉續學並自動挑選下一艘艦船")
                    cancel = self.vision.ocr.find_first(img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes)
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消續學準備換船")
                    else:
                        self.device.tap(*POS["safe_blank"], label="關閉滿級視窗")
                    self.device.sleep(1.2)
                    if self._assign_next_ship_and_book(rules):
                        handled += 1
                    continue

                danger = detect_dialog_gem_danger(img, boxes, self.vision)
                if danger is not None:
                    logger.warning("戰術學院續學彈窗觸發零鑽石防護（%s），立即取消！", danger)
                    cancel = self.vision.ocr.find_first(img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes)
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消危險彈窗")
                    break

                # 尚未滿級：點擊彈窗『確定』（若為舊版『繼續學習』按鈕則直接點該按鈕）
                conf_btn = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes)
                target_btn = conf_btn if conf_btn is not None else cont_prompt
                self.device.tap(target_btn.cx, target_btn.cy, label="進入教科書續學")
                self.device.sleep(1.3)
                if self._pick_book_and_start_training(rules):
                    handled += 1
                continue

            conf = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes)
            if conf is not None:
                danger = detect_dialog_gem_danger(img, boxes, self.vision)
                if danger is not None:
                    logger.warning("戰術學院確認彈窗觸發零鑽石防護（%s），立即取消！", danger)
                    break
                self.device.tap(conf.cx, conf.cy, label="戰術學院確認")
                handled += 1
                self.device.sleep(1.0)
                continue
            break

        # Step B: 檢查畫面上是否有空閒學習槽位（排除上鎖的「點擊解鎖空位」）
        if rules.get("auto_pick_next_ship", True):
            for _ in range(4):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                safe_boxes = [b for b in boxes if not text_matches(b.text, ("解鎖", "鎖"))]
                empty_slot = self.vision.find_button(
                    img,
                    template_name="btn_tactical_empty_slot",
                    keywords=("選擇艦船", "空閒", "點擊添加"),
                    ocr_boxes=safe_boxes,
                )
                if empty_slot is None:
                    break
                logger.info("偵測到戰術學院空閒欄位，自動挑選下一艘艦船開始學習")
                self.device.tap(empty_slot.cx, empty_slot.cy, label="開啟空閒訓練槽")
                self.device.sleep(1.4)
                if self._assign_next_ship_and_book(rules):
                    handled += 1
                else:
                    break

        return f"處理{handled}次"

    def _open_tactical_page(self) -> bool:
        """優先用快捷抽屜直達；失敗才走生活區 -> 學院 -> 戰術學院."""
        # 課程結束時一進頁面就會跳續學對話框，所以對話框也算到達
        arrived = {Screen.TACTICAL, Screen.DIALOG}
        if self.nav.open_from_drawer("戰術學院", arrived, label="戰術學院"):
            return True
        if not self._open_living_area_subpage(KW["living_academy"], "學院", fallback_pos=POS["living_academy"]):
            return False
        return self.nav.tap_and_expect(POS["academy_tactical"], arrived, label="進入戰術學院") is not None

    def _assign_next_ship_and_book(self, rules: dict[str, Any]) -> bool:
        """從戰術學院選船介面自動挑選下一艘可練技能艦船並依規則套用教科書."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        # 若尚未在船塢選船列表，嘗試點「選擇艦船」
        if self.vision.ocr.find_first(img, ("選擇艦船", "空閒"), boxes=boxes):
            btn = self.vision.ocr.find_first(img, ("選擇艦船", "空閒"), boxes=boxes)
            if btn:
                self.device.tap(btn.cx, btn.cy, label="進入選船列表")
                self.device.sleep(1.4)

        # 點選第一艘可訓練艦船（位於船塢網格左上第一個位置）
        dock_img = self.nav.capture()
        ship_box = self.vision.ocr.find_first(dock_img, ("Lv.", "LV"), roi=(60, 120, 1220, 580))
        if ship_box is not None:
            self.device.tap(ship_box.cx, min(540, ship_box.cy + 45), label="選取下一艘練技艦船")
        else:
            self.device.tap(175, 250, label="選取首位艦船(預設位)")
        self.device.sleep(1.0)

        self.nav.find_and_tap(keywords=KW["confirm"], roi=(850, 550, 1270, 715), timeout=3.0, label="確認訓練艦船")
        self.device.sleep(1.3)

        # 在技能列表中挑選第一個未滿級的技能
        skill_img = self.nav.capture()
        skill_boxes = self.vision.ocr.scan(skill_img, roi=(240, 140, 1080, 580))
        chosen_skill = None
        for b in skill_boxes:
            if text_matches(b.text, ("Lv.", "LV")) and not text_matches(b.text, ("Lv.10", "LV10", "MAX")):
                chosen_skill = b
                break
        if chosen_skill:
            self.device.tap(chosen_skill.cx, chosen_skill.cy, label="選擇未滿級技能")
            self.device.sleep(0.8)

        # 「選擇技能」頁要先按「開始課程」才會進到選書頁
        for _ in range(3):
            img, boxes, _ = self.nav.look()
            if not any(text_matches(b.text, ("選擇技能",)) and b.cy <= 140 for b in boxes):
                break
            start = next((b for b in boxes if b.cy >= 560 and text_matches(b.text, KW["tactical_start"])), None)
            if start is None or detect_dialog_gem_danger(img, boxes, self.vision) is not None:
                return False
            self.device.tap(start.cx, start.cy, label="技能選好，進入選書")
            self.device.sleep(1.5)
        else:
            logger.warning("戰術學院停在選擇技能頁，沒有進到選書頁")
            return False

        return self._pick_book_and_start_training(rules)

    def _pick_book_and_start_training(self, rules: dict[str, Any]) -> bool:
        """辨識當前艦船稀有度與所有教科書的等級/加成狀態，依自訂規則選書並開始學習."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)

        # 1. 判斷當前訓練艦船是否為彩船（左側艦船頭像框色彩 + 文字判斷）
        ship_rarity = self.vision.classify_rarity_color(img, (210, 170, 390, 390))
        if self.vision.ocr.find_first(img, ("海上傳奇", "決戰方案", "UR"), boxes=boxes):
            ship_rarity = "rainbow"
        logger.info("戰術學院當前艦船稀有度判定：%s", ship_rarity)

        # 2. 掃描畫面中的教科書候選框（實測 2x6 網格 + EXP200%/EXP150% 加成標籤）
        candidates: list[BookCandidate] = []
        bonus_boxes = self.vision.ocr.find_all(img, KW["tactical_bonus"], boxes=boxes)
        in_book_grid = any(
            text_matches(b.text, ("SKiIl", "Skill", "SKILL", "教材", "獲得技能經驗"))
            for b in boxes
        ) or bool(bonus_boxes)

        if in_book_grid:
            candidates = build_tactical_grid_candidates(boxes, img)
        else:
            book_boxes = [
                b
                for b in boxes
                if text_matches(b.text, ("T4", "T3", "T2", "T1", "教科書", "教材"))
                and 220 <= b.cy <= 540
            ]
            for b in book_boxes:
                tier = "unknown"
                if text_matches(b.text, ("T4", "彩")):
                    tier = "rainbow"
                elif text_matches(b.text, ("T3", "金")):
                    tier = "gold"
                elif text_matches(b.text, ("T2", "紫")):
                    tier = "purple"
                elif text_matches(b.text, ("T1", "藍")):
                    tier = "blue"
                else:
                    tier = self.vision.classify_rarity_color(
                        img, (max(0, b.x1 - 20), max(0, b.y1 - 60), min(1280, b.x2 + 20), min(720, b.y2 + 10))
                    )
                if tier == "unknown":
                    continue

                has_bonus = any(
                    abs(bb.cx - b.cx) <= 95 and abs(bb.cy - b.cy) <= 95 for bb in bonus_boxes
                )
                candidates.append(BookCandidate(tier=tier, has_bonus=has_bonus, cx=b.cx, cy=b.cy, label=b.text))

        chosen = choose_tactical_book(ship_rarity, candidates, rules)
        if chosen is not None:
            logger.info(
                "依戰術學院規則選取教科書：%s（品質=%s，加成=%s）",
                chosen.label or chosen.tier,
                chosen.tier,
                chosen.has_bonus,
            )
            self.device.tap(chosen.cx, chosen.cy, label=f"選取{chosen.tier}教科書")
            self.device.sleep(0.8)
        else:
            # 遊戲預設選的是最高級的彩書，認不出來時不能直接按開始
            logger.warning("戰術學院認不出可用的教科書，這次不開始課程")
            return False

        start_btn = self.nav.find_and_tap(
            keywords=KW["tactical_start"] + KW["confirm"],
            roi=(920, 560, 1265, 700),
            timeout=3.5,
            label="確認開始課程",
        )
        if start_btn:
            self.device.sleep(1.0)
            # 處理二次確認彈窗（如有）
            img2 = self.nav.capture()
            conf = self.vision.ocr.find_first(img2, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="二次確認技能學習")
                self.device.sleep(0.9)
            return True
        return False

    # ------------------------------------------------------------------
    # 3. 後宅（收愛心/經驗 + 依自訂食物優先順序補糧）
    # ------------------------------------------------------------------
    def _run_dorm(self, food_clicks: int = 5, food_priority: list[str] | None = None) -> str:
        # 預設僅用非鑽石食物（海軍咖哩/氧氣可樂/魚雷天婦羅），避免誤觸皇家料理/滿漢全席缺貨補鑽彈窗
        priority = food_priority or ["海軍咖哩", "氧氣可樂", "魚雷天婦羅", "西瓜"]
        logger.info("【每日例行】開始巡視後宅，優先食物：%s", " > ".join(priority))
        if not self._open_living_area_subpage(KW["dorm_entry"], "後宅", fallback_pos=POS["living_dorm"]):
            return "未找到後宅入口"

        self.device.sleep(2.5)
        for _ in range(4):  # 進門時可能先跳經驗結算，也可能還在讀取
            dorm_chk = self.nav.capture()
            dorm_boxes = self.vision.ocr.scan(dorm_chk)
            if self.nav.is_dorm_page(dorm_chk, dorm_boxes):
                break
            self.nav.handle_common_popups(dorm_chk, dorm_boxes)
            self.device.sleep(1.2)
        if not self.nav.is_dorm_page(dorm_chk, dorm_boxes):
            logger.warning("未確認進入後宅介面，中止後宅操作避免誤點其他頁面")
            self.nav.save_debug_screenshot("dorm_enter_failed", dorm_chk)
            return "未進入後宅"
        for _ in range(3):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue
            conf = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="關閉後宅經驗視窗")
                self.device.sleep(0.8)
                continue
            break

        for key in ("dorm_collect_1", "dorm_collect_2", "dorm_collect_3"):
            self.device.tap(*POS[key], label="後宅收取氣泡")
            self.device.sleep(0.4)

        feed_btn = self.nav.find_and_tap(
            template_name="btn_dorm_food",
            keywords=KW["dorm_food"],
            roi=(140, 580, 380, 715),
            fallback_pos=POS["dorm_feed_btn"],
            timeout=4.0,
            label="後宅食物選單",
        )
        fed = 0
        full = False
        used_food = "預設食物"
        if feed_btn is not None:
            self.device.sleep(1.2)
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)

            # 嚴格依使用者設定的 dorm_food_priority 尋找優先食物（實測底部顯示「食物1000..20000」）
            target_pos = POS["dorm_curry_slot"]
            for food_name in priority:
                slot = resolve_dorm_food_slot(food_name, boxes, self.vision.ocr, img)
                if slot is not None:
                    used_food = food_name
                    target_pos = slot
                    logger.info("後宅定位到指定食物【%s】(%d, %d)", food_name, target_pos[0], target_pos[1])
                    break

            for _ in range(max(1, food_clicks)):
                self.device.tap(*target_pos, label=f"後宅投餵-{used_food}")
                self.device.sleep(0.55)
                fed += 1
                chk = self.nav.capture()
                chk_boxes = self.vision.ocr.scan(chk)
                # 若食物庫存歸零跳出購買彈窗（尤其是鑽石食物），一律立即取消並停止投餵！
                if self.nav.handle_common_popups(chk, chk_boxes):
                    logger.info("後宅偵測到補買/提示彈窗，已安全取消並停止投餵")
                    break
                if self.vision.ocr.find_first(
                    chk, ("存糧已滿", "已滿", "超出存糧上限", "當前存糧上限", "數量不足", "購買"), boxes=chk_boxes
                ) is not None:
                    cancel = self.vision.ocr.find_first(chk, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"])
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消後宅購買彈窗")
                    logger.info("後宅存糧已滿或該食物庫存用盡，停止投餵")
                    fed -= 1  # 這一下沒有餵進去
                    full = True
                    break

            self.device.tap(*POS["safe_blank"], label="關閉食物視窗")

        if full and fed == 0:
            return "存糧已滿或食物用盡，未投餵"
        return f"{used_food}x{fed}"

    # ------------------------------------------------------------------
    # 4. 大艦隊（後勤白名單優先 / 黑名單禁交 + 艦隊作戰）
    # ------------------------------------------------------------------
    def _run_guild(self, rules: dict[str, Any]) -> str:
        logger.info("【每日例行】開始依白名單/黑名單規則檢查大艦隊...")
        if not self.nav.open_from_main("大艦隊", POS["main_guild"], {Screen.GUILD}):
            return "未進入大艦隊"

        priority_list = list(rules.get("submit_priority") or ["物資", "T1", "一般部件"])
        blacklist = list(rules.get("submit_blacklist", ["石油", "T3", "魔方", "心智"]) or [])
        notes: list[str] = []

        self.device.tap(*POS["guild_logistics_tab"], label="大艦隊後勤")
        self.device.sleep(1.5)
        if self._claim_guild_supply():
            notes.append("領取補給")
        notes.append(self._submit_guild_logistics(priority_list, blacklist))

        if rules.get("do_guild_operation", True):
            self.device.tap(*POS["guild_operation_tab"], label="大艦隊作戰")
            self.device.sleep(1.8)
            img, boxes, state = self.nav.look()
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                _, boxes, state = self.nav.look()
            btn = next(
                (b for b in boxes if b.cx >= 150 and b.norm_text in ("领取", "派遣", "参加", "出击")), None
            )
            if state.screen is Screen.GUILD and btn is not None:
                self.device.tap(btn.cx, btn.cy, label=f"大艦隊作戰-{btn.text}")
                self.device.sleep(1.2)
                self.nav.confirm_dialogs("大艦隊作戰")
                notes.append(f"作戰{btn.text}")
        return "、".join(notes)

    def _claim_guild_supply(self) -> bool:
        """右下角補給：只有按鈕寫『領取』或『領取獎勵』才點（『已領取』點下去會打開機率說明）."""
        _, boxes, _ = self.nav.look()
        btn = next((b for b in boxes if b.cx >= 1050 and b.cy >= 580 and b.norm_text in ("领取", "领取奖励")), None)
        if btn is None:
            return False
        self.device.tap(btn.cx, btn.cy, label="領取大艦隊補給")
        self.device.sleep(1.3)
        img, boxes, _ = self.nav.look()
        self.nav.handle_common_popups(img, boxes)
        self.device.sleep(0.8)
        return True

    def _submit_guild_logistics(self, priority_list: list[str], blacklist: list[str]) -> str:
        """依『今日可完成：N次』提交；次數有減少才算成功."""
        submitted = 0
        for _ in range(6):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.GUILD:
                if not self.nav.handle_common_popups(img, boxes):
                    break
                self.device.sleep(0.8)
                continue
            left = read_guild_submissions_left(boxes)
            if left is None:
                return f"後勤提交{submitted}次(讀不到剩餘次數)"
            if left == 0:
                return f"後勤提交{submitted}次(今日已用完)"
            best = choose_guild_card(read_guild_cards(boxes, img), priority_list, blacklist)
            if best is None:
                return f"後勤提交{submitted}次(剩{left}次，沒有允許的項目)"
            logger.info("大艦隊後勤提交：%s（剩 %d 次）", best.name, left)
            self.device.tap(best.cx, best.cy, label=f"大艦隊後勤提交-{best.name}")
            self.device.sleep(1.3)
            if self.nav.confirm_dialogs("後勤提交") == "blocked":
                return f"後勤提交{submitted}次(確認窗被攔下)"
            img, boxes, _ = self.nav.look()
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                _, boxes, _ = self.nav.look()
            now = read_guild_submissions_left(boxes)
            if now is None or now >= left:
                return f"後勤提交{submitted}次(按了提交但次數沒減少)"
            submitted += left - now
        return f"後勤提交{submitted}次"

    # ------------------------------------------------------------------
    # 5. 任務一鍵領獎
    # ------------------------------------------------------------------
    def _run_missions(self) -> str:
        logger.info("【每日例行】開始領取任務獎勵...")
        if not self.nav.return_to_main():
            return "未回到母港"
        hit = self.nav.find_and_tap(
            template_name="btn_main_missions",
            keywords=KW["mission_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_missions"],
            timeout=5.0,
            label="進入任務頁面",
        )
        if hit is None:
            return "未找到任務頁"
        self.device.sleep(1.8)

        claimed = self._claim_missions_on_tab()
        # 「全部」分頁不含每週任務：左側還有紅點的分頁各進去收一次
        for y in MISSION_TAB_ROWS[1:]:
            if self.vision.has_red_dot(self.nav.capture(), (72, y - 72, 106, y - 36)):
                self.device.tap(51, y, label="任務分頁（有紅點）")
                self.device.sleep(1.5)
                claimed += self._claim_missions_on_tab()
        return f"領取{claimed}批"

    def _claim_missions_on_tab(self) -> int:
        """在目前的任務分頁領到沒有可領的為止：先按「全部領取」，沒有才按亮著紅點的單項「領取」."""
        claimed = 0
        for _ in range(12):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue
            if claimed >= 5:
                break
            btn = find_text(boxes, ("全部領取", "一鍵領取", "領取全部"), (960, 0, 1190, 75)) or next(
                (
                    b for b in boxes
                    if b.norm_text == "领取" and b.cx >= 1100
                    and self.vision.has_red_dot(img, (1218, b.cy - 80, 1264, b.cy - 40))
                ),
                None,
            )
            if btn is None:
                break
            self.device.tap(btn.cx, btn.cy, label="領取任務獎勵")
            self.device.sleep(1.5)
            claimed += 1
        return claimed

    # ------------------------------------------------------------------
    # 6. 郵件一鍵領取
    # ------------------------------------------------------------------
    def _run_mail(self) -> str:
        logger.info("【每日例行】開始檢查郵件...")
        if not self.nav.return_to_main():
            return "未回到母港"
        img = self.nav.capture()
        if not self.vision.has_red_dot(img, ROI_REGIONS["main_mail_red_dot"]):
            logger.info("郵件無未讀紅點，略過")
            return "無新郵件"

        self.device.tap(*POS["main_mail"], label="開啟郵件")
        self.device.sleep(1.6)
        btn = self.nav.find_and_tap(
            keywords=KW["claim_all"],
            timeout=4.0,
            label="郵件一鍵領取",
        )
        if btn:
            self.device.sleep(1.2)
            img2 = self.nav.capture()
            conf = self.vision.ocr.find_first(img2, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="確認領取郵件")
                self.device.sleep(1.0)
            self.device.tap(*POS["safe_blank"], label="關閉郵件獎勵")
            return "已一鍵領取"
        return "無可領附件"

    # ------------------------------------------------------------------
    # 共用：從母港『生活區』進入子設施（學院 / 後宅）
    # ------------------------------------------------------------------
    def _open_living_area_subpage(
        self,
        keywords: tuple[str, ...],
        label: str,
        *,
        fallback_pos: tuple[int, int] | None = None,
    ) -> bool:
        if not self.nav.return_to_main():
            logger.warning("未能回到母港，中止進入生活區子頁面[%s]", label)
            return False
        living = self.nav.find_and_tap(
            template_name="btn_main_living",
            keywords=KW["living_area"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_living"],
            timeout=5.0,
            label="展開生活區",
        )
        if living is None:
            return False
        self.device.sleep(1.3)
        overlay_img = self.nav.capture()
        overlay_boxes = self.vision.ocr.scan(overlay_img)
        if not self.nav.is_living_overlay(overlay_img, overlay_boxes):
            logger.warning("點擊生活區後未確認開啟生活區選單，中止進入[%s]避免誤點", label)
            self.nav.save_debug_screenshot("living_overlay_failed", overlay_img)
            return False
        # 嚴格限定左側「學院 / 後宅」安全區域，絕不誤點右側 x>=960 的「養成計劃 / 宿舍計劃」
        safe_fallback = fallback_pos
        if safe_fallback is not None and safe_fallback[0] >= 620:
            safe_fallback = None
        hit = self.nav.find_and_tap(
            keywords=keywords,
            roi=ROI_REGIONS["living_safe_cards"],
            fallback_pos=safe_fallback,
            timeout=4.5,
            label=f"進入{label}",
        )
        return hit is not None


class MissionClaimTask(DailyRoutineTask):
    """其他任務打完後再領一次任務獎勵；由執行引擎自動安排，不在任務清單裡."""

    task_id = "mission_claim"
    display_name = "再領任務獎勵"

    def run(self) -> TaskResult:
        res = self._run_missions()
        if res.startswith("未"):
            self.nav.return_to_main()
            res = self._run_missions()
        self.nav.return_to_main()
        return TaskResult(self.display_name, not res.startswith("未"), f"任務獎勵：{res}")
