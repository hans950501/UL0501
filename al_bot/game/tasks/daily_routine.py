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
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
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

    always_kws = rules.get("always_pick_keywords") or ["高階科研", "高階", "魔方", "鑽石"]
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


def build_tactical_grid_candidates(boxes: list[Any]) -> list[BookCandidate]:
    """
    依台服戰術學院實測 2x6 教科書網格（1280x720）建立候選清單：
    - 上排（cy=358）：T4 彩書（欄 0..2） / T3 金書（欄 3..5）
    - 下排（cy=470）：T2 紫書（欄 0..2） / T1 藍書（欄 3..5）
    搭配 OCR 讀到的 EXP200% / EXP150% 加成標籤與右下角數量判斷（僅明確讀到 "0" 視為無庫存）。
    """
    cols = (259, 403, 546, 689, 833, 976)
    rows = (358, 470)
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
            has_bonus = any(
                abs(bb.cx - cx) <= 68 and (ry - 68) <= bb.cy <= (ry - 18)
                for bb in bonus_boxes
            )
            count = 1
            for b in boxes:
                if (cx + 4) <= b.cx <= (cx + 58) and (ry + 16) <= b.cy <= (ry + 44):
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


# =====================================================================
# 每日例行任務主類別
# =====================================================================
class DailyRoutineTask(BaseTask):
    """執行碧藍航線每日例行維護（完整支援各項自訂條件）."""

    task_id = "daily_routine"
    display_name = "每日例行收菜"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("daily_routine", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過每日例行")

        steps_done: dict[str, str] = {}
        actions = 0

        if cfg.get("academy_collect", True):
            res = self._run_academy_collect()
            steps_done["學院資源領取"] = res
            actions += 1

        if cfg.get("commission", True):
            res = self._run_commission(cfg.get("commission_rules", {}))
            steps_done["委託收發"] = res
            actions += 1

        if cfg.get("tactical_class", True):
            res = self._run_tactical_class(cfg.get("tactical_rules", {}))
            steps_done["戰術學院"] = res
            actions += 1

        if cfg.get("dorm", True):
            res = self._run_dorm(
                food_clicks=int(cfg.get("dorm_food_clicks", 5)),
                food_priority=list(cfg.get("dorm_food_priority") or ["海軍咖哩", "皇家料理", "氧氣可樂"]),
            )
            steps_done["後宅補糧"] = res
            actions += 1

        if cfg.get("guild", True):
            res = self._run_guild(cfg.get("guild_rules", {}))
            steps_done["大艦隊"] = res
            actions += 1

        if cfg.get("missions", True):
            res = self._run_missions()
            steps_done["任務領獎"] = res
            actions += 1

        if cfg.get("mail", True):
            res = self._run_mail()
            steps_done["郵件領取"] = res
            actions += 1

        self.nav.return_to_main()
        summary = "每日例行完成：" + "、".join(f"{k}({v})" for k, v in steps_done.items())
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=actions,
            details=steps_done,
        )

    # ------------------------------------------------------------------
    # 0. 母港快捷抽屜自動領取：海軍食堂（石油）/ 合作社（物資）/ 大講堂（經驗書）
    # ------------------------------------------------------------------
    def _run_academy_collect(self) -> str:
        logger.info("【每日例行】展開母港左側快捷抽屜，自動領取海軍食堂 / 合作社 / 大講堂...")
        if not self.nav.return_to_main():
            return "未回到母港"

        self.device.tap(*POS["main_shortcut_tab"], label="展開左側快捷抽屜")
        self.device.sleep(1.0)
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["shortcut_academy_items"], boxes=boxes) is None:
            logger.warning("左側快捷抽屜未偵測到海軍食堂/合作社/大講堂，安全中止")
            self.device.tap(*POS["shortcut_dismiss"], label="關閉快捷抽屜")
            return "未開啟快捷抽屜"

        targets = [
            ("海軍食堂", ("海軍食堂", "CANTEEN"), POS["shortcut_canteen"], 20),
            ("合作社", ("合作社", "P.X."), POS["shortcut_merchant"], 34),
            ("大講堂", ("大講堂", "LECTURE HALL"), POS["shortcut_lecture"], 33),
        ]
        claimed: list[str] = []
        for label, kws, fallback_xy, x_offset in targets:
            cur_img = self.nav.capture()
            cur_boxes = self.vision.ocr.scan(cur_img)
            hit = self.vision.ocr.find_first(cur_img, kws, roi=(20, 120, 560, 240), boxes=cur_boxes)
            if hit is not None:
                tx = max(40, hit.cx - x_offset)
                ty = max(95, hit.cy - 46)
            else:
                tx, ty = fallback_xy
            self.device.tap(tx, ty, label=f"領取{label}")
            self.device.sleep(0.85)
            # 若觸發彈窗（如資源上限或獲得提示），經安全處理；不會點購買/鑽石
            post_img = self.nav.capture()
            post_boxes = self.vision.ocr.scan(post_img)
            if self.nav.handle_common_popups(post_img, post_boxes):
                self.device.sleep(0.7)
            claimed.append(label)

        self.device.tap(*POS["shortcut_dismiss"], label="關閉快捷抽屜")
        self.device.sleep(0.7)
        return "、".join(claimed) if claimed else "無可領取項目"

    # ------------------------------------------------------------------
    # 1. 軍事委託收發（高階科研必刷 + 125等自動換人 + 家具幣12+優先 + 石油優先）
    # ------------------------------------------------------------------
    def _run_commission(self, rules: dict[str, Any]) -> str:
        logger.info("【每日例行】開始依自訂規則處理軍事委託...")
        if not self.nav.return_to_main():
            return "未回到母港"

        if not self.nav.open_battle_menu():
            return "無法進入出擊頁"

        hit = self.nav.find_and_tap(
            template_name="btn_commission",
            keywords=KW["commission_tab"],
            roi=(780, 560, 990, 665),
            fallback_pos=POS["battle_commission"],
            timeout=5.0,
            label="進入委託介面",
        )
        if hit is None:
            if not self.nav.return_to_main():
                return "未回到母港"
            self.device.tap(*POS["main_shortcut_tab"], label="展開左側快捷欄")
            self.device.sleep(1.0)
            hit = self.nav.find_and_tap(
                keywords=KW["commission_tab"],
                roi=(0, 80, 480, 620),
                timeout=4.0,
                label="快捷欄委託",
            )
            if hit is None:
                return "未找到委託入口"

        self.device.sleep(1.8)
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.nav.is_battle_menu(chk_img, chk_boxes) or self.nav.is_main_page(chk_img, chk_boxes):
            logger.warning("點擊委託入口後仍停留在出擊頁/母港，中止委託任務避免誤點")
            self.nav.save_debug_screenshot("commission_enter_failed", chk_img)
            return "未進入委託頁"
        claimed = 0
        dispatched = 0

        # Step A: 收取所有已完成委託（日常 + 緊急頁籤皆檢查）
        for tab_kw in (KW["commission_daily"], KW["commission_urgent"]):
            tab = self.vision.ocr.find_first(self.nav.capture(), tab_kw, roi=(0, 80, 320, 480))
            if tab:
                self.device.tap(tab.cx, tab.cy, label=f"切換委託頁籤-{tab.text}")
                self.device.sleep(0.9)
            for _ in range(5):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                if self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(0.8)
                    continue
                done_btn = self.vision.ocr.find_first(img, ("已完成", "領取"), roi=(260, 100, 1260, 690), boxes=None)
                if done_btn is None:
                    break
                self.device.tap(done_btn.cx, done_btn.cy, label="收取已完成委託")
                self.device.sleep(1.4)
                for _ in range(3):
                    self.device.tap(*POS["safe_blank"], label="跳過委託結算")
                    self.device.sleep(0.75)
                claimed += 1

        # Step B: 掃描緊急與每日委託，依評分規則挑選最佳委託派遣
        for _ in range(4):
            img = self.nav.capture()
            # 實機右上角顯示「可派出艦隊 4/4」（剩餘空位/總欄位）：0/4 才代表已滿！
            ratio = self.vision.ocr.read_ratio(img, (820, 15, 1180, 90))
            if ratio and ratio[1] > 0 and ratio[0] <= 0:
                logger.info("可派出艦隊已用盡（%d/%d），結束派遣", ratio[0], ratio[1])
                break

            best_choice = self._find_best_commission_across_tabs(rules)
            if best_choice is None:
                logger.info("沒有找到符合條件的可派遣空閒委託")
                break

            tab_is_urgent, tap_x, tap_y, card_text, score, is_major = best_choice
            logger.info(
                "選中最佳委託（分數=%d，限時=%s，高階=%s）：%s",
                score,
                tab_is_urgent,
                is_major,
                card_text[:40],
            )
            self.device.tap(tap_x, tap_y, label="點擊目標委託卡片")
            self.device.sleep(1.3)

            if self._dispatch_commission_fleet(is_major=is_major, rules=rules):
                dispatched += 1
            else:
                self.device.tap(*POS["top_back"], label="取消委託詳情")
                self.device.sleep(1.0)
                break

        return f"領取{claimed}/派遣{dispatched}"

    def _find_best_commission_across_tabs(
        self,
        rules: dict[str, Any],
    ) -> tuple[bool, int, int, str, int, bool] | None:
        """掃描緊急委託與日常委託列表，找出評分最高的未進行中委託."""
        best: tuple[bool, int, int, str, int, bool] | None = None
        tabs = [(True, KW["commission_urgent"]), (False, KW["commission_daily"])]

        for is_urgent, tab_kw in tabs:
            img0 = self.nav.capture()
            tab_btn = self.vision.ocr.find_first(img0, tab_kw, roi=(0, 80, 320, 500))
            if tab_btn:
                self.device.tap(tab_btn.cx, tab_btn.cy, label=f"檢視{'限時' if is_urgent else '日常'}委託")
                self.device.sleep(1.0)

            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(150, 90, 1250, 690))
            cards = group_commission_cards(boxes)

            for row, card_cy in cards:
                row_text = " ".join(b.text for b in row)
                if text_matches(row_text, ("進行中", "剩餘時間", "已完成")):
                    continue
                is_commission_card = text_matches(
                    row_text,
                    (
                        "前往", "小時", "委託", "科研", "石油", "物資", "家具", "魔方",
                        "自主", "護航", "資源開發", "戰術研發", "OIL", "EXP", "MISSION", "機率獲取",
                    ),
                ) or re.search(r"\d{2}:\d{2}:\d{2}", row_text) is not None
                if not is_commission_card:
                    continue
                sc, is_major = score_commission_card(row_text, is_urgent=is_urgent, rules=rules)
                # 點擊卡片右側「前往」或卡片中央
                go_box = next((b for b in row if text_matches(b.text, ("前往",))), None)
                tx = go_box.cx if go_box else 640
                ty = go_box.cy if go_box else card_cy
                cand = (is_urgent, tx, ty, row_text, sc, is_major)
                if best is None or sc > best[4]:
                    best = cand

        # 若最佳結果位於另一個頁籤，先切回該頁籤
        if best is not None:
            target_kw = KW["commission_urgent"] if best[0] else KW["commission_daily"]
            tab_btn = self.vision.ocr.find_first(self.nav.capture(), target_kw, roi=(0, 80, 320, 500))
            if tab_btn:
                self.device.tap(tab_btn.cx, tab_btn.cy, label="切回最佳委託頁籤")
                self.device.sleep(0.9)
        return best

    def _dispatch_commission_fleet(self, *, is_major: bool, rules: dict[str, Any]) -> bool:
        """
        執行委託編隊與出發：
        - 高階科研委託優先按「上次隊伍」
        - 若隊伍中有人達到設定等級（預設 125 等）自動點該船位換成未滿等艦船
        """
        use_last = bool(rules.get("major_use_last_fleet", True))
        swap_lv = int(rules.get("major_swap_max_level", 125))

        picked_fleet = False
        if is_major and use_last:
            last_btn = self.nav.find_and_tap(
                template_name="btn_commission_last_fleet",
                keywords=KW["commission_last_fleet"],
                timeout=2.5,
                label="選用上次隊伍",
            )
            if last_btn:
                picked_fleet = True
                self.device.sleep(1.0)

        if not picked_fleet:
            rec = self.nav.find_and_tap(
                template_name="btn_commission_recommend",
                keywords=KW["commission_recommend"],
                timeout=3.5,
                label="一鍵推薦委託編隊",
            )
            if rec is None:
                return False
            self.device.sleep(1.0)

        # 檢查編隊中是否有艦船達 125 等（僅於高階/經驗委託啟用換人）
        if is_major and swap_lv > 0:
            self._swap_max_level_ships_in_commission(swap_lv)

        start = self.nav.find_and_tap(
            template_name="btn_commission_start",
            keywords=KW["commission_start"],
            timeout=3.5,
            label="開始委託",
        )
        if start is None:
            return False
        self.device.sleep(1.0)

        img2 = self.nav.capture()
        boxes2 = self.vision.ocr.scan(img2)
        danger = detect_dialog_gem_danger(img2, boxes2, self.vision)
        if danger is not None:
            logger.warning("委託確認彈窗觸發零鑽石防護（%s），立即取消！", danger)
            cancel = self.vision.ocr.find_first(img2, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes2)
            if cancel:
                self.device.tap(cancel.cx, cancel.cy, label="取消危險委託彈窗")
            return False
        conf = self.vision.ocr.find_first(img2, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes2)
        if conf:
            self.device.tap(conf.cx, conf.cy, label="確認開始委託")
            self.device.sleep(1.0)
        return True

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
        # 新版 UI：生活區 -> 學院 (230, 470) -> 戰術學院 (784, 150)
        if not self._open_living_area_subpage(KW["living_academy"], "學院", fallback_pos=POS["living_academy"]):
            return "未找到學院入口"
        self.device.sleep(1.8)
        hit_tac = self.nav.find_and_tap(
            template_name="btn_academy_tactical",
            keywords=KW["tactical_class"],
            fallback_pos=POS["academy_tactical"],
            timeout=4.5,
            label="進入戰術學院",
        )
        if hit_tac is None:
            return "未找到戰術學院"

        self.device.sleep(1.8)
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
            candidates = build_tactical_grid_candidates(boxes)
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
            logger.info("未偵測到明確教科書列表，嘗試直接確認既有預設技能書")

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
        dorm_chk = self.nav.capture()
        dorm_boxes = self.vision.ocr.scan(dorm_chk)
        if self.nav.handle_common_popups(dorm_chk, dorm_boxes):
            self.device.sleep(1.0)
            dorm_chk = self.nav.capture()
            dorm_boxes = self.vision.ocr.scan(dorm_chk)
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
                    break

            self.device.tap(*POS["safe_blank"], label="關閉食物視窗")

        return f"{used_food}x{fed}"

    # ------------------------------------------------------------------
    # 4. 大艦隊（後勤白名單優先 / 黑名單禁交 + 艦隊作戰）
    # ------------------------------------------------------------------
    def _run_guild(self, rules: dict[str, Any]) -> str:
        logger.info("【每日例行】開始依白名單/黑名單規則檢查大艦隊...")
        if not self.nav.return_to_main():
            return "未回到母港"
        hit = self.nav.find_and_tap(
            template_name="btn_main_guild",
            keywords=KW["guild_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_guild"],
            timeout=5.0,
            label="進入大艦隊",
        )
        if hit is None:
            return "未找到大艦隊"
        self.device.sleep(2.0)

        priority_list = list(rules.get("submit_priority") or ["物資", "T1", "一般部件"])
        blacklist = list(rules.get("submit_blacklist") or ["石油", "T3", "魔方", "心智"])
        actions = 0

        logistics = self.nav.find_and_tap(
            keywords=KW["guild_logistics"],
            roi=(0, 380, 150, 540),
            fallback_pos=POS["guild_logistics_tab"],
            timeout=4.0,
            label="大艦隊後勤",
        )
        if logistics:
            self.device.sleep(1.3)
            # 先收免費補給領獎
            for _ in range(2):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                if self.nav.handle_common_popups(img, boxes):
                    continue
                claim = self.vision.ocr.find_first(img, ("領取", "一鍵領取"), boxes=boxes)
                if claim is None:
                    break
                self.device.tap(claim.cx, claim.cy, label="領取大艦隊補給")
                self.device.sleep(1.1)
                actions += 1

            # 篩選後勤提交任務：排除黑名單，優先點白名單
            for _ in range(3):
                img = self.nav.capture()
                full_boxes = self.vision.ocr.scan(img)
                if self.nav.handle_common_popups(img, full_boxes):
                    self.device.sleep(0.8)
                    continue
                boxes = [b for b in full_boxes if 140 <= b.cx <= 1220 and 140 <= b.cy <= 640]
                submit_btns = self.vision.ocr.find_all(img, ("提交", "捐獻"), boxes=boxes)
                if not submit_btns:
                    break

                best_btn = None
                best_score = -1
                best_desc = ""
                for sbtn in submit_btns:
                    # 收集按鈕同列附近（y ± 75px）的文字作為該提交項目描述
                    nearby_text = " ".join(
                        b.text for b in boxes if abs(b.cy - sbtn.cy) <= 75 and b.cx <= sbtn.cx + 120
                    )
                    sc = score_guild_submission(nearby_text, priority_list, blacklist)
                    if sc is None:
                        logger.info("大艦隊後勤略過黑名單項目：%s", nearby_text[:40])
                        continue
                    if sc > best_score:
                        best_score = sc
                        best_btn = sbtn
                        best_desc = nearby_text

                if best_btn is None:
                    logger.info("大艦隊後勤所有提交項皆屬黑名單，已安全跳過")
                    break

                logger.info("大艦隊後勤提交允許項目（權重=%d）：%s", best_score, best_desc[:40])
                self.device.tap(best_btn.cx, best_btn.cy, label="大艦隊後勤提交")
                self.device.sleep(1.1)
                conf = self.nav.find_and_tap(keywords=KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], timeout=2.0, label="確認後勤提交")
                if conf:
                    self.device.sleep(0.9)
                actions += 1

        if rules.get("do_guild_operation", True):
            op = self.nav.find_and_tap(
                keywords=KW["guild_operation"],
                roi=(0, 580, 150, 715),
                fallback_pos=POS["guild_operation_tab"],
                timeout=3.5,
                label="大艦隊作戰",
            )
            if op:
                self.device.sleep(1.5)
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                self.nav.handle_common_popups(img, boxes)
                btn = self.vision.ocr.find_first(img, ("領取", "派遣", "參加", "出擊"), boxes=boxes)
                if btn:
                    self.device.tap(btn.cx, btn.cy, label="大艦隊作戰操作")
                    self.device.sleep(1.2)
                    actions += 1

        return f"操作{actions}次"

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

        claimed = 0
        for _ in range(5):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue
            btn = self.vision.find_button(
                img,
                template_name="btn_claim_all",
                keywords=KW["claim_all"],
                ocr_boxes=boxes,
            )
            if btn is None:
                break
            self.device.tap(btn.cx, btn.cy, label="一鍵領取任務獎勵")
            self.device.sleep(1.5)
            self.device.tap(*POS["safe_blank"], label="關閉任務獎勵彈窗")
            self.device.sleep(0.8)
            claimed += 1

        return f"領取{claimed}批"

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
