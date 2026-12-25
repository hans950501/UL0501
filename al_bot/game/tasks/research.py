"""軍部研究室（科研）自訂拖曳排序模組：
玩家可於 Web 控制台自由拖曳以下項目之優先執行順序與啟用狀態：
- rainbow_project : 彩色科研項目（UL / 彩底 / 0.5h 彩）
- ur_ship         : 彩船研究（決戰方案 DR 定向 / 彩船）
- ssr_ship        : 金船研究（最高方案 PR 定向 / 金船）
- free_coin       : 不耗素材可拿金幣 / 免費基礎研究
- equipment_project: 裝備圖紙研究（裝備研發 / Q 系列）
- coin_project    : 一般消耗物資研究
- cube_project    : 消耗心智魔方研究（H 系列）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS
from al_bot.game.screen import Screen, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.research")

# 實機校準軍部科研室 5 張科研項目卡（1280x720 座標）
RESEARCH_CARD_ROIS: list[tuple[int, int, int, int]] = [
    (80, 130, 278, 585),
    (300, 100, 505, 615),
    (520, 70, 755, 645),
    (760, 100, 972, 615),
    (990, 130, 1200, 585),
]

DEFAULT_PRIORITY_ORDER: list[str] = [
    "rainbow_project",
    "ur_ship",
    "free_coin",
    "ssr_ship",
    "equipment_project",
    "coin_project",
    "cube_project",
]


@dataclass(frozen=True)
class ResearchCandidate:
    index: int
    text: str
    rarity: str  # "rainbow" | "gold" | "purple" | "blue" | "unknown"
    cx: int
    cy: int


# 卡片編號開頭就是遊戲的科研種類；編號讀不清楚時用種類名稱判斷
_SERIES_NAMES: tuple[tuple[str, str], ...] = (
    ("H", "魔方解析"), ("D", "定向研發"), ("Q", "艦裝解析"), ("E", "試驗品募集"),
    ("C", "基礎研究"), ("G", "資金募集"), ("T", "研究委託"), ("B", "數據收集"),
)


def research_series(text: str) -> str:
    """科研種類的英文代號（H/D/Q/E/C/G/T/B）。不能用關鍵字「D-」去比：正規化會去掉「-」，「AWARD」也會符合."""
    for letter, name in _SERIES_NAMES:
        if text_matches(text, (name,)):
            return letter
    m = re.search(r"(?<![A-Z0-9])([A-Z])\s*-\s*\d{2,3}", text.upper())
    return m.group(1) if m else ""


def research_coin_cost(boxes: list[Any]) -> tuple[int, int] | None:
    """科研詳情「研發消耗」裡物資的 (持有, 需要)；魔方的需要量是個位數，不會誤認."""
    for b in boxes:
        m = re.search(r"(\d{1,6})\s*/\s*(\d{3,5})$", b.text.strip())
        if m and 780 <= b.cx <= 1120 and 400 <= b.cy <= 485:
            return int(m.group(1)), int(m.group(2))
    return None


def research_costs(boxes: list[Any]) -> list[tuple[int, int]]:
    """科研詳情「研發消耗」每一格的 (持有, 需要)，例如物資「21396/6000」；不用交東西時是空的."""
    found = []
    for b in boxes:
        m = re.search(r"(\d{1,7})\s*/\s*(\d{1,5})$", b.text.strip())
        if m and 780 <= b.cx <= 1240 and 400 <= b.cy <= 485:
            found.append((int(m.group(1)), int(m.group(2))))
    return found


def has_cost_icon(img: np.ndarray) -> bool:
    """「研發消耗」中間那格有沒有放東西；空格只有暗色外框."""
    return float(img[405:465, 926:986].mean()) >= 95  # 實機：空格約 73，有東西約 160


def read_research_costs(ocr: Any, img: np.ndarray, boxes: list[Any]) -> tuple[list[tuple[int, int]], bool]:
    """回傳 (要交的東西, 是否看清楚了)；不夠時的紅色小字常漏讀（實機 1/20），要放大再讀."""
    costs = research_costs(boxes)
    if costs or not has_cost_icon(img):
        return costs, True
    crop = cv2.resize(img[446:480, 906:1006], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    for b in ocr.scan(crop):
        m = re.search(r"(\d{1,7})\s*/\s*(\d{1,5})$", b.text.strip())
        if m:
            return [(int(m.group(1)), int(m.group(2)))], True
    return [], False


def research_codes(boxes: list[Any]) -> set[str]:
    """畫面上五張卡的編號，用來確認刷新後真的換了一批."""
    found = (re.search(r"([A-Z0])-(\d{2,3})", b.text.upper()) for b in boxes if 260 <= b.cy <= 330)
    return {m.group(2) for m in found if m}


def research_card_key(text: str) -> str:
    """認卡片用的編號（例如 T-018）；卡片會轉動、同一張每次讀到的文字順序不同，不能用整段文字比."""
    m = re.search(r"([A-Z0])\s*-\s*(\d{2,3})", text.upper())
    return f"{research_series(text) or m.group(1)}-{m.group(2)}" if m else text


def classify_research_project(cand: ResearchCandidate, cfg: dict[str, Any]) -> str:
    """將軍部研究室卡片歸類至標準科研類型 ID."""
    text = cand.text
    series = research_series(text)
    ur_kws = list(
        cfg.get("ur_ship_keywords")
        or ["腓特烈", "吾妻", "德雷克", "埃吉爾", "白龍", "普利茅斯", "布雷斯特", "決戰方案", "海上傳奇", "DR"]
    )
    ssr_kws = list(
        cfg.get("ssr_ship_keywords")
        or ["定向", "最高方案", "PR", "君主", "羅恩", "柴郡", "安克雷奇", "哈爾濱", "普利茅斯"]
    )

    # 1. 彩色科研（彩框 / UL / 半小時彩）
    if cand.rarity == "rainbow" or text_matches(text, ("UL-", "0.5小時", "30分鐘", "彩項目")):
        return "rainbow_project"

    # 2. 消耗魔方類（H 系列 / 魔方解析）
    if series == "H" or text_matches(text, ("心智魔方", "魔方")):
        return "cube_project"

    # 3. 彩船研發（DR / 決戰方案 / 彩船名）
    if series in ("D", "") and text_matches(text, ur_kws):
        return "ur_ship"

    # 4. 免費 / 不消耗素材且拿金幣或基礎研究（含 T- 研究委託、C- 基礎研究、B- 數據收集）
    # G 系列「資金募集」要花 1500~6000 物資，屬於下面的一般消耗物資研究
    if series in ("T", "C", "B") or text_matches(text, ("免費", "無消耗")):
        return "free_coin"

    # 5. 金船研發（PR / 定向研發 / 金船名）
    if series == "D" or (not series and text_matches(text, ssr_kws)):
        return "ssr_ship"

    # 6. 裝備圖紙研究（Q 系列 / 裝備 / 艦裝解析）
    if series == "Q" or text_matches(text, ("裝備", "艦裝", "圖紙")):
        return "equipment_project"

    # 7. 其他一般物資研究
    return "coin_project"


def score_research_project(cand: ResearchCandidate, cfg: dict[str, Any]) -> int:
    """
    嚴格依照使用者拖曳排序的 `priority_order` 與 `disabled_types` 計分：
    - 位於 `disabled_types` 的項目回傳 -9999（不選）
    - 越靠前的類型分數越高（10000 - rank * 1000），同類型再依品質框色微調
    """
    order: list[str] = list(cfg.get("priority_order") or DEFAULT_PRIORITY_ORDER)
    disabled: set[str] = set(cfg.get("disabled_types") or [])

    proj_type = classify_research_project(cand, cfg)
    if proj_type in disabled:
        return -9999

    rank = order.index(proj_type) if proj_type in order else len(order)
    rarity_tiebreak = {"rainbow": 400, "gold": 300, "purple": 200, "blue": 100}.get(cand.rarity, 0)
    return 10000 - rank * 1000 + rarity_tiebreak


def unmet_condition(boxes: list[Any]) -> str | None:
    """科研詳情上還沒達成的「研發完成條件」，例如「通關第8章及後續任意主線關卡5次(0/5)」；沒有條件或已達成回傳 None."""
    title = find_text(boxes, ("研發完成條件",))
    if title is None:
        return None
    for b in boxes:
        m = re.search(r"[(（]\s*(\d+)\s*/\s*(\d+)\s*[)）]", b.text)
        if m and b.cx >= 780 and 10 <= b.cy - title.cy <= 80 and int(m.group(1)) < int(m.group(2)):
            return b.text.strip()
    return None


def count_finished_queue_items(boxes: list[Any]) -> int:
    """隊列詳情裡「有項目、但狀態不是進行中/等待進行」的格數，就是可領獎的數量."""
    items = sum(1 for b in boxes if 310 <= b.cy <= 370 and text_matches(b.text, ("項目",)))
    active = sum(1 for b in boxes if b.cy >= 480 and text_matches(b.text, ("進行中", "等待進行")))
    done = sum(1 for b in boxes if b.cy >= 480 and text_matches(b.text, ("已完成", "研發完成")))
    return max(done, items - active, 0)


class ResearchTask(BaseTask):
    """軍部研究室自動收發科研委託."""

    task_id = "research"
    display_name = "軍部研究室（科研）"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("research", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過軍部研究室")

        logger.info("開始執行【軍部研究室（科研）】...")
        popups_before = self.nav.reward_popups
        if not self._enter_research_lab():
            return TaskResult(self.display_name, False, "無法進入軍部研究室")

        # 完成的科研會在進門時直接跳獎勵窗，導航途中就關掉了，也要算進領取數
        claimed = self.nav.reward_popups - popups_before
        claimed += self._claim_completed_research()
        queue_claimed, queue_full = self._check_research_queue()
        claimed += queue_claimed

        # 隊列 5/5 時研究室本身仍可再研發 1 項；隊列沒滿就一直補到滿為止
        started: list[str] = []
        self._failed_cards: set[str] = set()
        self._refresh_tried = False
        self._blocked_by: str | None = None
        allow_refresh = bool(cfg.get("use_free_refresh", True))
        for _ in range(7):
            picked, joined = self._select_and_start_best(cfg, allow_refresh=allow_refresh, queue_full=queue_full)
            if not picked:
                break
            started.append(picked)
            if not joined:
                break  # 沒進隊列的項目會占住研究室，不能再開下一項
            _, queue_full = self._check_research_queue()
        self.nav.return_to_main()
        summary = (
            f"軍部研究室完成：領取 {claimed} 項、新啟動 {'、'.join(started) if started else '無'}"
            f"{'（隊列 5/5）' if queue_full else ''}"
            f"{f'；研究室被一項科研占住，要先達成：{self._blocked_by}' if self._blocked_by else ''}"
        )
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=claimed + len(started),
            details={"claimed": claimed, "started": started},
        )

    def _enter_research_lab(self) -> bool:
        # 有完成的科研時，抽屜上的按鈕是「完成」：按了只跳獎勵、還留在抽屜，收完要再按一次才會進去
        for _ in range(4):
            if not self.nav.open_from_drawer(
                ("軍部研究室", "軍部科研室"), {Screen.RESEARCH, Screen.REWARD}, label="軍部研究室"
            ):
                break
            _, _, state = self.nav.look()
            if state.screen is Screen.RESEARCH:
                return True
            for _ in range(5):
                if state.screen is not Screen.REWARD:
                    break
                img, boxes, _ = self.nav.look()
                self.nav.handle_common_popups(img, boxes)  # 會計入領取數
                self.device.sleep(1.0)
                _, _, state = self.nav.look()
            logger.info("已收取抽屜上完成的科研")
        if not self.nav.open_from_main("研發", POS["main_lab"], {Screen.LAB, Screen.RESEARCH}):
            return False
        _, _, state = self.nav.look()
        if state.screen is Screen.RESEARCH:
            return True
        return self.nav.tap_and_expect(
            POS["lab_research_room"], {Screen.RESEARCH}, label="進入軍部科研室"
        ) is not None

    def _claim_completed_research(self) -> int:
        claimed = 0
        for _ in range(3):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.9)
                continue
            done = self.vision.ocr.find_first(img, ("已完成", "研究完成", "領取"), boxes=boxes)
            if done is None:
                break
            self.device.tap(done.cx, done.cy, label="領取完成科研")
            self.device.sleep(1.5)
            for _ in range(3):
                self.device.tap(*POS["safe_blank"], label="關閉科研獎勵")
                self.device.sleep(0.75)
            claimed += 1
        return claimed

    def _check_research_queue(self) -> tuple[int, bool]:
        """點擊左側垂直頁籤進入『隊列詳情』，領取完成獎勵並檢查隊列是否已滿（5/5）."""
        claimed = 0
        is_full = False
        self.device.tap(*POS["research_queue_btn"], label="開啟科研隊列詳情")
        self.device.sleep(1.2)

        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["research_queue_title"], boxes=boxes) is None:
            return 0, False

        # 右側垂直「領取獎勵」按鈕
        # 右側按鈕一直都在（灰色時點了沒反應），所以要真的有完成的格子才點
        finished = count_finished_queue_items(boxes)
        claim_btn = self.vision.ocr.find_first(img, ("領取獎勵", "領取"), roi=(1080, 120, 1280, 620), boxes=boxes)
        if claim_btn is not None and finished:
            self.device.tap(claim_btn.cx, claim_btn.cy, label="領取科研隊列獎勵")
            self.device.sleep(1.4)
            for _ in range(3):
                self.device.tap(*POS["safe_blank"], label="關閉科研隊列獎勵")
                self.device.sleep(0.7)
            claimed += finished
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)

        active_slots = sum(
            1 for b in boxes if text_matches(b.text, ("進行中", "等待進行")) and b.cy >= 480
        )
        logger.info("科研隊列詳情：已佔用 %d/5 格", active_slots)
        if active_slots >= 5:
            is_full = True

        # 返回 5 張科研卡片列表
        self.device.tap(*POS["top_back"], label="返回軍部科研室")
        self.device.sleep(1.2)
        self.nav.wait_for_screen({Screen.RESEARCH}, timeout=6.0)  # 切換動畫有時超過 1 秒，太早看會認不出來
        return claimed, is_full

    def _scan_candidates(self) -> list[ResearchCandidate]:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img, roi=(60, 65, 1220, 650))
        candidates: list[ResearchCandidate] = []
        for idx, roi in enumerate(RESEARCH_CARD_ROIS):
            x1, y1, x2, y2 = roi
            card_boxes = [b for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]
            text = " ".join(b.text for b in card_boxes)
            # 已在隊列中（進行中 / 等待進行）的卡片不可重複選取
            if text_matches(text, ("進行中", "等待進行")):
                continue
            # 同時檢查卡片頂部框色與 AWARD 藍圖框色（D- 定向研發若藍圖為彩框直接判定為彩船研發！）
            rarity = self.vision.classify_rarity_color(img, (x1 + 10, y1 + 10, x2 - 10, y1 + 130))
            award_rarity = self.vision.classify_rarity_color(img, (x1 + 12, 390, (x1 + x2) // 2 + 12, 495))
            if award_rarity == "rainbow" and research_series(text) == "D":
                text = f"{text} 決戰方案"
            if text or rarity != "unknown":
                candidates.append(
                    ResearchCandidate(
                        index=idx,
                        text=text,
                        rarity=rarity,
                        cx=(x1 + x2) // 2,
                        cy=(y1 + y2) // 2,
                    )
                )
        return candidates

    def _select_and_start_best(
        self, cfg: dict[str, Any], *, allow_refresh: bool, queue_full: bool = False
    ) -> tuple[str, bool]:
        """挑最佳科研並開始；回傳 (描述, 是否已加入隊列)，沒有開始則描述為空字串."""
        _, boxes, state = self.nav.look()
        if state.screen is not Screen.RESEARCH:
            logger.warning("目前不在軍部科研室（%s），略過選取", state)
            return "", False
        # 隊列滿時開的項目會顯示「等待進行」，同樣占住研究室
        running = find_text(boxes, ("進行中", "等待進行"), (60, 480, 1220, 640))
        if running is not None:
            if queue_full:
                logger.info("研究室已有進行中的項目且隊列已滿，不需再開")
                return "", False
            # 先把進行中的項目移進隊列，空出研究室
            self.device.tap(running.cx, 350, label="開啟研究室裡的科研")
            self.device.sleep(1.5)
            img, boxes, _ = self.nav.look()
            self._blocked_by = unmet_condition(boxes)
            if self._blocked_by:
                may_stop = cfg.get("stop_condition_projects", False) and not cfg.get("allow_condition_projects", False)
                if may_stop and self._stop_blocked_project(img, boxes):
                    self._blocked_by = ""
                    return self._select_and_start_best(cfg, allow_refresh=allow_refresh, queue_full=queue_full)
                logger.warning("研究室裡的科研還沒達成條件，排不進隊列：%s", self._blocked_by)
                self._close_detail()
                return "", False
            joined = self._join_queue()
            return ("進行中項目", True) if joined else ("", False)

        scored = [
            (score_research_project(c, cfg), classify_research_project(c, cfg), c)
            for c in self._scan_candidates()
            if research_card_key(c.text) not in self._failed_cards
        ]
        if not scored:
            logger.warning("軍部研究室未掃描到可選科研卡片")
            return "", False
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_type, best = scored[0]
        logger.info(
            "科研候選最高分：%d（類型=%s，槽位#%d，品質=%s，內容=%s）",
            best_score, best_type, best.index + 1, best.rarity, best.text[:36],
        )

        # 若最前 3 順位類型都沒出現（分數 < 7500）且今天還能免費刷新，先刷新一次
        if best_score < 7500 and allow_refresh and not self._refresh_tried and self._refresh_projects(boxes):
            return self._select_and_start_best(cfg, allow_refresh=False, queue_full=queue_full)
        if best_score < 0:
            logger.info("畫面上所有科研項目皆被排除，略過啟動")
            return "", False

        self.device.tap(best.cx, best.cy, label=f"選取科研#{best.index + 1}")
        self.device.sleep(1.5)
        img, boxes, _ = self.nav.look()
        if any(b.cy >= 480 and text_matches(b.text, ("拆解", "分解裝備", "拆除")) for b in boxes):
            logger.info("這項科研要拆解裝備才能完成，不選")
            return self._skip_card(best, cfg, queue_full)
        condition = unmet_condition(boxes)
        if condition and not cfg.get("allow_condition_projects", False):
            logger.info("這項科研要另外達成條件（%s），會占住研究室，不選", condition)
            return self._skip_card(best, cfg, queue_full)
        stock = int(cfg.get("material_min_stock", 0))
        costs, clear = read_research_costs(self.vision.ocr, img, boxes)
        logger.info(
            "要交的東西（持有/需要）：%s", "、".join(f"{a}/{b}" for a, b in costs) or ("無" if clear else "讀不出數字")
        )
        if (stock and not clear) or any(own < need for own, need in costs):
            logger.info("要交的東西不夠或讀不出存量，不選")
            return self._skip_card(best, cfg, queue_full)
        low = next((c for c in costs if c[0] < stock), None)
        if low is not None:
            logger.info("這項科研要交的東西只剩 %d 個（需要 %d），低於設定的 %d，不選", low[0], low[1], stock)
            return self._skip_card(best, cfg, queue_full)
        cost, keep = research_coin_cost(boxes), int(cfg.get("coin_min_reserve", 0))
        if cost and keep and cost[0] - cost[1] < keep:
            logger.info("這項科研要 %d 物資，做了會低於保留量 %d（目前 %d），不選", cost[1], keep, cost[0])
            return self._skip_card(best, cfg, queue_full)
        start = find_text(boxes, KW["research_start"], (300, 520, 720, 640))
        if start is None:
            logger.warning("科研詳情裡找不到『確認研發』，略過這一項")
            return self._skip_card(best, cfg, queue_full)
        self.device.tap(start.cx, start.cy, label="確認研發")
        self.device.sleep(1.5)
        if self.nav.confirm_dialogs("開始研發") == "blocked":
            return self._skip_card(best, cfg, queue_full)

        # 開始成功後按鈕會變成『停止研發 / 加入隊列』
        self.device.sleep(0.8)
        _, boxes, _ = self.nav.look()
        if find_text(boxes, ("停止研發",)) is None and find_text(boxes, KW["research_queue_add"]) is None:
            logger.warning("按下確認研發後沒有開始，改試下一項")
            return self._skip_card(best, cfg, queue_full)
        desc = f"槽位#{best.index + 1}({best_type})"
        if queue_full:
            self._close_detail()
            return desc, False
        return desc, self._join_queue()

    def _refresh_projects(self, boxes: list[Any]) -> bool:
        """每日免費刷新。『每日0點後可刷新』這行字不代表今天用過了，所以直接按，以卡片真的換了一批為準."""
        self._refresh_tried = True
        btn = find_text(boxes, KW["research_refresh"], (1100, 640, 1280, 710))
        if btn is None:
            return False
        self.device.tap(btn.cx, btn.cy, label="軍部研究室免費刷新")
        self.device.sleep(1.2)
        if self.nav.confirm_dialogs("刷新科研") == "blocked":
            return False
        self.device.sleep(1.5)
        _, after, state = self.nav.look()
        if state.screen is not Screen.RESEARCH or research_codes(after) == research_codes(boxes):
            logger.info("科研卡片沒有換，今天的免費刷新已用過")
            return False
        logger.info("已使用今天的科研免費刷新")
        return True

    def _skip_card(self, card: ResearchCandidate, cfg: dict[str, Any], queue_full: bool) -> tuple[str, bool]:
        self._failed_cards.add(research_card_key(card.text))
        self._close_detail()
        if len(self._failed_cards) >= 5:
            return "", False
        return self._select_and_start_best(cfg, allow_refresh=False, queue_full=queue_full)

    def _stop_blocked_project(self, img: np.ndarray, boxes: list[Any]) -> bool:
        """
        停掉占住研究室、條件還沒達成的科研（詳情頁要開著）；回傳是否真的停掉。
        遊戲停止後不返還材料，所以進度不是 0 或交過東西的一律不停。
        """
        condition = unmet_condition(boxes) or ""
        button = find_text(boxes, ("停止研發",), (300, 540, 520, 620))
        if button is None or not re.search(r"[(（]\s*0\s*/", condition):
            return False
        if research_costs(boxes) or has_cost_icon(img):
            logger.info("這項科研交過材料，停止不會返還，保留：%s", condition)
            return False
        self.device.tap(button.cx, button.cy, label="停止研發")
        self.device.sleep(1.5)
        shot, dialog, state = self.nav.look()
        if state.screen is not Screen.DIALOG or find_text(dialog, ("終止研發",)) is None:
            logger.warning("按了停止研發，但沒有看到終止研發的確認視窗，不繼續")
            self.nav.cancel_dialog(shot, dialog)
            return False
        if self.nav.confirm_dialogs("終止研發") != "confirmed":
            return False
        self.device.sleep(1.0)
        _, after, _ = self.nav.look()
        if find_text(after, ("停止研發",)) is not None:
            logger.warning("科研沒有停掉")
            return False
        logger.info("已停掉條件沒達成的科研（沒有交過材料）：%s", condition)
        self._close_detail()
        return True

    def _join_queue(self) -> bool:
        """在詳情頁點『加入隊列』；回傳是否真的加入."""
        _, boxes, _ = self.nav.look()
        btn = find_text(boxes, KW["research_queue_add"], (300, 520, 760, 640))
        if btn is None:
            self._close_detail()
            return False
        self.device.tap(btn.cx, btn.cy, label="加入科研隊列")
        self.device.sleep(1.2)
        _, boxes, _ = self.nav.look()
        full = find_text(boxes, KW["research_queue_full"]) is not None
        ok = not full and self.nav.confirm_dialogs("加入隊列") != "blocked"
        self._close_detail()
        return ok

    def _close_detail(self) -> None:
        """關閉科研詳情；詳情開著時會看到『研發消耗』."""
        for _ in range(3):
            _, boxes, _ = self.nav.look()
            if find_text(boxes, ("研發消耗", "研發完成條件")) is None:
                return
            self.device.tap(*POS["safe_blank"], label="關閉科研詳情")
            self.device.sleep(1.0)
