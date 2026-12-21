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

from dataclasses import dataclass
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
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


def classify_research_project(cand: ResearchCandidate, cfg: dict[str, Any]) -> str:
    """將軍部研究室卡片歸類至標準科研類型 ID."""
    text = cand.text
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
    if text_matches(text, ("心智魔方", "魔方解析", "魔方", "H-")):
        return "cube_project"

    # 3. 彩船研發（DR / 決戰方案 / 彩船名）
    if text_matches(text, ur_kws):
        return "ur_ship"

    # 4. 免費 / 不消耗素材且拿金幣或基礎研究（含 T- 研究委託、G- 資金募集）
    if text_matches(text, ("免費", "無消耗", "研究委託", "T-", "基礎研究", "數據收集", "資金募集", "G-")):
        return "free_coin"

    # 5. 金船研發（PR / 定向研發 / 金船名）
    if text_matches(text, ssr_kws) or text_matches(text, ("定向研發", "D-")):
        return "ssr_ship"

    # 6. 裝備圖紙研究（Q 系列 / 裝備 / 艦裝解析）
    if text_matches(text, ("裝備", "艦裝", "艦裝解析", "圖紙", "Q-")):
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


class ResearchTask(BaseTask):
    """軍部研究室自動收發科研委託."""

    task_id = "research"
    display_name = "軍部研究室（科研）"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("research", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過軍部研究室")

        logger.info("開始執行【軍部研究室（科研）】...")
        if not self._enter_research_lab():
            return TaskResult(self.display_name, False, "無法進入軍部研究室")

        claimed = self._claim_completed_research()
        queue_claimed, queue_full = self._check_research_queue()
        claimed += queue_claimed

        if queue_full:
            self.nav.return_to_main()
            msg = f"領取完成 {claimed} 項，目前科研隊列已滿（5/5）"
            logger.info(msg)
            return TaskResult(self.display_name, True, msg, actions=claimed)

        picked = self._select_and_start_best(cfg, allow_refresh=bool(cfg.get("use_free_refresh", True)))
        self.nav.return_to_main()
        summary = f"軍部研究室完成：領取 {claimed} 項、新啟動/加入隊列 {picked or '無'}"
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=claimed + (1 if picked else 0),
            details={"claimed": claimed, "started": picked},
        )

    def _enter_research_lab(self) -> bool:
        if not self.nav.return_to_main():
            return False
        hit = self.nav.find_and_tap(
            template_name="btn_main_lab",
            keywords=KW["research_entry"],
            roi=ROI_REGIONS["bottom_bar"],
            fallback_pos=POS["main_lab"],
            timeout=5.0,
            label="進入研發入口",
        )
        if hit is None:
            return False
        self.device.sleep(1.5)
        lab = self.nav.find_and_tap(
            template_name="btn_research_lab",
            keywords=KW["research_lab"],
            fallback_pos=POS["lab_research_room"],
            timeout=4.5,
            label="進入軍部科研室",
        )
        if lab is None:
            return False
        self.device.sleep(1.8)
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.vision.ocr.find_first(chk_img, ("TASKLIST",), boxes=chk_boxes) is not None:
            logger.warning("目前停留在任務列表(TASKLIST)而非軍部科研室，已中止避免誤點")
            self.nav.save_debug_screenshot("research_wrong_page_tasklist", chk_img)
            return False
        if self.vision.ocr.find_first(chk_img, KW["research_room_markers"], boxes=chk_boxes) is None:
            logger.warning("未確認進入軍部科研室畫面，已中止避免在錯誤頁面盲點")
            self.nav.save_debug_screenshot("research_enter_failed", chk_img)
            return False
        return True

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
        claim_btn = self.vision.ocr.find_first(img, ("領取獎勵", "領取"), roi=(1080, 120, 1280, 620), boxes=boxes)
        if claim_btn is not None:
            self.device.tap(claim_btn.cx, claim_btn.cy, label="領取科研隊列獎勵")
            self.device.sleep(1.4)
            for _ in range(3):
                self.device.tap(*POS["safe_blank"], label="關閉科研隊列獎勵")
                self.device.sleep(0.7)
            claimed += 1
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
            if award_rarity == "rainbow" and text_matches(text, ("定向研發", "D-")):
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

    def _select_and_start_best(self, cfg: dict[str, Any], *, allow_refresh: bool) -> str:
        cands = self._scan_candidates()
        if not cands:
            logger.warning("軍部研究室未掃描到可選科研卡片")
            return ""

        scored = [(score_research_project(c, cfg), classify_research_project(c, cfg), c) for c in cands]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_type, best_cand = scored[0]
        logger.info(
            "科研候選最高分：%d（類型=%s，槽位#%d，品質=%s，內容=%s）",
            best_score,
            best_type,
            best_cand.index + 1,
            best_cand.rarity,
            best_cand.text[:36],
        )

        # 若最前 3 順位類型都沒出現（分數 < 7500）且允許免費刷新，先刷新一次
        if best_score < 7500 and allow_refresh:
            ref = self.nav.find_and_tap(
                keywords=KW["research_refresh"],
                roi=(850, 560, 1265, 710),
                timeout=2.5,
                label="軍部研究室免費刷新",
            )
            if ref:
                self.device.sleep(1.0)
                conf = self.nav.find_and_tap(
                    keywords=KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], timeout=2.0, label="確認刷新科研"
                )
                if conf:
                    self.device.sleep(1.5)
                    return self._select_and_start_best(cfg, allow_refresh=False)

        if best_score < 0:
            logger.info("畫面上所有科研項目皆被排除，略過啟動")
            return ""

        self.device.tap(best_cand.cx, best_cand.cy, label=f"選取科研#{best_cand.index + 1}")
        self.device.sleep(1.2)

        detail_img = self.nav.capture()
        detail_boxes = self.vision.ocr.scan(detail_img)
        if self.nav.handle_common_popups(detail_img, detail_boxes):
            self.device.sleep(0.8)
            detail_img = self.nav.capture()
            detail_boxes = self.vision.ocr.scan(detail_img)

        # 絕不點擊「停止研發」；優先點「加入隊列」（若已選中）或「確認研發」（啟動新項目）
        queue_btn = self.vision.ocr.find_first(detail_img, KW["research_queue_add"], boxes=detail_boxes)
        if queue_btn is not None:
            self.device.tap(queue_btn.cx, queue_btn.cy, label="加入科研隊列")
            self.device.sleep(1.0)
            after_img = self.nav.capture()
            after_boxes = self.vision.ocr.scan(after_img)
            if self.vision.ocr.find_first(after_img, KW["research_queue_full"], boxes=after_boxes) is not None:
                logger.info("科研隊列已滿，無法再加入隊列")
                self.device.tap(*POS["safe_blank"], label="關閉科研詳情")
                return ""
            return f"槽位#{best_cand.index + 1}({best_type},加入隊列)"

        start = self.nav.find_and_tap(
            keywords=KW["research_start"],
            timeout=3.5,
            label="確認研發",
        )
        if start:
            self.device.sleep(1.0)
            conf = self.nav.find_and_tap(
                keywords=KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], timeout=2.5, label="確認開始研究"
            )
            if conf:
                self.device.sleep(1.0)
            return f"槽位#{best_cand.index + 1}({best_type})"
        # 未找到按鈕則安全退出詳情頁，避免卡住
        self.device.tap(*POS["safe_blank"], label="關閉科研詳情")
        return ""
