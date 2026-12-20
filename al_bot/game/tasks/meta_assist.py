"""世界頻道 / 餘燼信標 META 支援刷取模組：
- 預設 15 等（最高等）直接秒選開打
- 不設最低等級限制（新 META 初期即使只有 Lv.1 / Lv.3 / Lv.5 也會在等待視窗結束後選最高等開打）
- 等待觀察視窗（wait_window_sec 秒）內持續刷新追蹤最高等級目標
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

from al_bot.game.constants import KW, POS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.meta_assist")

DEFAULT_INSTANT_PICK_LEVEL = 15


@dataclass(frozen=True)
class MetaCandidate:
    level: int
    text: str
    cx: int
    cy: int


def parse_meta_level(text: str) -> int | None:
    """解析 META 信標等級（1~15），例如 Lv.15 / LV5 / 3級."""
    m = re.search(r"(?:lv\.?\s*|等級\s*)(\d{1,2})", text, flags=re.IGNORECASE)
    if m:
        lv = int(m.group(1))
        if 1 <= lv <= 15:
            return lv
    m2 = re.search(r"\b(1[0-5]|[1-9])\s*[級级]", text)
    if m2:
        return int(m2.group(1))
    return None


def pick_best_meta_candidate(
    candidates: list[MetaCandidate],
    *,
    instant_pick_level: int = DEFAULT_INSTANT_PICK_LEVEL,
) -> tuple[MetaCandidate | None, bool]:
    """
    從當前畫面候選清單選出等級最高的 META 支援目標（不設最低等級限制）：
    - 只要存在 >= 15 等，回傳 (target, True) 立即秒選開打
    - 否則回傳畫面上等級最高者 (target, False)，即使初期只有 Lv.1/3/5 也能選出最高等
    """
    if not candidates:
        return None, False
    best = max(candidates, key=lambda c: c.level)
    return best, best.level >= instant_pick_level


class MetaAssistTask(BaseTask):
    """世界頻道餘燼信標 META 支援自動刷取（每日 3 次）."""

    task_id = "meta_assist"
    display_name = "世界頻道 META 支援"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("meta_assist", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過 META 支援")

        max_assists = max(1, min(3, int(cfg.get("max_assists_per_run", 3))))
        # 秒選等級預設鎖定最高 15 等，不設最低等級門檻
        instant_lv = DEFAULT_INSTANT_PICK_LEVEL
        wait_window = max(3, int(cfg.get("wait_window_sec", 20)))
        refresh_interval = max(1.5, float(cfg.get("refresh_interval_sec", 3.0)))

        logger.info(
            "開始執行【世界頻道 META 支援】：等待擇高視窗 %d 秒（遇 Lv.%d 直接秒選，無最低等級限制）",
            wait_window,
            instant_lv,
        )

        if not self._enter_meta_assist_list():
            return TaskResult(self.display_name, False, "無法進入餘燼信標支援列表")

        cleared = 0
        for assist_idx in range(max_assists):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)

            if self.vision.ocr.find_first(img, ("0/3", "今日次數已用完", "無剩餘次數"), boxes=boxes) is not None:
                logger.info("今日 META 支援次數已用完（0/3），結束")
                break

            logger.info("第 %d/%d 次 META 搜尋：開啟 %d 秒擇高視窗...", assist_idx + 1, max_assists, wait_window)
            target = self._wait_and_pick_highest_meta(
                instant_pick_level=instant_lv,
                wait_window_sec=wait_window,
                refresh_interval_sec=refresh_interval,
            )
            if target is None:
                logger.info("等待視窗內未發現任何可支援之 META 目標，結束本次搜尋")
                break

            logger.info("選定 META 支援目標：Lv.%d（%s），準備開打！", target.level, target.text[:30])
            self.device.tap(target.cx, target.cy, label=f"選取Lv{target.level}META")
            self.device.sleep(1.2)

            fight_btn = self.nav.find_and_tap(
                keywords=KW["meta_fight"],
                timeout=4.0,
                label="META支援出擊",
            )
            if fight_btn is None:
                continue
            self.device.sleep(1.4)

            go2 = self.nav.find_and_tap(
                keywords=("出擊", "開始作戰", "立刻前往"),
                roi=(820, 480, 1270, 715),
                timeout=3.5,
                label="META確認出擊",
            )
            if go2:
                if self.nav.wait_battle_finish(timeout_sec=180):
                    cleared += 1
                    self.device.sleep(2.0)

        self.nav.return_to_main()
        summary = f"世界頻道 META 支援完成，共協助 {cleared} 次"
        logger.info(summary)
        return TaskResult(self.display_name, True, summary, actions=cleared, details={"cleared": cleared})

    def _enter_meta_assist_list(self) -> bool:
        if not self.nav.open_battle_menu():
            return False

        meta_btn = self.nav.find_and_tap(
            template_name="btn_meta_entry",
            keywords=KW["meta_entry"],
            timeout=3.5,
            label="進入餘燼信標",
        )
        if meta_btn is None:
            self.nav.find_and_tap(
                template_name="btn_battle_opsi",
                keywords=KW["opsi_entry"],
                fallback_pos=POS["battle_opsi"],
                timeout=4.0,
                label="經大型作戰找META",
            )
            self.device.sleep(2.5)
            meta_btn = self.nav.find_and_tap(
                template_name="btn_meta_entry",
                keywords=KW["meta_entry"],
                timeout=5.0,
                label="大世界餘燼信標",
            )
            if meta_btn is None:
                return False

        self.device.sleep(1.8)
        self.nav.find_and_tap(
            template_name="btn_meta_assist_tab",
            keywords=KW["meta_assist_list"],
            fallback_pos=POS["meta_assist_tab"],
            timeout=4.0,
            label="切換META支援列表",
        )
        self.device.sleep(1.4)
        return True

    def _scan_meta_candidates(self) -> list[MetaCandidate]:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img, roi=(100, 120, 1240, 620))
        candidates: list[MetaCandidate] = []
        for b in boxes:
            lv = parse_meta_level(b.text)
            if lv is None:
                continue
            nearby = " ".join(x.text for x in boxes if abs(x.cy - b.cy) <= 45)
            if text_matches(nearby, ("已結束", "已討伐", "已完成")):
                continue
            candidates.append(MetaCandidate(level=lv, text=nearby, cx=b.cx, cy=b.cy))
        return candidates

    def _wait_and_pick_highest_meta(
        self,
        *,
        instant_pick_level: int,
        wait_window_sec: int,
        refresh_interval_sec: float,
    ) -> MetaCandidate | None:
        deadline = time.time() + wait_window_sec
        best_seen: MetaCandidate | None = None

        while True:
            cands = self._scan_meta_candidates()
            cur_best, is_instant = pick_best_meta_candidate(
                cands,
                instant_pick_level=instant_pick_level,
            )
            if cur_best is not None:
                if best_seen is None or cur_best.level > best_seen.level:
                    best_seen = cur_best
                    logger.info("視窗內發現目前最高 META 目標：Lv.%d", cur_best.level)
                if is_instant:
                    logger.info("偵測到最高級 Lv.%d，立刻秒選開打！", cur_best.level)
                    return cur_best

            if time.time() >= deadline:
                if cur_best is not None:
                    return cur_best
                return best_seen

            ref = self.vision.ocr.find_first(self.nav.capture(), KW["meta_refresh"], roi=(800, 520, 1270, 715))
            if ref:
                self.device.tap(ref.cx, ref.cy, label="刷新META列表")
            else:
                self.device.tap(*POS["meta_refresh_btn"], label="刷新META(預設位)")
            self.device.sleep(refresh_interval_sec)
