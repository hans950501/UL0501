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
from al_bot.game.screen import Screen, find_text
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
    """解析 META 信標等級（1~15），例如 TIER.15 / TIER 15 / Lv.15 / 強度 15 / 3級."""
    m = re.search(r"(?:tier\.?\s*|lv\.?\s*|等級\s*|強度\s*)(\d{1,2})", text, flags=re.IGNORECASE)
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
    # 同等級選最下面（最新）的，被別人打完的機會最小
    best = max(candidates, key=lambda c: (c.level, c.cy))
    return best, best.level >= instant_pick_level


def read_meta_attempts(boxes: list[Any]) -> int | None:
    """讀取信標列表頂部「挑戰次數 3/3」的剩餘次數."""
    for b in boxes:
        if 960 <= b.cx <= 1140 and 10 <= b.cy <= 80:
            m = re.search(r"([0-9])\s*/\s*([0-9])", b.text)
            if m and int(m.group(1)) <= int(m.group(2)):
                return int(m.group(1))
    return None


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

        if not self._enter_meta_chat_or_list():
            return TaskResult(self.display_name, False, "無法進入世界頻道信標/META 支援列表")

        cleared = 0
        remain: int | None = None
        stop_reason = ""
        skipped: set[str] = set()
        # 世界頻道的信標很快會被別人打完，撲空就換下一個，所以嘗試次數要比支援次數多
        for attempt in range(max_assists + 5):
            if cleared >= max_assists:
                break
            if attempt > 0 and not self._enter_meta_chat_or_list():
                stop_reason = "回不到信標頻道"
                break
            logger.info("META 搜尋（已完成 %d/%d）：開啟 %d 秒擇高視窗...", cleared, max_assists, wait_window)
            target = self._wait_and_pick_highest_meta(
                instant_pick_level=instant_lv,
                wait_window_sec=wait_window,
                refresh_interval_sec=refresh_interval,
                skipped=skipped,
            )
            if target is None:
                stop_reason = "等待時間內沒有新的 META 目標"
                break
            skipped.add(target.text)
            logger.info("選定 META 支援目標：TIER.%d（%s）", target.level, target.text[:48])

            if self.nav.tap_and_expect(
                (target.cx, target.cy), {Screen.META_LIST}, label=f"選取TIER{target.level}META", attempts=1
            ) is None:
                logger.info("這個信標打不開（可能已被擊破），換下一個")
                continue
            _, boxes, _ = self.nav.look()
            remain = read_meta_attempts(boxes)
            logger.info("META 挑戰次數剩餘：%s", remain)
            if remain == 0:
                break
            if self._fight_selected_meta(boxes):
                cleared += 1
                if remain is not None:
                    remain -= 1
                    if remain <= 0:
                        break

        self.nav.return_to_main()
        # 今天次數已用完屬於正常結束；一場都沒打又不是因為次數用完，就不能說成功
        success = cleared > 0 or remain == 0
        summary = f"世界頻道 META 支援：協助 {cleared} 次"
        if remain is not None:
            summary += f"，剩餘 {remain} 次"
        if stop_reason and remain != 0:
            summary += f"（{stop_reason}）"
        logger.info(summary)
        return TaskResult(
            self.display_name, success, summary, actions=cleared, details={"cleared": cleared, "remain": remain}
        )

    def _fight_selected_meta(self, boxes: list[Any]) -> bool:
        fight = find_text(boxes, KW["meta_fight"], (880, 600, 1275, 720))
        if fight is None:
            logger.info("信標列表沒有『開始挑戰』按鈕，換下一個目標")
            return False
        if self.nav.tap_and_expect((fight.cx, fight.cy), {Screen.FORMATION}, label="META開始挑戰", attempts=1) is None:
            logger.info("按下開始挑戰後沒有進入編隊（目標可能已被擊破），換下一個")
            return False
        _, boxes, _ = self.nav.look()
        go = find_text(boxes, "出擊", (880, 520, 1275, 720))
        if go is None:
            return False
        self.device.tap(go.cx, go.cy, label="META確認出擊")
        self.device.sleep(1.5)
        if self.nav.confirm_dialogs("META 出擊") == "blocked":
            return False
        return self.nav.wait_battle_finish(timeout_sec=300)

    def _enter_meta_chat_or_list(self) -> bool:
        """母港右下世界頻道跑馬燈 -> 聊天室 -> 『信標』分頁."""
        if not self.nav.return_to_main():
            return False
        if self.nav.tap_and_expect(POS["main_chat_bar"], {Screen.CHAT}, label="開啟世界頻道聊天") is None:
            return False
        _, boxes, _ = self.nav.look()
        tab = find_text(boxes, "信標", (1060, 25, 1165, 70))
        pos = (tab.cx, tab.cy) if tab else POS["chat_beacon_tab"]
        self.device.tap(*pos, label="切換聊天『信標』分頁")
        self.device.sleep(1.2)
        return True

    def _scan_meta_candidates(self) -> list[MetaCandidate]:
        _, boxes, state = self.nav.look()
        if state.screen is not Screen.CHAT:
            return []
        area = [b for b in boxes if 650 <= b.cx <= 1270 and 90 <= b.cy <= 645]
        candidates: list[MetaCandidate] = []
        for b in area:
            lv = parse_meta_level(b.text)
            if lv is None or "META" not in b.text.upper():
                continue
            # 上方約 50px 是發送者名字，連名字一起記才能分辨不同人發的信標
            sender = " ".join(
                x.text for x in area
                if 30 <= b.cy - x.cy <= 70 and x.cx < 1150 and "世界" != x.text.strip()
            )
            text = f"{sender} {b.text}".strip()
            if text_matches(text, ("已結束", "已討伐", "已完成")):
                continue
            candidates.append(MetaCandidate(level=lv, text=text, cx=b.cx, cy=b.cy))
        return candidates

    def _wait_and_pick_highest_meta(
        self,
        *,
        instant_pick_level: int,
        wait_window_sec: int,
        refresh_interval_sec: float,
        skipped: set[str] | None = None,
    ) -> MetaCandidate | None:
        deadline = time.time() + wait_window_sec
        best_seen: MetaCandidate | None = None

        while True:
            cands = [c for c in self._scan_meta_candidates() if c.text not in (skipped or set())]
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
                # 只回傳「現在畫面上」的目標；舊畫面的座標已經捲走，不能再點
                return cur_best

            # 聊天室會自己更新，不需要（也不該）點任何東西
            self.device.sleep(refresh_interval_sec)
