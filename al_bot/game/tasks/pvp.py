"""演習（PVP）自訂刷取模組：支援保留次數、敵方戰力上限過濾、策略挑選與更換對手."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS
from al_bot.game.screen import Screen, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger

logger = get_logger("task.pvp")

# 演習 4 名對手卡片的水平區間（1280x720）；第 4 張右邊緊接「更換對手」，區間不能超過卡片
PVP_SLOT_X_RANGES: list[tuple[int, int]] = [
    (98, 326),
    (342, 570),
    (586, 814),
    (830, 1058),
]


@dataclass(frozen=True)
class PvpOpponent:
    slot: int
    total_power: int
    rank_score: int
    cx: int
    cy: int


def choose_pvp_opponent(
    opponents: list[PvpOpponent],
    cfg: dict[str, Any],
) -> PvpOpponent | None:
    """
    依自訂條件篩選並排序演習對手：
    - 過濾 total_power <= max_enemy_power
    - opponent_strategy:
        - "lowest_power": 總戰力最低優先（最穩勝）
        - "highest_rank": 排名/積分最高優先
        - "leftmost": 最左側優先
    """
    max_power = int(cfg.get("max_enemy_power", 30000))
    strategy = str(cfg.get("opponent_strategy", "lowest_power")).lower()

    eligible = [op for op in opponents if op.total_power <= max_power]
    if not eligible:
        return None

    if strategy == "highest_rank":
        return max(eligible, key=lambda op: (op.rank_score, -op.total_power))
    if strategy == "leftmost":
        return min(eligible, key=lambda op: op.slot)
    return min(eligible, key=lambda op: op.total_power)


def read_pvp_attempts(boxes: list[Any]) -> int | None:
    """讀取右上角「演習次數 2/10」的剩餘次數."""
    for b in boxes:
        if 1090 <= b.cx <= 1270 and 130 <= b.cy <= 175:
            m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", b.text)
            if m and int(m.group(1)) <= int(m.group(2)):
                return int(m.group(1))
    return None


def green_digits(img: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """只留下綠色數字並放大：演習次數旁邊的斜線花紋會讓「1/10」讀成「/A/10」."""
    x1, y1, x2, y2 = roi
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_not(cv2.inRange(hsv, np.array([35, 60, 110]), np.array([90, 255, 255])))
    big = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def scan_pvp_opponents(boxes: list[Any]) -> list[PvpOpponent]:
    """讀 4 張對手卡的「主力：/先鋒：」兩行；任一行讀不到就不列入（寧可不打也不猜戰力）."""
    opponents: list[PvpOpponent] = []
    for idx, (x1, x2) in enumerate(PVP_SLOT_X_RANGES):
        slot = [b for b in boxes if x1 <= b.cx <= x2]

        def number_at(y1: int, y2: int, low: int, high: int) -> int | None:
            for b in slot:
                m = re.search(r"(\d{1,5})$", b.text.strip())
                if y1 <= b.cy <= y2 and m and low <= int(m.group(1)) <= high:
                    return int(m.group(1))
            return None

        main = number_at(258, 288, 100, 60000)
        vanguard = number_at(290, 318, 100, 60000)
        if main is None or vanguard is None:
            continue
        rank = number_at(335, 385, 1, 99999)
        opponents.append(
            PvpOpponent(
                slot=idx,
                total_power=main + vanguard,
                # 名次數字越小越強；換成「越大越前面」供 highest_rank 策略使用
                rank_score=100000 - rank if rank else 0,
                cx=(x1 + x2) // 2,
                cy=340,
            )
        )
    return opponents


class DailyPvpTask(BaseTask):
    """每日演習自動挑戰模組."""

    task_id = "pvp"
    display_name = "每日演習（PVP）"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("pvp", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過演習")

        reserve = max(0, int(cfg.get("reserve_attempts", 0)))
        allow_refresh = bool(cfg.get("allow_refresh_opponents", True))
        max_refreshes = max(0, int(cfg.get("max_refreshes", 3)))
        logger.info("開始執行【每日演習】，保留次數：%d，戰力上限：%s", reserve, cfg.get("max_enemy_power", 30000))

        if not self._enter_pvp():
            return TaskResult(self.display_name, False, "無法進入演習介面")

        battles = 0
        refreshes_used = 0
        stop_reason = ""
        remain: int | None = None

        for _ in range(20):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.PVP:
                if self.nav.handle_common_popups(img, boxes):
                    self.device.sleep(1.0)
                    continue
                if not self._enter_pvp():
                    stop_reason = f"離開了演習頁（{state}）"
                    break
                continue

            previous = remain
            remain = read_pvp_attempts(boxes)
            if remain is None:
                for b in self.vision.ocr.scan(green_digits(img, (1150, 138, 1225, 166))):
                    m = re.match(r"(\d{1,2})/\d", b.text.strip())
                    # 分母可能讀錯，所以只收「沒打過」或「比上次少 1」這種合理的數字
                    if m and int(m.group(1)) <= 10 and (previous is None or int(m.group(1)) in (previous, previous - 1)):
                        remain = int(m.group(1))
            if remain is None:
                stop_reason = "讀不到演習次數"
                break
            logger.info("目前演習剩餘次數：%d（設定保留：%d）", remain, reserve)
            if remain <= reserve:
                break

            opponents = scan_pvp_opponents(boxes)
            logger.info("對手戰力：%s", "、".join(f"#{o.slot + 1}={o.total_power}" for o in opponents) or "讀不到")
            chosen = choose_pvp_opponent(opponents, cfg)
            if chosen is None:
                if allow_refresh and refreshes_used < max_refreshes and self._refresh_opponents(boxes):
                    refreshes_used += 1
                    logger.info("無符合戰力條件之對手，已第 %d 次更換對手", refreshes_used)
                    continue
                stop_reason = f"沒有戰力低於 {cfg.get('max_enemy_power', 30000)} 的對手"
                break

            logger.info("選中演習對手 #%d（戰力 %d），準備開戰", chosen.slot + 1, chosen.total_power)
            if not self._fight(chosen):
                stop_reason = "演習沒有順利開打或結算逾時"
                break
            battles += 1

        self.nav.return_to_main()
        summary = f"每日演習：戰鬥 {battles} 場"
        if remain is not None:
            summary += f"，最後讀到剩餘 {remain} 次"
        if stop_reason:
            summary += f"，{stop_reason}"
        logger.info(summary)
        return TaskResult(
            self.display_name, not stop_reason, summary, actions=battles, details={"battles": battles, "remain": remain}
        )

    def _fight(self, chosen: PvpOpponent) -> bool:
        if self.nav.tap_and_expect(
            (chosen.cx, chosen.cy), {Screen.PVP_OPPONENT}, label=f"選取演習對手#{chosen.slot + 1}"
        ) is None:
            return False
        _, boxes, _ = self.nav.look()
        start = find_text(boxes, "開始演習", (480, 520, 800, 610))
        if start is None:
            return False
        if self.nav.tap_and_expect((start.cx, start.cy), {Screen.FORMATION}, label="進入演習編隊") is None:
            return False
        _, boxes, _ = self.nav.look()
        go = find_text(boxes, "出擊", (840, 480, 1270, 715))
        if go is None:
            return False
        self.device.tap(go.cx, go.cy, label="演習出擊")
        self.device.sleep(1.5)
        if self.nav.confirm_dialogs("演習出擊") == "blocked":
            return False
        return self.nav.wait_battle_finish(timeout_sec=240)

    def _refresh_opponents(self, boxes: list[Any]) -> bool:
        btn = find_text(boxes, KW["pvp_refresh"], (1070, 330, 1270, 400))
        if btn is None:
            return False
        self.device.tap(btn.cx, btn.cy, label="演習更換對手")
        self.device.sleep(1.2)
        if self.nav.confirm_dialogs("更換對手") == "blocked":
            return False
        self.device.sleep(1.0)
        return True

    def _enter_pvp(self) -> bool:
        if not self.nav.open_battle_menu():
            return False
        _, boxes, _ = self.nav.look()
        hit = find_text(boxes, KW["pvp_entry"], (940, 560, 1200, 715))
        pos = (hit.cx, hit.cy) if hit else POS["battle_pvp"]
        return self.nav.tap_and_expect(pos, {Screen.PVP}, label="進入演習") is not None
