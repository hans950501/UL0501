"""世界頻道 / 餘燼信標 META 支援刷取模組：
- 預設 15 等（最高等）直接秒選開打
- 不設最低等級限制（新 META 初期即使只有 Lv.1 / Lv.3 / Lv.5 也會在等待視窗結束後選最高等開打）
- 打完會回到信標列表，直接接著打；等級不夠高才在列表上換一隻，列表沒得打才回聊天室
- 等待觀察視窗（wait_window_sec 秒）內持續刷新追蹤最高等級目標
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

import cv2

from al_bot.game.constants import KW, POS
from al_bot.game.navigator import detect_dialog_gem_danger, find_confirm_button
from al_bot.game.screen import Screen, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.meta_assist")

DEFAULT_INSTANT_PICK_LEVEL = 15
LIST_LEVEL_ROI = (105, 568, 190, 630)  # 信標列表左下「強度 15」
SELECTED_ROW_TOP, SELECTED_ROW_BOTTOM = 250, 350  # 選中的信標固定停在這一段高度
MAX_LIST_LOOKS = 6  # 在列表上最多往下看幾個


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


def level_from_digits(text: str) -> int | None:
    """「15」「強度15」取結尾數字；讀成 70155 這種不合理的就當作沒讀到."""
    m = re.search(r"(\d+)\D*$", text)
    level = int(m.group(1)) if m and len(m.group(1)) <= 2 else 0
    return level if 1 <= level <= 15 else None


def read_list_level(boxes: list[Any]) -> int | None:
    """信標列表左下角目前選中目標的強度."""
    x1, y1, x2, y2 = LIST_LEVEL_ROI
    found = (level_from_digits(b.text) for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2)
    return next((v for v in found if v is not None), None)


def list_rows(boxes: list[Any]) -> list[tuple[int, int]]:
    """信標列表左側每一列可以點的位置，由上到下（用「世界／好友／大艦隊」來源標籤定位）."""
    rows = [
        (b.cx + 130, b.cy + 25) for b in boxes
        if 70 <= b.cx <= 300 and 80 <= b.cy <= 560 and len(b.norm_text) <= 4
        and text_matches(b.text, ("世界", "好友", "大艦隊"))
    ]
    return sorted(rows, key=lambda r: r[1])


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
        in_list = False  # 人在信標列表：打完一場會直接回到這裡，可以接著打，不必回聊天室重找
        gone = 0  # 在列表上連續撲空幾次
        # 世界頻道的信標很快會被別人打完，撲空就換下一個，所以嘗試次數要比支援次數多
        for attempt in range(max_assists + 7):
            if cleared >= max_assists:
                break
            from_chat = not in_list
            if from_chat:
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
                in_list, gone = True, 0

            img, boxes, _ = self.nav.look()
            left = read_meta_attempts(boxes)
            remain = left if left is not None else remain
            logger.info("META 挑戰次數剩餘：%s", remain)
            if remain == 0:
                break
            # 留在列表上才需要重選；從聊天室挑進來的已經是當時最高等
            if not from_chat and not self._select_best_in_list(instant_lv, skip_current=gone > 0):
                in_list = False
                continue
            _, boxes, _ = self.nav.look()
            if self._fight_selected_meta(boxes):
                cleared += 1
                gone = 0
                if remain is not None:
                    remain -= 1
                in_list = self._back_at_list()
                if remain == 0:
                    break
                continue
            gone += 1
            in_list = gone < 3 and self._back_at_list()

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

    def _read_list_level(self, img: Any, boxes: list[Any]) -> int | None:
        """信標列表左下角的強度（TIER）；字很大又疊著「強度」，整頁辨識讀不準時放大再讀一次."""
        level = read_list_level(boxes)
        if level is not None:
            return level
        x1, y1, x2, y2 = LIST_LEVEL_ROI
        crop = cv2.resize(img[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
        return level_from_digits("".join(b.text for b in self.vision.ocr.scan(crop, min_confidence=0.5)))

    def _select_best_in_list(self, enough_level: int, *, skip_current: bool) -> bool:
        """
        在信標列表選要打的目標：目前這隻夠高就直接用，否則往下逐一看等級，挑最高的。
        新一輪剛開時等級低、血少，打一次就可能被打掉，所以每次開打前都要重看。
        skip_current：目前這隻剛剛打不進去，不再選它。
        """
        img, boxes, state = self.nav.look()
        if state.screen is not Screen.META_LIST:
            return False
        seen: list[int] = [0 if skip_current else self._read_list_level(img, boxes) or 0]
        while seen[-1] < enough_level and len(seen) <= MAX_LIST_LOOKS:
            below = [r for r in list_rows(boxes) if r[1] >= SELECTED_ROW_BOTTOM]
            if not below:
                break
            self.device.tap(*below[0], label="看下一個信標的等級")
            self.device.sleep(1.2)
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.META_LIST:
                return False
            seen.append(self._read_list_level(img, boxes) or 0)
        best = max(seen)
        logger.info("信標列表看到的等級：%s，選 TIER.%d", "、".join(str(v) if v else "?" for v in seen), best)
        if best == 0:
            return False
        # 選中的會停在固定位置，要回到前面看過的就往上點
        for _ in range(len(seen) - 1 - max(i for i, v in enumerate(seen) if v == best)):
            above = [r for r in list_rows(boxes) if r[1] < SELECTED_ROW_TOP]
            if not above:
                break
            self.device.tap(*above[-1], label="回到等級較高的信標")
            self.device.sleep(1.2)
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.META_LIST:
                return False
            if self._read_list_level(img, boxes) == best:
                break
        return True

    def _back_at_list(self) -> bool:
        """打完或沒打成後，關掉結算與獎勵，看是不是回到信標列表."""
        for _ in range(8):
            img, boxes, state = self.nav.look()
            if state.screen is Screen.META_LIST:
                return True
            if state.screen is Screen.FORMATION:
                self.device.tap(*POS["top_back"], label="離開編隊回信標列表")
                self.device.sleep(1.5)
                continue
            if state.screen in (Screen.MAIN, Screen.CHAT):
                return False
            if state.screen is Screen.DIALOG and self.nav.cancel_dialog(img, boxes):
                logger.info("關閉提示視窗（這個信標打不進去）")
            elif not self.nav.handle_common_popups(img, boxes):
                ok = find_confirm_button(boxes)
                if ok is not None and detect_dialog_gem_danger(img, boxes, self.vision) is None:
                    self.device.tap(ok.cx, ok.cy, label="META 結算確認")
            self.device.sleep(1.5)
        return False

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
