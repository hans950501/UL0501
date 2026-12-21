"""演習（PVP）自訂刷取模組：支援保留次數、敵方戰力上限過濾、策略挑選與更換對手."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger

logger = get_logger("task.pvp")

# 演習 4 名對手卡片的水平區間（1280x720）
PVP_SLOT_X_RANGES: list[tuple[int, int]] = [
    (60, 355),
    (360, 645),
    (650, 935),
    (940, 1235),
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

        for _ in range(10):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                continue

            # 檢查剩餘演習次數（例如 5/10 或 剩餘次數 3）
            ratio = self.vision.ocr.read_ratio(img, (80, 560, 480, 710))
            if ratio is not None:
                remain = ratio[0]
                logger.info("目前演習剩餘次數：%d/%d（設定保留：%d）", remain, ratio[1], reserve)
                if remain <= reserve:
                    break

            opponents = self._scan_opponents(img, boxes)
            chosen = choose_pvp_opponent(opponents, cfg)

            if chosen is None:
                if allow_refresh and refreshes_used < max_refreshes:
                    ref_btn = self.nav.find_and_tap(
                        keywords=KW["pvp_refresh"],
                        roi=(820, 540, 1270, 715),
                        timeout=3.0,
                        label="演習更換對手",
                    )
                    if ref_btn:
                        refreshes_used += 1
                        logger.info("無符合戰力條件之對手，已第 %d 次更換對手", refreshes_used)
                        self.device.sleep(1.5)
                        continue
                logger.info("找不到低於戰力上限 %s 的對手，結束演習", cfg.get("max_enemy_power", 30000))
                break

            logger.info("選中演習對手 #%d（預估戰力 %d），準備開戰", chosen.slot + 1, chosen.total_power)
            self.device.tap(chosen.cx, chosen.cy, label=f"選取演習對手#{chosen.slot + 1}")
            self.device.sleep(1.4)

            start = self.nav.find_and_tap(
                keywords=KW["pvp_start"],
                timeout=4.0,
                label="進入演習編隊",
            )
            if start is None:
                break
            self.device.sleep(1.4)

            # 編隊頁點擊「出擊」
            go = self.nav.find_and_tap(
                keywords=("出擊", "開始演習"),
                roi=(840, 480, 1270, 715),
                timeout=4.0,
                label="演習出擊",
            )
            if go is None:
                break

            if self.nav.wait_battle_finish(timeout_sec=180):
                battles += 1
                self.device.sleep(2.0)
            else:
                break

        self.nav.return_to_main()
        summary = f"每日演習完成，共戰鬥 {battles} 場"
        logger.info(summary)
        return TaskResult(self.display_name, True, summary, actions=battles, details={"battles": battles})

    def _enter_pvp(self) -> bool:
        if not self.nav.open_battle_menu():
            return False
        hit = self.nav.find_and_tap(
            template_name="btn_battle_pvp",
            keywords=KW["pvp_entry"],
            fallback_pos=POS["battle_pvp"],
            timeout=5.0,
            label="進入演習",
        )
        if hit is None:
            return False
        self.device.sleep(2.0)
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.nav.is_battle_menu(chk_img, chk_boxes) or self.nav.is_main_page(chk_img, chk_boxes):
            logger.warning("點擊演習後仍停留在出擊頁/母港，中止演習")
            return False
        return True

    def _scan_opponents(self, img, boxes) -> list[PvpOpponent]:
        """從 4 張演習對手卡片解析各對手的先鋒+主力總戰力與積分."""
        opponents: list[PvpOpponent] = []
        for idx, (x1, x2) in enumerate(PVP_SLOT_X_RANGES):
            slot_boxes = [b for b in boxes if x1 <= b.cx <= x2 and 140 <= b.cy <= 560]
            if not slot_boxes:
                continue
            nums: list[int] = []
            rank_score = 0
            for b in slot_boxes:
                for m in re.findall(r"\d{4,5}", b.text):
                    val = int(m)
                    if 1000 <= val <= 25000:
                        nums.append(val)
                if "積分" in b.text or "排名" in b.text:
                    m_sc = re.search(r"\d+", b.text)
                    if m_sc:
                        rank_score = int(m_sc.group(0))
            # 若讀到先鋒+主力兩組戰力則相加；若讀不到則給預設中間值 15000
            if len(nums) >= 2:
                total_power = nums[0] + nums[1]
            elif len(nums) == 1:
                total_power = nums[0] * 2
            else:
                total_power = 15000
            opponents.append(
                PvpOpponent(
                    slot=idx,
                    total_power=total_power,
                    rank_score=rank_score,
                    cx=(x1 + x2) // 2,
                    cy=340,
                )
            )
        return opponents
