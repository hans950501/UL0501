"""每日困難關卡（Hard Mode）代打模組：支援自由指定章節關卡（如 12-4 / 13-4）刷滿每日 3 次."""

from __future__ import annotations

import re
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger

logger = get_logger("task.daily_hard")


def parse_stage_code(stage: str) -> tuple[int, str]:
    """將關卡字串（如 '12-4' / '13-4'）解析為 (章節整數, 正規化關卡碼)."""
    m = re.search(r"(\d{1,2})\s*[-—_]\s*(\d)", str(stage).strip())
    if not m:
        return 12, "12-4"
    chap = max(1, min(16, int(m.group(1))))
    return chap, f"{chap}-{m.group(2)}"


class DailyHardTask(BaseTask):
    """自動前往指定困難關卡並刷完每日次數."""

    task_id = "daily_hard"
    display_name = "每日困難關卡"

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("daily_hard", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過每日困難關卡")

        target_chap, target_stage = parse_stage_code(str(cfg.get("target_stage", "12-4")))
        max_runs = max(1, min(3, int(cfg.get("max_runs", 3))))
        logger.info("開始執行【每日困難關卡】，目標關卡：%s（最多 %d 次）", target_stage, max_runs)

        if not self._enter_main_campaign_hard(target_chap):
            return TaskResult(self.display_name, False, f"無法導航至困難第 {target_chap} 章")

        # 檢查今日剩餘困難次數
        img = self.nav.capture()
        if self.vision.ocr.find_first(img, ("0/3", "今日次數已用完", "剩餘次數0")) is not None:
            self.nav.return_to_main()
            return TaskResult(self.display_name, True, f"困難 {target_stage} 今日次數已用完（0/3）")

        clears = 0
        for run_idx in range(max_runs):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)

            if self.vision.ocr.find_first(img, ("0/3", "今日次數已用完"), boxes=boxes) is not None:
                logger.info("困難關卡今日剩餘次數為 0，結束")
                break

            # 點選目標關卡（如 12-4）
            stage_hit = self.vision.find_button(
                img,
                template_name=f"hard_stage_{target_stage.replace('-', '_')}",
                keywords=(target_stage, f"{target_stage} 困難"),
                ocr_boxes=boxes,
            )
            if stage_hit is None:
                logger.warning("畫面上未找到關卡 %s，停止困難刷圖", target_stage)
                break

            logger.info("進入困難關卡 %s（第 %d/%d 次）", target_stage, run_idx + 1, max_runs)
            self.device.tap(stage_hit.cx, stage_hit.cy, label=f"選擇困難{target_stage}")
            self.device.sleep(1.5)

            # 點擊「立刻前往」並進入編隊/地圖出擊
            go_btn = self.nav.find_and_tap(
                keywords=KW["stage_go"],
                roi=(600, 420, 1260, 700),
                timeout=4.0,
                label=f"困難{target_stage}立刻前往",
            )
            if go_btn is None:
                break
            self.device.sleep(1.6)

            # 編隊確認頁再點「立刻前往 / 出擊」
            go2 = self.nav.find_and_tap(
                keywords=("立刻前往", "出擊", "前往"),
                roi=(760, 460, 1265, 710),
                timeout=4.0,
                label=f"困難{target_stage}確認出擊",
            )
            if go2 is None:
                break
            self.device.sleep(2.5)

            # 若進圖後未開自律尋敵則嘗試點一次右下自律尋敵，然後等待戰鬥通關
            auto_btn = self.vision.ocr.find_first(
                self.nav.capture(), ("自律尋敵",), roi=ROI_REGIONS["opsi_bottom_right"]
            )
            if auto_btn:
                self.device.tap(auto_btn.cx, auto_btn.cy, label="困難關卡啟動自律")

            if self.nav.wait_battle_finish(timeout_sec=240):
                clears += 1
                self.device.sleep(2.0)
                # 跳出「再次前往」時若還要打下一場可以直接點
                if run_idx + 1 < max_runs:
                    again = self.nav.find_and_tap(keywords=KW["go_again"], timeout=2.5, label="困難再次前往")
                    if again:
                        continue
            else:
                break

        self.nav.return_to_main()
        summary = f"每日困難 {target_stage} 完成，共刷取 {clears} 次"
        logger.info(summary)
        return TaskResult(self.display_name, True, summary, actions=clears, details={"stage": target_stage, "clears": clears})

    def _enter_main_campaign_hard(self, target_chapter: int) -> bool:
        if not self.nav.open_battle_menu():
            return False

        # 進入「主線」
        self.nav.find_and_tap(
            template_name="btn_battle_main",
            keywords=("主線",),
            fallback_pos=POS["battle_main"],
            timeout=4.5,
            label="進入主線關卡",
        )
        self.device.sleep(2.0)

        # 確保切換至「困難」模式（左下常見有「困難」按鈕可切換）
        img = self.nav.capture()
        hard_btn = self.vision.ocr.find_first(img, KW["hard_mode_toggle"], roi=(0, 520, 320, 720))
        if hard_btn is not None:
            self.device.tap(hard_btn.cx, hard_btn.cy, label="切換困難模式")
            self.device.sleep(1.5)

        # 調整章節至 target_chapter（左右箭頭）
        for _ in range(15):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(100, 70, 1180, 620))
            # 讀取目前畫面上出現的關卡章節號（例如 12-1 / 12-4）
            cur_chap = None
            for b in boxes:
                m = re.search(r"(\d{1,2})\s*[-—]\s*[1-4]", b.text)
                if m:
                    cur_chap = int(m.group(1))
                    break
            if cur_chap is None:
                # 嘗試從「第 X 章」讀取
                for b in boxes:
                    m2 = re.search(r"第\s*(\d{1,2})\s*章", b.text)
                    if m2:
                        cur_chap = int(m2.group(1))
                        break
            if cur_chap is None or cur_chap == target_chapter:
                return True
            if cur_chap < target_chapter:
                self.device.tap(1235, 360, label="下一章")
            else:
                self.device.tap(45, 360, label="上一章")
            self.device.sleep(1.1)

        return True
