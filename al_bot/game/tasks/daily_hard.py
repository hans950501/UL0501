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
    m = re.search(r"(\d{1,2})\s*[-—–_]\s*(\d)", str(stage).strip())
    if not m:
        return 12, "12-4"
    chap = max(1, min(16, int(m.group(1))))
    return chap, f"{chap}-{m.group(2)}"


def is_hard_mode_screen(boxes, *, frame_size: tuple[int, int] = (1280, 720)) -> bool:
    """
    判斷主線章節頁目前是否已處於『困難模式』：
    左下角出現 [0-3]/3 剩餘次數，或切換鈕顯示『普通 / NORMAL MODE』（點了才會切回普通）。
    """
    w, h = frame_size
    max_x = int(w * 0.24)
    min_y = int(h * 0.76)
    for b in boxes:
        if b.cx > max_x or b.cy < min_y:
            continue
        if re.search(r"[0-3]\s*/\s*3", b.text):
            return True
        if "普通" in b.text or "NORMAL" in b.text.upper():
            return True
    return False


def is_multiple_sorties_dialog(boxes) -> bool:
    """判斷目前是否顯示『連續作戰（MULTIPLE SORTIES）』次數選擇視窗."""
    for b in boxes:
        if any(k in b.text for k in ("連續作戰", "作戰次數")):
            return True
        if "MULTIPLESORTIES" in b.text.upper().replace(" ", ""):
            return True
    has_max = any(
        b.text.strip().upper() == "MAX" and 700 <= b.cx <= 1120 and 200 <= b.cy <= 420
        for b in boxes
    )
    has_sortie = any("出擊" in b.text for b in boxes)
    return has_max and has_sortie


def detect_campaign_chapter(boxes) -> int | None:
    """從主線關卡畫面的 OCR 文字框辨識目前章節數（例如 11-4、第11章、CH.11）."""
    for b in boxes:
        m = re.search(r"(\d{1,2})\s*[-—–]\s*[1-4]", b.text)
        if m:
            chap = int(m.group(1))
            if 1 <= chap <= 16:
                return chap
    for b in boxes:
        m2 = re.search(r"(?:第\s*(\d{1,2})\s*章|CH\.?\s*(\d{1,2}))", b.text, flags=re.IGNORECASE)
        if m2:
            chap = int(m2.group(1) or m2.group(2))
            if 1 <= chap <= 16:
                return chap
    return None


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

            # 點選目標關卡（如 11-4，容許 OCR 將連字號誤認成 — / – / 空白）
            stage_hit = self.vision.find_button(
                img,
                template_name=f"hard_stage_{target_stage.replace('-', '_')}",
                keywords=(
                    target_stage,
                    f"{target_stage} 困難",
                    target_stage.replace("-", "—"),
                    target_stage.replace("-", "–"),
                ),
                ocr_boxes=boxes,
            )
            if stage_hit is None:
                m_stage = None
                chap_s, sub_s = target_stage.split("-", 1)
                pat = re.compile(rf"(?<!\d){re.escape(chap_s)}\s*[-—–]\s*{re.escape(sub_s)}(?!\d)")
                for b in boxes:
                    if pat.search(b.text):
                        m_stage = b
                        break
                if m_stage is not None:
                    stage_hit = type("StageHit", (), {"cx": m_stage.cx, "cy": m_stage.cy})()
            if stage_hit is None:
                self.nav.save_debug_screenshot("daily_hard_stage_not_found", img)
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

            # 若出現「連續作戰」彈窗（不論在立刻前往後或編隊確認後），一律先點 MAX 補滿今日剩餘次數再出擊
            if not self._confirm_sortie_with_max(target_stage):
                break
            self.device.sleep(2.5)

            # 若進圖後未開自律尋敵則嘗試點一次右下自律尋敵，然後等待連續戰鬥通關（選 3 次會自動打完 3 次！）
            auto_btn = self.vision.ocr.find_first(
                self.nav.capture(), ("自律尋敵",), roi=ROI_REGIONS["opsi_bottom_right"]
            )
            if auto_btn:
                self.device.tap(auto_btn.cx, auto_btn.cy, label="困難關卡啟動自律")

            if self.nav.wait_battle_finish(timeout_sec=600, expect_continuous=True):
                # 檢查是否已經由遊戲內連續出擊將今日剩餘次數打完（0/3）
                after_img = self.nav.capture()
                after_boxes = self.vision.ocr.scan(after_img)
                if self.vision.ocr.find_first(after_img, ("0/3", "今日次數已用完"), boxes=after_boxes) is not None:
                    clears = max_runs
                    logger.info("困難 %s 連續出擊已完成（今日次數已用完 0/3）", target_stage)
                    break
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

    def _confirm_sortie_with_max(self, target_stage: str) -> bool:
        """
        處理出擊前確認流程（含『連續作戰』彈窗）：
        只要看到連續作戰彈窗，先點『MAX』讓遊戲自動調整至今日剩餘上限次數（3/2/1），再點『出擊』。
        """
        max_clicked = False
        for _ in range(3):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.8)
                continue
            if is_multiple_sorties_dialog(boxes):
                if not max_clicked:
                    max_btn = self.vision.ocr.find_first(
                        img, ("MAX",), roi=(700, 200, 1120, 420), boxes=boxes
                    )
                    if max_btn is not None:
                        self.device.tap(max_btn.cx, max_btn.cy, label="連續作戰MAX")
                    else:
                        self.device.tap(*POS["sortie_max_btn"], label="連續作戰MAX(座標)")
                    max_clicked = True
                    self.device.sleep(0.6)
                go = self.nav.find_and_tap(
                    keywords=("出擊", "立刻前往"),
                    roi=(680, 460, 1180, 710),
                    timeout=3.5,
                    label=f"困難{target_stage}連續出擊",
                )
                return go is not None
            # 若為編隊確認頁（尚未彈出連續作戰），先點『立刻前往 / 出擊』再檢查下一畫面是否出現連續作戰
            go2 = self.nav.find_and_tap(
                keywords=("立刻前往", "出擊", "前往"),
                roi=(760, 460, 1265, 710),
                timeout=3.5,
                label=f"困難{target_stage}確認出擊",
            )
            if go2 is None:
                return False
            self.device.sleep(1.5)
            chk_img = self.nav.capture()
            chk_boxes = self.vision.ocr.scan(chk_img)
            if not is_multiple_sorties_dialog(chk_boxes):
                return True
        return False

    def _enter_main_campaign_hard(self, target_chapter: int) -> bool:
        if not self.nav.open_battle_menu():
            return False

        # 進入「主線」
        main_hit = self.nav.find_and_tap(
            template_name="btn_battle_main",
            keywords=("主線",),
            fallback_pos=POS["battle_main"],
            timeout=4.5,
            label="進入主線關卡",
        )
        if main_hit is None:
            return False
        self.device.sleep(2.0)

        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.nav.is_battle_menu(chk_img, chk_boxes):
            logger.warning("點擊『主線』後仍停留在出擊選單，中止困難關卡")
            self.nav.save_debug_screenshot("daily_hard_enter_main_failed", chk_img)
            return False

        # 1. 先調整章節至 target_chapter（例如從第 14 章先切回第 11 章，避免未開放困難的章節點不了困難！）
        unknown_retries = 0
        reached_chapter = False
        for _ in range(15):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            cur_chap = detect_campaign_chapter(boxes)
            if cur_chap is None:
                unknown_retries += 1
                if unknown_retries >= 3:
                    logger.warning("無法從主線畫面辨識目前章節數，已中止避免誤點")
                    self.nav.save_debug_screenshot("daily_hard_chapter_unknown", img)
                    return False
                self.device.sleep(1.0)
                continue
            unknown_retries = 0
            if cur_chap == target_chapter:
                reached_chapter = True
                break
            if cur_chap < target_chapter:
                next_btn = self.vision.ocr.find_first(img, ("下一章", "一章"), roi=(1080, 260, 1280, 520), boxes=boxes)
                if next_btn is not None:
                    self.device.tap(next_btn.cx, next_btn.cy, label="下一章(OCR)")
                else:
                    self.device.tap(*POS["campaign_next_chap"], label="下一章")
            else:
                prev_btn = self.vision.ocr.find_first(img, ("上一章",), roi=(0, 260, 200, 520), boxes=boxes)
                if prev_btn is not None:
                    self.device.tap(prev_btn.cx, prev_btn.cy, label="上一章(OCR)")
                else:
                    self.device.tap(*POS["campaign_prev_chap"], label="上一章")
            self.device.sleep(1.1)

        if not reached_chapter:
            self.nav.save_debug_screenshot("daily_hard_chapter_timeout")
            return False

        # 2. 到達目標章節後，再切換至「困難」模式（若左下角已有 [0-3]/3 或顯示『普通/NORMAL MODE』，代表已在困難模式，絕不再點！）
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        frame_h, frame_w = chk_img.shape[:2]
        if is_hard_mode_screen(chk_boxes, frame_size=(frame_w, frame_h)):
            logger.info("第 %d 章目前已在困難模式（偵測到剩餘次數/普通切換鈕），不重複切換", target_chapter)
            return True

        hard_btn = self.vision.ocr.find_first(chk_img, KW["hard_mode_toggle"], roi=(0, 560, 280, 720), boxes=chk_boxes)
        if hard_btn is not None:
            self.device.tap(hard_btn.cx, hard_btn.cy, label="切換困難模式")
        else:
            logger.info("未讀到『困難』字樣但已確認位於第 %d 章，點擊左下切換困難模式", target_chapter)
            self.device.tap(*POS["campaign_mode_toggle"], label="切換困難模式(座標)")
        self.device.sleep(1.5)

        verify_img = self.nav.capture()
        verify_boxes = self.vision.ocr.scan(verify_img)
        vh, vw = verify_img.shape[:2]
        if not is_hard_mode_screen(verify_boxes, frame_size=(vw, vh)):
            logger.warning("點擊切換後仍未確認進入第 %d 章困難模式，中止避免誤刷普通關卡", target_chapter)
            self.nav.save_debug_screenshot("daily_hard_mode_switch_failed", verify_img)
            return False
        return True
