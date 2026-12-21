"""每日挑戰（每日副本）代打模組：支援戰術研修、商船護送、海域突進、斬首行動與破交作戰快速掃蕩."""

from __future__ import annotations

import re
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.daily_raids")

RAID_CATALOG: list[tuple[str, str, tuple[str, ...]]] = [
    ("tactical_training", "戰術研修", KW["raid_tactical_training"]),
    ("escort_mission", "商船護送", KW["raid_escort_mission"]),
    ("maritime_attack", "海域突進", KW["raid_maritime_attack"]),
    ("fierce_assault", "斬首行動", KW["raid_fierce_assault"]),
    ("supply_line_disruption", "破交作戰", KW["raid_supply_line"]),
]


def is_daily_raid_carousel(boxes) -> bool:
    """判斷目前是否停留在『每日 (DAILYRAID)』橫向副本選擇頁."""
    raid_names = 0
    for b in boxes:
        if "DAILYRAID" in b.norm_text.upper() or "DAILYRAID" in b.text.upper().replace(" ", ""):
            return True
    for _, _, kws in RAID_CATALOG:
        if any(text_matches(b.text, kws) for b in boxes):
            raid_names += 1
            if raid_names >= 2:
                return True
    return False


def inspect_daily_raid_card(
    boxes,
    title_box,
    *,
    frame_size: tuple[int, int] = (1280, 720),
) -> str:
    """
    判定單張每日副本卡片的狀態（避免把別張卡片的 0/3 或『今日未開放』混為一談）：
    回傳 "locked"（今日未開放） | "done"（今日剩餘 0/N） | "open"（可進入）.
    """
    w, h = frame_size
    half_w = int(w * 0.088)
    card_boxes = [b for b in boxes if abs(b.cx - title_box.cx) <= half_w]
    for b in card_boxes:
        if int(h * 0.35) <= b.cy <= int(h * 0.70):
            if text_matches(b.text, ("今日未開放", "未開放", "NOT OPEN", "FORBIDDEN", "FGRBIDDEN")):
                return "locked"
    for b in card_boxes:
        if int(h * 0.08) <= b.cy <= int(h * 0.42):
            if re.search(r"(?:^|\D)0\s*/\s*[1-9]", b.text):
                return "done"
    return "open"


def find_quick_battle_button(vision, img, boxes):
    """優先回傳『快速挑戰N次』（一次掃光剩餘次數），其次回傳單次『快速挑戰 / 快速作戰』."""
    multi = vision.ocr.find_first(img, KW["quick_battle_multi"], boxes=boxes)
    if multi is not None:
        return multi
    return vision.find_button(
        img,
        template_name="btn_quick_battle",
        keywords=KW["quick_battle"],
        ocr_boxes=boxes,
    )


class DailyRaidsTask(BaseTask):
    """自動刷每日副本（優先使用快速作戰一鍵掃蕩）."""

    task_id = "daily_raids"
    display_name = "每日挑戰副本"

    def run(self) -> TaskResult:
        cfg = self.config.get("daily_raids", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過每日挑戰")

        targets_cfg: dict[str, Any] = cfg.get("targets", {})
        enabled_raids = [item for item in RAID_CATALOG if targets_cfg.get(item[0], True)]
        if not enabled_raids:
            return TaskResult(self.display_name, True, "未勾選任何每日副本目標")

        logger.info("開始執行【每日挑戰副本】，目標數量：%d", len(enabled_raids))
        if not self._enter_daily_raids_menu():
            return TaskResult(self.display_name, False, "無法進入每日挑戰介面")

        completed: dict[str, int] = {}
        total_clears = 0
        use_quick = bool(cfg.get("use_quick_battle", True))
        max_attempts = int(cfg.get("max_attempts_per_raid", 3))

        for raid_key, raid_title, raid_kw in enabled_raids:
            logger.info("搜尋每日副本：%s", raid_title)
            status = self._locate_and_open_raid(raid_title, raid_kw)
            if status != "entered":
                reason = {
                    "locked": "今日未開放",
                    "done": "今日次數已用完 (0/N)",
                    "not_found": "未在列表中找到",
                }.get(status, status)
                logger.info("略過每日副本【%s】：%s", raid_title, reason)
                completed[raid_title] = 0
                continue

            clears = self._clear_current_raid(
                raid_title,
                use_quick_battle=use_quick,
                max_attempts=max_attempts,
            )
            completed[raid_title] = clears
            total_clears += clears

            # 只有真的進入內頁才按返回，避免誤把我們從每日列表踢回出擊頁！
            self.device.tap(*POS["top_back"], label="返回每日挑戰列表")
            self.device.sleep(1.5)

        self.nav.return_to_main()
        summary = f"每日挑戰完成，共掃蕩/通關 {total_clears} 次"
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=total_clears,
            details={"completed": completed},
        )

    def _enter_daily_raids_menu(self) -> bool:
        if not self.nav.open_battle_menu():
            return False
        hit = self.nav.find_and_tap(
            template_name="btn_battle_daily",
            keywords=KW["daily_raid_entry"],
            fallback_pos=POS["battle_daily"],
            timeout=6.0,
            label="每日挑戰入口",
        )
        if hit is None:
            return False
        self.device.sleep(2.0)
        chk_img = self.nav.capture()
        chk_boxes = self.vision.ocr.scan(chk_img)
        if self.nav.is_battle_menu(chk_img, chk_boxes) or self.nav.is_main_page(chk_img, chk_boxes):
            logger.warning("點擊每日挑戰入口後仍停留在出擊頁/母港，中止每日挑戰")
            return False
        return True

    def _locate_and_open_raid(self, title: str, keywords: tuple[str, ...]) -> str:
        """
        在每日挑戰橫向卡片清單中尋找指定副本並檢查該卡片本身狀態。
        回傳："entered" | "locked" | "done" | "not_found".
        """
        for attempt in range(4):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.9)
                continue

            hit = self.vision.ocr.find_first(img, keywords, boxes=boxes)
            if hit is not None:
                h, w = img.shape[:2]
                state = inspect_daily_raid_card(boxes, hit, frame_size=(w, h))
                if state in ("locked", "done"):
                    return state
                logger.info("找到每日副本【%s】(%d, %d)，點擊進入", title, hit.cx, hit.cy)
                self.device.tap(hit.cx, hit.cy, label=f"進入{title}")
                self.device.sleep(1.8)
                chk_img = self.nav.capture()
                chk_boxes = self.vision.ocr.scan(chk_img)
                if is_daily_raid_carousel(chk_boxes):
                    logger.info("點擊【%s】後仍停留在每日列表，略過且不按返回", title)
                    return "done"
                return "entered"

            if not is_daily_raid_carousel(boxes):
                logger.warning("目前不在每日副本列表頁，停止滑動搜尋【%s】", title)
                return "not_found"

            if attempt == 0:
                # 優先向左翻（點擊 < 箭頭），避免漏掉最左側的「商船護送」
                self.device.tap(*POS["daily_carousel_left"], label="每日副本向左翻")
                self.device.swipe(320, 360, 980, 360, duration_ms=420)
            elif attempt < 3:
                # 再向右翻檢視右側卡片（破交作戰等）
                self.device.tap(*POS["daily_carousel_right"], label="每日副本向右翻")
                self.device.swipe(980, 360, 320, 360, duration_ms=420)
            else:
                self.device.swipe(320, 360, 980, 360, duration_ms=420)
            self.device.sleep(1.0)
        return "not_found"

    def _clear_current_raid(
        self,
        title: str,
        *,
        use_quick_battle: bool,
        max_attempts: int,
    ) -> int:
        """執行單一每日副本：優先點最高難度並以快速作戰清空剩餘次數."""
        clears = 0
        for round_idx in range(max_attempts):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(1.0)
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)

            # 若誤回每日列表頁，立刻跳出避免讀到別張卡片的 0/3
            if is_daily_raid_carousel(boxes):
                logger.warning("副本【%s】偵測到已回到每日列表，結束內頁循環", title)
                break

            # 檢查今日次數是否已耗盡
            if self.vision.ocr.find_first(img, KW["raid_remaining_zero"], boxes=boxes) is not None:
                logger.info("副本【%s】今日剩餘次數為 0，結束此項目", title)
                break

            # 優先辨識「快速挑戰N次」（一次掃光）或「快速挑戰 / 快速作戰」按鈕
            if use_quick_battle:
                qb = find_quick_battle_button(self.vision, img, boxes)
                if qb is not None:
                    logger.info("副本【%s】第 %d 次點擊快速挑戰（%s）", title, round_idx + 1, qb.text)
                    self.device.tap(qb.cx, qb.cy, label=f"{title}-{qb.text}")
                    self.device.sleep(1.4)
                    self._confirm_quick_battle_result()
                    clears += 1
                    continue

            # 若畫面是難度選擇列表，嘗試點選最高的已解鎖難度（找 Lv. / 挑戰 / 出擊，優先點最上方或最右側）
            start_btn = self.vision.find_button(
                img,
                template_name="btn_raid_start",
                keywords=("出擊", "立刻前往", "挑戰"),
                roi=(650, 120, 1260, 690),
                ocr_boxes=None,
            )
            if start_btn is not None:
                logger.info("副本【%s】進入手動/自律戰鬥（第 %d 次）", title, round_idx + 1)
                self.device.tap(start_btn.cx, start_btn.cy, label=f"{title}出擊")
                self.device.sleep(1.8)
                # 若進入編隊確認頁再點一次出擊
                confirm_go = self.nav.find_and_tap(
                    keywords=("出擊", "立刻前往", "確定"),
                    roi=ROI_REGIONS["right_panel"],
                    timeout=3.5,
                    label=f"{title}編隊出擊",
                )
                if confirm_go is not None:
                    self.nav.wait_battle_finish(timeout_sec=180)
                    clears += 1
                    continue

            # 嘗試點擊畫面第一個可見的最高難度條目（如 Lv.95），展開快速挑戰3次 / 快速挑戰 / 挑戰
            if round_idx == 0:
                top_lv = self.vision.ocr.find_first(img, ("Lv.", "LV."), roi=(350, 150, 1150, 310), boxes=boxes)
                tx, ty = (top_lv.cx + 90, top_lv.cy + 70) if top_lv is not None else POS["daily_top_difficulty"]
                logger.info("未直接看到快速挑戰按鈕，點擊最高難度列 (%d, %d) 展開", tx, ty)
                self.device.tap(tx, ty, label=f"{title}展開最高難度")
                self.device.sleep(1.1)
                continue
            break

        return clears

    def _confirm_quick_battle_result(self) -> None:
        """處理快速挑戰確認彈窗與獎勵獲得畫面（經過零鑽石防護）."""
        for _ in range(5):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.9)
                continue
            confirm = self.vision.ocr.find_first(
                img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes
            )
            if confirm is not None:
                danger = detect_dialog_gem_danger(img, boxes, self.vision)
                if danger is not None:
                    logger.warning("快速挑戰確認彈窗觸發零鑽石防護（%s），立即取消！", danger)
                    cancel = self.vision.ocr.find_first(
                        img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes
                    )
                    if cancel:
                        self.device.tap(cancel.cx, cancel.cy, label="取消危險彈窗")
                    break
                self.device.tap(confirm.cx, confirm.cy, label="確認快速挑戰")
                self.device.sleep(1.2)
                continue
            break
