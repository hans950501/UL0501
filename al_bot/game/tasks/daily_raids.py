"""每日挑戰（每日副本）代打模組：支援戰術研修、商船護送、海域突進、斬首行動與破交作戰快速掃蕩."""

from __future__ import annotations

import re
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.screen import Screen, find_text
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
    ("armament_training", "兵裝訓練", KW["raid_armament_training"]),
]

# 分種類的副本：(設定鍵, 種類)；設定值填其中一種，或填「平均」輪流打
RAID_STAGE_TYPES: dict[str, tuple[str, tuple[str, ...]]] = {
    "tactical_training": ("tactical_type", ("航空", "炮擊", "雷擊")),
    "escort_mission": ("escort_type", ("火力", "空域")),
}


def is_raid_stage_list(boxes) -> bool:
    """是否在某個副本的關卡列表頁。標題同樣是『每日 DAILYRAID』，差別在右上角有『今日可挑戰次數 N/M』."""
    return any(b.cx >= 900 and b.cy <= 140 and text_matches(b.text, ("可挑戰次數",)) for b in boxes)


def is_raid_stage_expanded(boxes) -> bool:
    """點開某一關後：其他部分變模糊、標題消失，只剩這一關和『挑戰／快速挑戰』按鈕."""
    return not is_raid_stage_list(boxes) and any(
        240 <= b.cy <= 660 and text_matches(b.text, ("挑戰",)) and not text_matches(b.text, ("可挑戰", "每週"))
        for b in boxes
    ) and any(
        # 等級偶爾會讀錯（實機 Lv.95 讀成「.57」），關卡列上的 CHECKPOINTS 也算
        "checkpoints" in b.text.lower() or (380 <= b.cx <= 480 and re.search(r"lv\D{0,2}\d", b.text, re.IGNORECASE))
        for b in boxes
    )


def carousel_signature(boxes) -> tuple[str, ...]:
    """副本選單目前由左到右看得到哪些副本；翻頁前後相同代表沒翻動."""
    found = [(b.cx, title) for _, title, kws in RAID_CATALOG for b in boxes if text_matches(b.text, kws)]
    return tuple(f"{title}{cx // 60}" for cx, title in sorted(found))


def read_remaining_attempts(boxes) -> int | None:
    """關卡列表右上角『今日可挑戰次數 3/3』的剩餘次數."""
    for b in boxes:
        if b.cx >= 900 and b.cy <= 140 and (m := re.search(r"(\d)\s*/\s*\d\s*$", b.text)):
            return int(m.group(1))
    return None


def read_raid_stages(boxes) -> list[tuple[int, str, int]]:
    """關卡列表由上到下的 (等級, 關卡名, 等級標籤的 y)."""
    stages = []
    for lv in sorted((b for b in boxes if 370 <= b.cx <= 460 and 120 <= b.cy <= 640), key=lambda b: b.cy):
        m = re.search(r"lv\D{0,2}(\d{1,3})", lv.text, re.IGNORECASE)
        if m is None:
            continue
        name = next((b.text for b in boxes if 400 <= b.cx <= 620 and 55 <= b.cy - lv.cy <= 105 and len(b.text) >= 3), "")
        stages.append((int(m.group(1)), name, lv.cy))
    return stages


def is_daily_raid_carousel(boxes) -> bool:
    """判斷目前是否停留在『每日 (DAILYRAID)』橫向副本選擇頁."""
    if is_raid_stage_list(boxes):
        return False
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


def summarize_raids(total: int, done: list[str], missing: list[str], failed: list[str]) -> str:
    """0 次時要說得出原因：今天打完了、找不到，還是沒打成."""
    if total == 0 and done and not missing and not failed:
        return f"每日挑戰：今日開放的副本次數都已用完（{'、'.join(done)}）"
    summary = f"每日挑戰完成，共掃蕩/通關 {total} 次"
    if missing:
        summary += f"（沒找到：{'、'.join(missing)}）"
    if failed:
        summary += f"（沒打完：{'、'.join(failed)}）"
    return summary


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

        missing: list[str] = []
        used_up: list[str] = []
        failed: list[str] = []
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
                if status == "done":
                    used_up.append(raid_title)
                if status == "not_found":
                    missing.append(raid_title)
                continue

            type_key, kinds = RAID_STAGE_TYPES.get(raid_key, ("", ()))
            clears = self._clear_current_raid(
                raid_title,
                use_quick_battle=use_quick,
                max_attempts=max_attempts,
                stage_type=str(cfg.get(type_key, "") or (kinds[0] if kinds else "")),
                kinds=kinds,
            )
            completed[raid_title] = clears
            if self._gave_up:
                failed.append(raid_title)
            total_clears += clears

            self._back_to_carousel()

        self.nav.return_to_main()
        summary = summarize_raids(total_clears, used_up, missing, failed)
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=not failed and len(missing) < len(enabled_raids),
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
        last_seen: tuple[str, ...] = ()
        for _ in range(12):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self.nav.handle_common_popups(img, boxes):
                self.device.sleep(0.9)
                continue

            if is_raid_stage_list(boxes) or is_raid_stage_expanded(boxes):  # 還在別的副本的關卡列表
                self._back_to_carousel()
                continue
            hit = find_text(boxes, keywords)
            if hit is not None:
                h, w = img.shape[:2]
                state = inspect_daily_raid_card(boxes, hit, frame_size=(w, h))
                if state in ("locked", "done"):
                    return state
                logger.info("找到每日副本【%s】(%d, %d)，點擊進入", title, hit.cx, hit.cy)
                self.device.tap(hit.cx, hit.cy, label=f"進入{title}")
                self.device.sleep(1.8)
                # 旁邊的卡片第一下只會轉到中間，要再點一次才進得去
                if is_raid_stage_list(self.nav.look()[1]):
                    return "entered"
                continue

            if not is_daily_raid_carousel(boxes):
                logger.warning("目前不在每日副本列表頁，停止滑動搜尋【%s】", title)
                return "not_found"

            # 卡片是循環的，固定往左一張一張翻就能看到全部；箭頭沒反應才改用滑動（兩個一起用會互相抵銷）
            seen = carousel_signature(boxes)
            if seen == last_seen:
                self.device.swipe(500, 360, 760, 360, duration_ms=420)
            else:
                self.device.tap(*POS["daily_carousel_left"], label="每日副本向左翻")
            last_seen = seen
            self.device.sleep(1.2)
        return "not_found"

    def _back_to_carousel(self) -> None:
        """只有真的在關卡列表頁才按返回，避免從副本選單被踢回出擊頁."""
        for _ in range(3):
            _, boxes, _ = self.nav.look()
            if is_raid_stage_expanded(boxes):
                self.device.tap(*POS["safe_blank"], label="收起關卡")
                self.device.sleep(1.2)
                continue
            if not is_raid_stage_list(boxes):
                return
            self.device.tap(*POS["top_back"], label="返回每日挑戰列表")
            self.device.sleep(1.5)

    def _clear_current_raid(
        self, title: str, *, use_quick_battle: bool, max_attempts: int, stage_type: str = "", kinds: tuple[str, ...] = ()
    ) -> int:
        """
        打最高等級的關卡直到今日次數用完；以右上角剩餘次數真的減少才算數。
        同一關打不開（還沒解鎖）或打不贏兩次，就改打低一級的關卡。
        stage_type 是要打的種類（例如戰術研修的航空/炮擊/雷擊），填「平均」則 kinds 輪流各打一次。
        """
        clears = stuck = 0
        fails: dict[tuple[int, str], int] = {}
        self._gave_up = True  # 次數用完或打到上限才算正常結束
        while clears < max_attempts and stuck < 3:
            boxes = self._settle_to_stage_list()
            if boxes is None:
                logger.warning("副本【%s】離開了關卡列表頁，結束此項目", title)
                break
            left = read_remaining_attempts(boxes)
            if left == 0:
                logger.info("副本【%s】今日次數已用完", title)
                self._gave_up = False
                break
            listed = read_raid_stages(boxes)
            stages = [s for s in listed if fails.get(s[:2], 0) < 2]
            if left is None or not stages:
                stuck += 1
                if listed and left is not None:
                    self.device.swipe(640, 560, 640, 260, duration_ms=500)  # 看得到的都打不了，往下找更低等級
                self.device.sleep(1.0)
                continue
            top = max(level for level, _, _ in stages)
            rotate = stage_type == "平均" and bool(kinds)
            wanted = kinds[clears % len(kinds)] if rotate else stage_type
            best = [s for s in stages if s[0] == top]
            level, name, y = next((s for s in best if wanted and text_matches(s[1], (wanted,))), best[0])
            stage = (level, name)

            self.device.tap(560, y + 45, label=f"展開關卡-{name or title}")
            self.device.sleep(1.2)
            _, opened, _ = self.nav.look()
            if not is_raid_stage_expanded(opened):
                fails[stage] = fails.get(stage, 0) + 1
                continue
            quick = [b for b in opened if text_matches(b.text, KW["quick_battle"])] if use_quick_battle else []
            once = rotate or max_attempts - clears < left
            quick.sort(key=lambda b: bool(re.search(r"\d", b.text)) == once)
            if quick:
                self.device.tap(quick[0].cx, quick[0].cy, label=f"{name or title}-{quick[0].text}")
                self.device.sleep(1.4)
            else:
                manual = next((b for b in opened if b.norm_text == "挑战"), None)
                if manual is None or not self._fight_manually(title, manual):
                    fails[stage] = fails.get(stage, 0) + 1
                    continue
            after = self._settle_to_stage_list()
            now = read_remaining_attempts(after) if after is not None else None
            if now is not None and now < left:
                clears += left - now
                stuck = 0
                logger.info("副本【%s】%s 完成 %d 次，剩 %d 次", title, name, left - now, now)
            else:
                fails[stage] = fails.get(stage, 0) + 1
                logger.info("副本【%s】次數沒有減少（%s → %s）", title, left, now)
        if clears >= max_attempts:
            self._gave_up = False
        return clears

    def _fight_manually(self, title: str, button) -> bool:
        """還沒解鎖快速挑戰的關卡：按挑戰、確認編隊出擊、等自動戰鬥結束."""
        self.device.tap(button.cx, button.cy, label=f"{title}挑戰")
        self.device.sleep(1.8)
        go = self.nav.find_and_tap(
            keywords=("出擊", "立刻前往"), roi=ROI_REGIONS["right_panel"], timeout=5.0, label=f"{title}編隊出擊"
        )
        if go is None:
            logger.warning("副本【%s】沒有出現編隊出擊頁", title)
            return False
        self.nav.wait_battle_finish(timeout_sec=240)
        return True

    def _settle_to_stage_list(self):
        """處理快速挑戰的確認與獎勵畫面（經過零鑽石防護），回到關卡列表時回傳該頁文字."""
        for _ in range(14):
            img, boxes, state = self.nav.look()
            if state.screen is Screen.DIALOG:
                if self.nav.confirm_dialogs("快速挑戰") == "blocked":
                    return None
            elif is_raid_stage_list(boxes):
                return boxes
            elif is_daily_raid_carousel(boxes):
                return None
            elif not self.nav.handle_common_popups(img, boxes):
                self.device.tap(*POS["safe_blank"], label="關閉挑戰獎勵")
            self.device.sleep(1.2)
        return None
