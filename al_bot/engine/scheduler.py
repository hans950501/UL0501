"""超輕量每日排程器：每 15 秒檢查一次時間（幾乎零 CPU 佔用），到點自動觸發每日/大世界代打."""

from __future__ import annotations

from datetime import datetime, timedelta
import threading
from typing import Any

from al_bot.config import ConfigManager
from al_bot.engine.runner import BotRunner, sort_tasks_by_order
from al_bot.logger import get_logger

logger = get_logger("scheduler")


class DailyScheduler:
    """內建背景排程器，支援多組每日時間點與大型作戰分時段控制."""

    def __init__(self, config_manager: ConfigManager, runner: BotRunner) -> None:
        self.cfg_mgr = config_manager
        self.runner = runner
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._triggered_slots: set[str] = set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="ALDailyScheduler", daemon=True)
        self._thread.start()
        logger.info("每日自動排程器已啟動（待機零負載模式）")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_next_run_info(self, now: datetime | None = None) -> dict[str, Any]:
        cfg = self.cfg_mgr.data.get("schedule", {})
        enabled = bool(cfg.get("enabled", True))
        times = self._parse_times(cfg.get("daily_times", []))
        if not enabled or not times:
            return {"enabled": enabled, "next_run": None, "daily_times": cfg.get("daily_times", [])}

        cur = now or datetime.now()
        candidates: list[datetime] = []
        for hh, mm in times:
            dt = cur.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if dt <= cur:
                dt += timedelta(days=1)
            candidates.append(dt)
        nxt = min(candidates)
        return {
            "enabled": True,
            "next_run": nxt.strftime("%Y-%m-%d %H:%M"),
            "daily_times": [f"{h:02d}:{m:02d}" for h, m in times],
        }

    def compute_tasks_for_slot(self, hhmm: str) -> list[str]:
        cfg = self.cfg_mgr.data.get("schedule", {})
        tasks: list[str] = []
        # 優先完成具時效性的任務（委託/戰術學院/後宅 -> 科研 -> 商店），再執行副本/演習/大世界
        if cfg.get("run_daily_routine", True):
            tasks.append("daily_routine")
        if cfg.get("run_research", True):
            tasks.append("research")
        if cfg.get("run_event_shop", False):
            tasks.append("event_shop")
        if cfg.get("run_opsi_shop", True):
            tasks.append("opsi_shop")
        if cfg.get("run_daily_raids", True):
            tasks.append("daily_raids")
        if cfg.get("run_daily_hard", True):
            tasks.append("daily_hard")
        if cfg.get("run_pvp", True):
            tasks.append("pvp")
        if cfg.get("run_meta_assist", True):
            tasks.append("meta_assist")
        if cfg.get("run_opsi", True):
            opsi_times = [t.strip() for t in (cfg.get("opsi_times") or []) if str(t).strip()]
            if not opsi_times or hhmm in opsi_times:
                tasks.append("opsi")
        return sort_tasks_by_order(tasks, cfg.get("task_order"))

    @staticmethod
    def _parse_times(raw_times: list[str]) -> list[tuple[int, int]]:
        parsed: list[tuple[int, int]] = []
        for item in raw_times or []:
            s = str(item).strip()
            parts = s.split(":")
            if len(parts) != 2:
                continue
            try:
                h, m = int(parts[0]), int(parts[1])
                if 0 <= h <= 23 and 0 <= m <= 59:
                    parsed.append((h, m))
            except ValueError:
                continue
        return sorted(set(parsed))

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick(datetime.now())
            except Exception as exc:
                logger.warning("排程器檢查異常：%s", exc)
            # 每次等待 15 秒，可被 stop_event 立刻喚醒
            self._stop_event.wait(15.0)

    def _tick(self, now: datetime) -> None:
        cfg = self.cfg_mgr.data.get("schedule", {})
        if not cfg.get("enabled", True):
            return
        hhmm = now.strftime("%H:%M")
        today_slot = now.strftime("%Y-%m-%d %H:%M")

        # 清理過期日期紀錄避免集合增長
        today_prefix = now.strftime("%Y-%m-%d")
        if len(self._triggered_slots) > 16:
            self._triggered_slots = {s for s in self._triggered_slots if s.startswith(today_prefix)}

        times = {f"{h:02d}:{m:02d}" for h, m in self._parse_times(cfg.get("daily_times", []))}
        if hhmm in times and today_slot not in self._triggered_slots:
            self._triggered_slots.add(today_slot)
            tasks = self.compute_tasks_for_slot(hhmm)
            if not tasks:
                logger.info("排程時間 %s 已到，但未勾選任何要執行的任務", hhmm)
                return
            logger.info("排程時間 %s 觸發！自動啟動任務：%s", hhmm, ", ".join(tasks))
            self.runner.start_async(tasks, trigger=f"每日排程({hhmm})")
