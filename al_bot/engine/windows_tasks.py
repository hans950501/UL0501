"""每日排程交給 Windows 工作排程器：不用開著控制台，也能喚醒睡眠中的電腦。這裡負責讀取與套用."""

from __future__ import annotations

import csv
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from typing import Any
from xml.etree import ElementTree

from al_bot.config import DEFAULT_TASK_ORDER, PROJECT_ROOT, TASK_ORDER_ITEMS
from al_bot.logger import get_logger

logger = get_logger("windows_tasks")

TASK_PREFIX = "AzurLane"
# 控制台能設定的兩組排程；名稱固定，套用時不會動到其他排程
SCHEDULE_SLOTS: list[dict[str, Any]] = [
    {"name": "AzurLaneAutoDaily", "label": "白天收菜", "times": ["08:00", "12:00"],
     "tasks": ["daily_routine", "research", "event_shop"]},
    {"name": "AzurLaneAutoNight", "label": "晚上全部", "times": ["22:00"], "tasks": list(DEFAULT_TASK_ORDER)},
]
_DAILY = ["daily_routine", "research", "event_shop", "daily_raids", "daily_hard", "pvp"]
_LABELS = {"all": "全部任務", "daily": "全部每日任務", **{t["id"]: t["label"] for t in TASK_ORDER_ITEMS}}


def _expand(names: list[str]) -> list[str]:
    if "all" in names:
        return list(DEFAULT_TASK_ORDER)
    ids = [i for n in names for i in (_DAILY if n == "daily" else [n])]
    return [i for i in dict.fromkeys(ids) if i in DEFAULT_TASK_ORDER]


def parse_task_xml(name: str, xml: str) -> dict[str, Any] | None:
    """把工作排程器匯出的 XML 變成控制台要顯示的內容；看不懂就回傳 None."""
    try:
        # schtasks 的輸出是主控台編碼，宣告卻寫 UTF-16，要先拿掉宣告
        root = ElementTree.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", xml.lstrip("\ufeff")).strip())
    except ElementTree.ParseError:
        return None
    for node in root.iter():
        node.tag = node.tag.rpartition("}")[2]
    times = set()
    for trigger in root.iterfind("Triggers/CalendarTrigger"):
        start = re.search(r"T(\d{2}:\d{2})", trigger.findtext("StartBoundary") or "")
        if start and trigger.findtext("Enabled", "true") != "false" and trigger.findtext("ScheduleByDay/DaysInterval") == "1":
            times.add(start.group(1))
    names = (root.findtext("Actions/Exec/Arguments") or "").partition("--run")[2].split()
    return {
        "name": name,
        "enabled": root.findtext("Settings/Enabled", "true") != "false",
        "times": sorted(times),
        "tasks": [_LABELS[n] for n in names if n in _LABELS],
        "task_ids": _expand(names),
        "wake": root.findtext("Settings/WakeToRun", "false") == "true",
        "sleep": "--sleep-after" in names,
    }


def next_run(tasks: list[dict[str, Any]], now: datetime | None = None) -> str | None:
    """所有啟用中的排程裡最早的下一次執行時間."""
    cur = now or datetime.now()
    found = []
    for task in tasks:
        for hhmm in task["times"] if task["enabled"] else ():
            at = cur.replace(hour=int(hhmm[:2]), minute=int(hhmm[3:]), second=0, microsecond=0)
            found.append(at if at > cur else at + timedelta(days=1))
    return min(found).strftime("%Y-%m-%d %H:%M") if found else None


def _schtasks(*args: str) -> str:
    return subprocess.run(
        ["schtasks", "/query", *args], capture_output=True, text=True, encoding="oem", errors="replace",
        timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def read_windows_tasks() -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    names = {row[0] for row in csv.reader(_schtasks("/fo", "csv", "/nh").splitlines()) if row}
    mine = sorted(n for n in names if n.lstrip("\\").startswith(TASK_PREFIX))
    parsed = (parse_task_xml(n.lstrip("\\"), _schtasks("/tn", n, "/xml")) for n in mine)
    return [t for t in parsed if t is not None]


def check_schedule(item: dict[str, Any], order: list[str] | None = None) -> dict[str, Any]:
    """檢查控制台送來的一組排程並整理成固定格式；有問題丟 ValueError（訊息直接給玩家看）."""
    slot = next((s for s in SCHEDULE_SLOTS if s["name"] == item.get("name")), None)
    if slot is None:
        raise ValueError("不認得的排程")
    times = set()
    for raw in item.get("times") or []:
        m = re.fullmatch(r"(\d{1,2})[:：](\d{2})", str(raw).strip())
        if m is None or int(m.group(1)) > 23 or int(m.group(2)) > 59:
            raise ValueError(f"「{slot['label']}」的時間看不懂：{raw}（要像 08:00）")
        times.add(f"{int(m.group(1)):02d}:{m.group(2)}")
    ranked = [i for i in (order or []) if i in DEFAULT_TASK_ORDER]
    ranked += [i for i in DEFAULT_TASK_ORDER if i not in ranked]
    tasks = [i for i in ranked if i in (item.get("tasks") or [])]
    enabled = item.get("enabled") is True
    if enabled and not (times and tasks):
        raise ValueError(f"「{slot['label']}」要啟用，至少要有一個時間和一個任務")
    return {
        "name": slot["name"], "enabled": enabled, "times": sorted(times),
        "tasks": ["all"] if len(tasks) == len(DEFAULT_TASK_ORDER) else tasks, "wake": item.get("wake") is True,
        "sleep": item.get("sleep") is True,
    }


def apply_schedules(items: list[dict[str, Any]], order: list[str] | None = None) -> None:
    """全部檢查過才開始改；停用只是關掉，不會刪除."""
    checked = [check_schedule(i, order) for i in items]
    if sys.platform != "win32":
        raise ValueError("只有 Windows 能設定排程")
    script = PROJECT_ROOT / "scripts" / "register_task.ps1"
    if not script.exists():
        raise ValueError(f"找不到 {script}")
    existing = {t["name"] for t in read_windows_tasks()}
    for item in checked:
        if item["enabled"]:
            cmd = [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                "-Times", ",".join(item["times"]), "-Tasks", " ".join(item["tasks"]), "-TaskName", item["name"],
                *(["-Wake"] if item["wake"] else []),
                *(["-SleepAfter"] if item["sleep"] else []),
            ]
        elif item["name"] in existing:
            cmd = ["schtasks", "/change", "/tn", item["name"], "/disable"]
        else:
            continue
        done = subprocess.run(
            cmd, capture_output=True, text=True, encoding="oem", errors="replace", timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if done.returncode != 0:
            raise ValueError(f"Windows 不接受排程 {item['name']}：{(done.stderr or done.stdout).strip()[:200]}")
        logger.info("已更新 Windows 排程 %s：%s", item["name"], "、".join(item["times"]) if item["enabled"] else "停用")


class WindowsTaskWatcher:
    """在背景每 30 秒讀一次，控制台每 3 秒來問也不會變慢；還沒讀到時 tasks 是 None."""

    def __init__(self, interval_sec: float = 30.0) -> None:
        self.interval_sec = interval_sec
        self._tasks: list[dict[str, Any]] | None = None
        self._read_at = 0.0
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        if time.monotonic() - self._read_at >= self.interval_sec or not self._read_at:
            if self._lock.acquire(blocking=False):
                threading.Thread(target=self._refresh, name="ALWindowsTasks", daemon=True).start()
        return {"tasks": self._tasks, "next_run": next_run(self._tasks or [])}

    def reload(self) -> None:
        """剛改過排程時馬上重讀."""
        with self._lock:
            self._tasks = read_windows_tasks()
            self._read_at = time.monotonic()

    def _refresh(self) -> None:
        try:
            self._tasks = read_windows_tasks()
        except Exception as exc:
            logger.debug("讀不到 Windows 排程：%s", exc)
        finally:
            self._read_at = time.monotonic()
            self._lock.release()
