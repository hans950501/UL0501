"""統一日誌系統：同時輸出至主控台、每日輪替檔案與記憶體佇列（供 Web 介面即時檢視）."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import logging
from logging.handlers import TimedRotatingFileHandler
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any

from al_bot.config import LOGS_DIR


class MemoryLogHandler(logging.Handler):
    """保存最近 N 筆日誌於記憶體中，供 Web API 輪詢顯示."""

    def __init__(self, maxlen: int = 400) -> None:
        super().__init__()
        self._buffer: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with self._lock:
            self._seq += 1
            self._buffer.append(
                {
                    "id": self._seq,
                    "time": datetime.fromtimestamp(record.created).strftime("%H:%M:%S"),
                    "level": record.levelname,
                    "logger": record.name,
                    "message": msg,
                }
            )

    def get_logs(self, since_id: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [entry for entry in self._buffer if entry["id"] > since_id]

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()


memory_log_handler = MemoryLogHandler(maxlen=500)
_configured = False


def rotate_log(source: str, dest: str) -> None:
    """
    每日換檔。控制台開著、排程又同時在跑時，Windows 不准改名使用中的檔案，
    改成複製一份再清空；不處理的話，跨過半夜之後的日誌會全部寫不進檔案。
    """
    if not os.path.exists(source):
        return
    try:
        os.rename(source, dest)
    except PermissionError:
        shutil.copyfile(source, dest)
        with open(source, "w", encoding="utf-8"):
            pass


def setup_logging(level: int = logging.INFO, log_dir: Path | None = None) -> logging.Logger:
    global _configured
    root_logger = logging.getLogger("al_bot")
    if _configured:
        root_logger.setLevel(level)
        return root_logger

    target_dir = log_dir or LOGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    root_logger.setLevel(level)
    root_logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 打包的無視窗版（AzurLaneBotW.exe）沒有 stderr，只寫檔案與記憶體日誌
    if sys.stderr is not None:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(fmt)
        root_logger.addHandler(console_handler)

    file_handler = TimedRotatingFileHandler(
        filename=str(target_dir / "al_bot.log"),
        when="midnight",
        interval=1,
        backupCount=14,
        encoding="utf-8",
    )
    file_handler.rotator = rotate_log
    file_handler.setFormatter(fmt)
    root_logger.addHandler(file_handler)

    mem_fmt = logging.Formatter("%(message)s")
    memory_log_handler.setFormatter(mem_fmt)
    root_logger.addHandler(memory_log_handler)

    _configured = True
    return root_logger


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"al_bot.{name}")
