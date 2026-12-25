"""代打期間不讓 Windows 自動睡眠；由排程喚醒的電腦預設兩分鐘就會睡回去."""

from __future__ import annotations

import sys

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(on: bool) -> bool:
    """開啟或解除防睡眠；只影響呼叫的執行緒，程序結束時 Windows 也會自動解除。螢幕照樣可以關."""
    if sys.platform != "win32":
        return False
    import ctypes

    func = ctypes.WinDLL("kernel32").SetThreadExecutionState
    func.argtypes, func.restype = [ctypes.c_uint32], ctypes.c_uint32
    return func(_ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)) != 0
