"""排程跑完後讓電腦睡眠；有人在用電腦、或別的模擬器還在跑時不睡."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from al_bot.logger import get_logger

if TYPE_CHECKING:
    from al_bot.engine.runner import BotRunner

logger = get_logger("auto_sleep")

COUNTDOWN_SEC = 60
_MB_OKCANCEL, _MB_ICONINFORMATION, _MB_TOPMOST = 0x1, 0x40, 0x40000
_IDCANCEL = 2


def last_input_tick() -> int | None:
    """最後一次動滑鼠或鍵盤的時間點；兩次讀到一樣就代表中間沒有人在用."""
    if sys.platform != "win32":
        return None
    import ctypes

    class LastInput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]

    info = LastInput(ctypes.sizeof(LastInput), 0)
    return int(info.tick) if ctypes.WinDLL("user32").GetLastInputInfo(ctypes.byref(info)) else None


def ask_to_cancel(seconds: int = COUNTDOWN_SEC) -> bool:
    """跳出倒數提示；按「取消」回傳 True。按「確定」或沒人理會就照常睡眠."""
    import ctypes

    title, text = "碧藍航線自動代打", f"排程已經跑完，{seconds} 秒後電腦會進入睡眠。\n要繼續使用電腦請按「取消」。"
    answer = ctypes.c_uint(0)
    ok = ctypes.WinDLL("wtsapi32").WTSSendMessageW(
        None, ctypes.c_uint(0xFFFFFFFF), ctypes.c_wchar_p(title), len(title) * 2, ctypes.c_wchar_p(text), len(text) * 2,
        _MB_OKCANCEL | _MB_ICONINFORMATION | _MB_TOPMOST, seconds, ctypes.byref(answer), True,
    )
    return not ok or answer.value == _IDCANCEL  # 提示跳不出來時保守不睡


def suspend() -> bool:
    """進入睡眠；保留喚醒計時器，下一趟排程才叫得醒."""
    import ctypes

    return bool(ctypes.WinDLL("powrprof").SetSuspendState(False, False, False))


def sleep_when_unattended(runner: BotRunner, input_before: int | None) -> bool:
    """確認沒有人在用才睡眠；有真的進入睡眠回傳 True."""
    if input_before is None:
        return False
    if runner.was_busy:
        logger.info("另一個代打程式還在執行，這次不自動睡眠")
        return False
    if last_input_tick() != input_before:
        logger.info("執行期間有人使用電腦，不自動睡眠")
        return False
    others = runner.other_running_emulators()
    if others:
        logger.info("還有其他模擬器在執行（%s），不自動睡眠", "、".join(others))
        return False
    logger.info("排程已跑完，%d 秒後進入睡眠", COUNTDOWN_SEC)
    if ask_to_cancel() or last_input_tick() != input_before:
        logger.info("已取消自動睡眠")
        return False
    runner.close_emulator_if_started()
    logger.info("電腦進入睡眠")
    if not suspend():
        logger.warning("Windows 沒有接受睡眠要求")
        return False
    return True
