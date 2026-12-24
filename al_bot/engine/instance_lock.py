"""跨程序互斥鎖：同一個雷電實例同一時間只允許一個代打批次.

排程（原始碼版）與桌面版（EXE）是兩個獨立程序，threading.Lock 擋不住彼此；
同一個實例又會同時以 `emulator-5554` 與 `127.0.0.1:5555` 出現，因此以「雷電實例編號」為鍵。
Windows 使用具名 mutex：程序當掉時由系統自動釋放，不會留下過期鎖檔。
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import TracebackType

_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080
_ERROR_ACCESS_DENIED = 5


class InstanceBusyError(RuntimeError):
    """該模擬器實例已被另一個代打程序使用."""


class InstanceLock:
    """以雷電實例編號為鍵的跨程序鎖；取得與釋放必須在同一個執行緒."""

    def __init__(self, instance_index: int, *, namespace: str = "AzurLaneBot") -> None:
        self.instance_index = instance_index
        self.name = f"{namespace}_LDPlayer_{instance_index}"
        self._handle: int | None = None
        self._fd: int | None = None

    def acquire(self) -> None:
        """立即嘗試取得鎖；已被占用時丟出 InstanceBusyError."""
        ok = self._acquire_windows() if sys.platform == "win32" else self._acquire_posix()
        if not ok:
            raise InstanceBusyError(
                f"雷電模擬器 #{self.instance_index} 正由另一個代打程序使用中（可能是排程或桌面版），本次不執行以免互相搶畫面"
            )

    def release(self) -> None:
        if self._handle is not None:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.ReleaseMutex.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.ReleaseMutex(self._handle)
            kernel32.CloseHandle(self._handle)
            self._handle = None
        if self._fd is not None:
            os.close(self._fd)  # 關閉檔案即釋放 flock
            self._fd = None

    def __enter__(self) -> "InstanceLock":
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def _acquire_windows(self) -> bool:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        handle = kernel32.CreateMutexW(None, 0, f"Global\\{self.name}")
        if not handle:
            err = ctypes.get_last_error()
            if err == _ERROR_ACCESS_DENIED:
                return False  # 由較高權限（系統管理員）的程序持有
            raise OSError(err, "無法建立跨程序互斥鎖")
        if kernel32.WaitForSingleObject(handle, 0) in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
            self._handle = handle
            return True
        kernel32.CloseHandle(handle)
        return False

    def _acquire_posix(self) -> bool:
        import fcntl

        fd = os.open(Path(tempfile.gettempdir()) / f"{self.name}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True
