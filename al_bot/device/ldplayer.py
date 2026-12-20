"""雷電模擬器（LDPlayer）管理模組：透過 ldconsole.exe 查詢、啟動、關閉與定位 ADB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import time

from al_bot.logger import get_logger

logger = get_logger("ldplayer")

COMMON_LDPLAYER_DIRS = [
    Path(r"C:\LDPlayer\LDPlayer14"),
    Path(r"C:\LDPlayer\LDPlayer9"),
    Path(r"C:\LDPlayer\LDPlayer64"),
    Path(r"C:\LDPlayer\LDPlayer4.0"),
    Path(r"D:\LDPlayer\LDPlayer14"),
    Path(r"D:\LDPlayer\LDPlayer9"),
    Path(r"E:\LDPlayer\LDPlayer14"),
    Path(r"E:\LDPlayer\LDPlayer9"),
]


@dataclass
class LDInstance:
    """雷電模擬器單一多開實例資訊."""

    index: int
    name: str
    top_hwnd: int
    bind_hwnd: int
    in_android: bool
    pid: int
    vbox_pid: int
    width: int
    height: int
    dpi: int

    @property
    def expected_emulator_serial(self) -> str:
        return f"emulator-{5554 + self.index * 2}"

    @property
    def expected_tcp_serial(self) -> str:
        return f"127.0.0.1:{5555 + self.index * 2}"

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "running": self.in_android,
            "pid": self.pid,
            "width": self.width,
            "height": self.height,
            "dpi": self.dpi,
            "expected_serial": self.expected_emulator_serial,
        }


class LDPlayerController:
    """封裝 ldconsole.exe 與 adb.exe 的探索與控制."""

    def __init__(self, ldplayer_dir: str | Path | None = None) -> None:
        self.base_dir = self._resolve_dir(ldplayer_dir)

    def _resolve_dir(self, ldplayer_dir: str | Path | None) -> Path:
        if ldplayer_dir:
            candidate = Path(ldplayer_dir)
            if (candidate / "ldconsole.exe").exists() or (candidate / "dnconsole.exe").exists():
                return candidate
        for candidate in COMMON_LDPLAYER_DIRS:
            if (candidate / "ldconsole.exe").exists() or (candidate / "dnconsole.exe").exists():
                return candidate
        # 若都找不到，仍回傳設定值以便輸出清楚錯誤訊息
        return Path(ldplayer_dir) if ldplayer_dir else COMMON_LDPLAYER_DIRS[0]

    @property
    def ldconsole_path(self) -> Path:
        for name in ("ldconsole.exe", "dnconsole.exe"):
            p = self.base_dir / name
            if p.exists():
                return p
        return self.base_dir / "ldconsole.exe"

    @property
    def adb_path(self) -> Path:
        p = self.base_dir / "adb.exe"
        if p.exists():
            return p
        return Path("adb")

    def _run_console(self, *args: str, timeout: int = 15) -> str:
        exe = self.ldconsole_path
        if not exe.exists():
            raise FileNotFoundError(
                f"找不到雷電模擬器控制程式：{exe}，請在設定檔 emulator.ldplayer_dir 確認安裝路徑"
            )
        cmd = [str(exe), *args]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 and proc.stderr.strip():
            logger.warning("ldconsole 執行警告 (%s): %s", " ".join(args), proc.stderr.strip())
        return proc.stdout

    def list_instances(self) -> list[LDInstance]:
        """解析 `ldconsole list2` 取得所有多開實例狀態."""
        out = self._run_console("list2")
        instances: list[LDInstance] = []
        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 10:
                continue
            try:
                instances.append(
                    LDInstance(
                        index=int(parts[0]),
                        name=parts[1],
                        top_hwnd=int(parts[2]),
                        bind_hwnd=int(parts[3]),
                        in_android=parts[4] == "1",
                        pid=int(parts[5]),
                        vbox_pid=int(parts[6]),
                        width=int(parts[7]),
                        height=int(parts[8]),
                        dpi=int(parts[9]),
                    )
                )
            except ValueError:
                continue
        return instances

    def get_instance(self, index: int) -> LDInstance | None:
        for inst in self.list_instances():
            if inst.index == index:
                return inst
        return None

    def is_running(self, index: int) -> bool:
        inst = self.get_instance(index)
        return bool(inst and inst.in_android)

    def launch(self, index: int) -> None:
        logger.info("正在啟動雷電模擬器實例 #%d ...", index)
        self._run_console("launch", "--index", str(index))

    def quit(self, index: int) -> None:
        logger.info("正在關閉雷電模擬器實例 #%d 以釋放系統資源...", index)
        self._run_console("quit", "--index", str(index))

    def ensure_running(self, index: int, timeout_sec: int = 120) -> LDInstance:
        """確保目標模擬器已開機進入 Android 桌面."""
        inst = self.get_instance(index)
        if inst is None:
            raise RuntimeError(f"找不到編號 {index} 的雷電模擬器實例，請檢查多開器列表")

        if inst.in_android:
            logger.info("雷電模擬器 #%d（%s，%dx%d）已在執行中", inst.index, inst.name, inst.width, inst.height)
            return inst

        self.launch(index)
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            time.sleep(3.0)
            cur = self.get_instance(index)
            if cur and cur.in_android:
                logger.info("雷電模擬器 #%d 已進入系統，等待服務就緒...", index)
                time.sleep(4.0)
                return cur
        raise TimeoutError(f"等待雷電模擬器 #{index} 開機超過 {timeout_sec} 秒")
