"""ADB 裝置操作模組：穩定截圖、1280x720 邏輯座標自動縮放、隨機防誤觸點擊與 App 控制."""

from __future__ import annotations

from pathlib import Path
import random
import subprocess
import time
from typing import Callable

import cv2
import numpy as np

from al_bot.device.ldplayer import LDPlayerController
from al_bot.logger import get_logger

logger = get_logger("adb")

LOGICAL_WIDTH = 1280
LOGICAL_HEIGHT = 720

KNOWN_AZURLANE_PACKAGES = [
    "com.hkmanjuu.azurlane.gp",  # 繁中服（台服）
    "com.bilibili.azurlane",  # 國服 Bilibili
    "com.YoStarJP.AzurLane",  # 日服
    "com.YoStarEN.AzurLane",  # 國際服
]


class DeviceError(RuntimeError):
    """ADB 或模擬器通訊失敗異常."""


class DeviceLostError(DeviceError):
    """模擬器已關閉或 ADB 整個斷線；再試也沒有用，後面的任務都不能跑."""


# 單次截圖的最多嘗試次數
CAPTURE_ATTEMPTS = 6


class ADBDevice:
    """管理單一雷電模擬器的 ADB 連線、畫面擷取與觸控操作."""

    def __init__(
        self,
        ldplayer: LDPlayerController,
        instance_index: int = 0,
        serial: str = "",
        action_delay_range: tuple[float, float] = (0.45, 0.95),
        click_jitter_px: int = 5,
    ) -> None:
        self.ldplayer = ldplayer
        self.instance_index = instance_index
        self.serial = serial.strip()
        self.action_delay_range = action_delay_range
        self.click_jitter_px = max(0, click_jitter_px)
        self.screen_width: int = LOGICAL_WIDTH
        self.screen_height: int = LOGICAL_HEIGHT
        self._stop_checker: Callable[[], bool] | None = None

    def set_stop_checker(self, checker: Callable[[], bool] | None) -> None:
        self._stop_checker = checker

    def _check_stop(self) -> None:
        if self._stop_checker and self._stop_checker():
            raise InterruptedError("收到使用者停止指令")

    def _run_adb(
        self,
        args: list[str],
        *,
        with_serial: bool = True,
        timeout: int = 20,
        binary: bool = False,
    ) -> subprocess.CompletedProcess:
        cmd = [str(self.ldplayer.adb_path)]
        if with_serial and self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=not binary,
                encoding=None if binary else "utf-8",
                errors=None if binary else "replace",
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except FileNotFoundError as exc:
            raise DeviceError(f"找不到 ADB 執行檔：{self.ldplayer.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise DeviceError(f"ADB 指令逾時：{' '.join(args)}") from exc

    def list_devices(self) -> list[tuple[str, str]]:
        proc = self._run_adb(["devices"], with_serial=False, timeout=10)
        devices: list[tuple[str, str]] = []
        for line in proc.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2:
                devices.append((parts[0], parts[1]))
        return devices

    def connect(self) -> str:
        """自動配對並連接對應實例的 ADB 裝置，同時偵測螢幕實際解析度."""
        expected_emu = f"emulator-{5554 + self.instance_index * 2}"
        expected_tcp = f"127.0.0.1:{5555 + self.instance_index * 2}"

        if not self.serial:
            devices = self.list_devices()
            online = [dev for dev, state in devices if state == "device"]
            if expected_emu in online:
                self.serial = expected_emu
            elif expected_tcp in online:
                self.serial = expected_tcp
            else:
                # 嘗試透過 TCP 主動連線雷電模擬器
                self._run_adb(["connect", expected_tcp], with_serial=False, timeout=10)
                devices = self.list_devices()
                online = [dev for dev, state in devices if state == "device"]
                if expected_tcp in online:
                    self.serial = expected_tcp
                elif expected_emu in online:
                    self.serial = expected_emu
                elif len(online) == 1:
                    self.serial = online[0]
                    logger.info("自動使用唯一在線裝置：%s", self.serial)
                else:
                    raise DeviceError(
                        f"找不到對應實例 #{self.instance_index} 的在線 ADB 裝置"
                        f"（預期 {expected_emu} 或 {expected_tcp}，目前在線：{online}）。"
                        "請確認雷電模擬器已啟動並在設定中開啟『ADB 偵錯』。"
                    )
        else:
            if ":" in self.serial:
                self._run_adb(["connect", self.serial], with_serial=False, timeout=10)

        # 透過一次實際截圖校準畫面寬高（比 wm size 更準確反映橫螢幕狀態）
        raw_img = self.capture_raw()
        self.screen_height, self.screen_width = raw_img.shape[:2]
        logger.info(
            "已連接 ADB 裝置 %s（實際畫面 %dx%d，邏輯座標自動縮放至 %dx%d）",
            self.serial,
            self.screen_width,
            self.screen_height,
            LOGICAL_WIDTH,
            LOGICAL_HEIGHT,
        )
        return self.serial

    def capture_raw(self) -> np.ndarray:
        """
        擷取裝置原始 BGR 畫面。電腦忙碌時偶爾會逾時；截圖不影響遊戲，可以安全重試，
        避免一次卡頓就讓打到一半的任務整個中斷（點擊則不重試，以免重複點到）。
        """
        for attempt in range(1, CAPTURE_ATTEMPTS + 1):
            try:
                return self._capture_once()
            except DeviceError as exc:
                if attempt >= 3 and self._is_gone():
                    raise DeviceLostError("模擬器已關閉或斷線") from exc
                if attempt == CAPTURE_ATTEMPTS:
                    raise
                logger.warning("截圖失敗（第 %d/%d 次）：%s，稍後重試", attempt, CAPTURE_ATTEMPTS, exc)
                self.sleep(min(8.0, 2.0 * attempt))
                if self.serial and ":" in self.serial:
                    self._run_adb(["connect", self.serial], with_serial=False, timeout=10)
        raise DeviceError("截圖失敗")

    def _is_gone(self) -> bool:
        """裝置清單裡已經沒有這台模擬器；連清單都讀不到時不下結論."""
        try:
            return bool(self.serial) and all(dev != self.serial for dev, _ in self.list_devices())
        except Exception:
            return False

    def _capture_once(self) -> np.ndarray:
        self._check_stop()
        proc = self._run_adb(["exec-out", "screencap", "-p"], timeout=15, binary=True)
        if proc.returncode != 0 or not proc.stdout:
            raise DeviceError(f"截圖失敗（returncode={proc.returncode}）")
        data = np.frombuffer(proc.stdout, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            # 某些舊版 Windows ADB 會將 \n 轉成 \r\n，嘗試修正後重解
            fixed = proc.stdout.replace(b"\r\n", b"\n")
            img = cv2.imdecode(np.frombuffer(fixed, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise DeviceError("無法解碼 ADB 截圖 PNG 資料")
        self.screen_height, self.screen_width = img.shape[:2]
        return img

    def screenshot(self) -> np.ndarray:
        """擷取畫面並正規化縮放至標準 1280x720 BGR 影像."""
        raw = self.capture_raw()
        if raw.shape[1] == LOGICAL_WIDTH and raw.shape[0] == LOGICAL_HEIGHT:
            return raw
        return cv2.resize(raw, (LOGICAL_WIDTH, LOGICAL_HEIGHT), interpolation=cv2.INTER_AREA)

    def scale_point(self, x: int | float, y: int | float) -> tuple[int, int]:
        """將 1280x720 邏輯座標換算為實際模擬器像素座標."""
        sx = int(round(x * self.screen_width / LOGICAL_WIDTH))
        sy = int(round(y * self.screen_height / LOGICAL_HEIGHT))
        sx = max(0, min(self.screen_width - 1, sx))
        sy = max(0, min(self.screen_height - 1, sy))
        return sx, sy

    def sleep(self, seconds: float) -> None:
        """可被中斷的安全休眠."""
        end = time.time() + seconds
        while time.time() < end:
            self._check_stop()
            time.sleep(min(0.25, max(0.0, end - time.time())))

    def _random_action_delay(self) -> None:
        lo, hi = self.action_delay_range
        if hi > 0:
            self.sleep(random.uniform(lo, max(lo, hi)))

    def tap(
        self,
        x: int | float,
        y: int | float,
        *,
        jitter: int | None = None,
        delay: bool = True,
        label: str = "",
    ) -> tuple[int, int]:
        """點擊 1280x720 邏輯座標（自動套用隨機偏移與解析度縮放）."""
        self._check_stop()
        j = self.click_jitter_px if jitter is None else jitter
        lx = x + (random.randint(-j, j) if j > 0 else 0)
        ly = y + (random.randint(-j, j) if j > 0 else 0)
        lx = max(0, min(LOGICAL_WIDTH - 1, lx))
        ly = max(0, min(LOGICAL_HEIGHT - 1, ly))
        px, py = self.scale_point(lx, ly)
        if label:
            logger.debug("點擊 [%s] 邏輯(%d, %d) -> 實際(%d, %d)", label, lx, ly, px, py)
        proc = self._run_adb(["shell", "input", "tap", str(px), str(py)], timeout=10)
        if proc.returncode != 0:
            raise DeviceError(f"ADB tap 失敗：{proc.stderr.strip()}")
        if delay:
            self._random_action_delay()
        return int(lx), int(ly)

    def swipe(
        self,
        x1: int | float,
        y1: int | float,
        x2: int | float,
        y2: int | float,
        duration_ms: int = 420,
        *,
        delay: bool = True,
    ) -> None:
        """從邏輯座標 (x1, y1) 滑動至 (x2, y2)."""
        self._check_stop()
        px1, py1 = self.scale_point(x1, y1)
        px2, py2 = self.scale_point(x2, y2)
        proc = self._run_adb(
            ["shell", "input", "swipe", str(px1), str(py1), str(px2), str(py2), str(duration_ms)],
            timeout=15,
        )
        if proc.returncode != 0:
            raise DeviceError(f"ADB swipe 失敗：{proc.stderr.strip()}")
        if delay:
            self._random_action_delay()

    def press_back(self) -> None:
        self._check_stop()
        self._run_adb(["shell", "input", "keyevent", "4"], timeout=10)
        self._random_action_delay()

    def list_packages(self) -> list[str]:
        proc = self._run_adb(["shell", "pm", "list", "packages"], timeout=15)
        pkgs: list[str] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("package:"):
                pkgs.append(line.split("package:", 1)[1].strip())
        return pkgs

    def resolve_game_package(self, preferred: str = "") -> str:
        """確認或自動偵測模擬器內已安裝的碧藍航線套件名稱."""
        installed = set(self.list_packages())
        if preferred and preferred in installed:
            return preferred
        for pkg in KNOWN_AZURLANE_PACKAGES:
            if pkg in installed:
                logger.info("自動偵測到碧藍航線套件：%s", pkg)
                return pkg
        for pkg in installed:
            low = pkg.lower()
            if "azurlane" in low or "blhx" in low or "manjuu" in low:
                logger.info("模糊偵測到碧藍航線套件：%s", pkg)
                return pkg
        raise DeviceError(
            f"模擬器內找不到碧藍航線 App（設定為 {preferred or '未指定'}），請先確認已安裝遊戲"
        )

    def get_foreground_package(self) -> str:
        """取得目前前景 Activity/套件資訊（相容 Android 9~14）."""
        proc = self._run_adb(["shell", "dumpsys", "activity", "activities"], timeout=10)
        for line in proc.stdout.splitlines():
            if "topResumedActivity" in line or "mResumedActivity" in line:
                return line.strip()
        proc2 = self._run_adb(["shell", "dumpsys", "window", "windows"], timeout=10)
        for line in proc2.stdout.splitlines():
            if "mCurrentFocus" in line or "mFocusedApp" in line:
                return line.strip()
        return ""

    def is_app_running(self, package_name: str) -> bool | None:
        """遊戲程序還在不在；問不到時回傳 None（不下結論）."""
        try:
            proc = self._run_adb(["shell", "pidof", package_name, "||", "echo", "gone"], timeout=10)
        except DeviceError:
            return None
        out = proc.stdout.strip()
        if proc.returncode != 0 or not out:
            return None
        return out != "gone"

    def resolve_launcher_activity(self, package_name: str) -> str | None:
        """透過 cmd package resolve-activity 查詢 App 主啟動 Activity（相容 Android 14 無 monkey 環境）."""
        proc = self._run_adb(
            ["shell", "cmd", "package", "resolve-activity", "--brief", package_name],
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if "/" in line and package_name in line:
                return line
        return None

    def start_app(self, package_name: str) -> str:
        """啟動指定 App（若未在前景）；優先使用 ldconsole runapp，再回退 am start 與 monkey."""
        pkg = self.resolve_game_package(package_name)
        fg = self.get_foreground_package()
        if pkg in fg:
            logger.info("碧藍航線（%s）已在前景執行", pkg)
            return pkg
        logger.info("正在啟動碧藍航線（%s）...", pkg)

        # 方法 1：透過雷電 ldconsole runapp 啟動（LDPlayer 14 最穩定）
        try:
            self.ldplayer._run_console("runapp", "--index", str(self.instance_index), "--packagename", pkg)
            self.sleep(2.5)
            if pkg in self.get_foreground_package():
                logger.info("已透過 ldconsole runapp 成功啟動：%s", pkg)
                return pkg
        except Exception as exc:
            logger.warning("ldconsole runapp 失敗：%s", exc)

        # 方法 2：解析 Launcher Activity 並以 am start 啟動
        component = self.resolve_launcher_activity(pkg)
        if component:
            proc = self._run_adb(["shell", "am", "start", "-n", component], timeout=15)
            if proc.returncode == 0 and "Error" not in proc.stdout and "Error" not in proc.stderr:
                logger.info("已透過 am start 啟動：%s", component)
                return pkg
            logger.warning("am start 啟動警告：%s %s", proc.stdout.strip(), proc.stderr.strip())

        # 方法 3：舊版 Android 備用 monkey
        self._run_adb(
            ["shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1"],
            timeout=15,
        )
        return pkg

    def restart_app(self, package_name: str) -> str:
        """強制關閉遊戲再重新啟動（只用在卡在標題畫面時）."""
        pkg = self.resolve_game_package(package_name)
        self._run_adb(["shell", "am", "force-stop", pkg], timeout=15)
        self.sleep(2.0)
        return self.start_app(pkg)

    def save_screenshot(self, path: Path, image: np.ndarray | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = image if image is not None else self.screenshot()
        # 使用 imencode 支援中文路徑（如 e:\碧藍\...）
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise DeviceError("編碼 PNG 失敗")
        path.write_bytes(buf.tobytes())
        return path
