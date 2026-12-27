"""任務執行引擎：協調雷電模擬器生命週期、ADB 連線、視覺辨識、任務排隊與安全中斷."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import threading
import time
from typing import Any

import cv2
import numpy as np

from al_bot.config import ConfigManager, DEFAULT_TASK_ORDER
from al_bot.device.adb import ADBDevice, DeviceError, DeviceLostError
from al_bot.device.ldplayer import LDPlayerController
from al_bot.engine.instance_lock import InstanceBusyError, InstanceLock
from al_bot.engine.keep_awake import set_keep_awake
from al_bot.game.navigator import (
    AccountLoginRequiredError,
    DockFullError,
    GameCrashedError,
    GameMaintenanceError,
    GameNavigator,
    GameUpdateRequiredError,
)
from al_bot.game.tasks import (
    BaseTask,
    DailyHardTask,
    DailyPvpTask,
    DailyRaidsTask,
    DailyRoutineTask,
    DockCleanupTask,
    EventShopTask,
    MetaAssistTask,
    MissionClaimTask,
    OperationSirenTask,
    OpsiShopTask,
    ResearchTask,
    TaskResult,
)
from al_bot.game.tasks.base import seconds_to_daily_reset
from al_bot.logger import get_logger
from al_bot.vision.matcher import ScreenVision

logger = get_logger("runner")

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "daily_raids": DailyRaidsTask,
    "daily_hard": DailyHardTask,
    "daily_routine": DailyRoutineTask,
    "research": ResearchTask,
    "pvp": DailyPvpTask,
    "meta_assist": MetaAssistTask,
    "event_shop": EventShopTask,
    "dock_cleanup": DockCleanupTask,
    "opsi_shop": OpsiShopTask,
    "opsi": OperationSirenTask,
    "mission_claim": MissionClaimTask,
}
CLAIM_BEFORE_RESET_SEC = 30 * 60  # 離換日不到這麼久時，每開始一項任務前都先把獎勵領掉


def sort_tasks_by_order(tasks: list[str], custom_order: list[str] | None) -> list[str]:
    """依使用者自訂的任務順序排序（未列出的新任務會依預設順序補在後方，不遺漏）."""
    order_list: list[str] = []
    for t in (custom_order or []):
        if t in TASK_REGISTRY and t not in order_list:
            order_list.append(t)
    for t in DEFAULT_TASK_ORDER:
        if t not in order_list:
            order_list.append(t)
    rank = {t: i for i, t in enumerate(order_list)}
    return sorted(tasks, key=lambda t: rank.get(t, len(order_list)))


class BotRunner:
    """線程安全的代打引擎，支援 Web 介面背景呼叫與 CLI 同步無頭執行."""

    def __init__(self, config_manager: ConfigManager) -> None:
        self.cfg_mgr = config_manager
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.state: str = "idle"  # idle | running | stopping | error
        self.current_task: str = ""
        self.last_run_at: str = ""
        self.last_finish_at: str = ""
        self.last_error: str = ""
        self.was_busy = False  # 上次執行因為另一個程式占用模擬器而沒跑
        self._started_emulator = False  # 模擬器是這次執行才打開的
        self.last_results: list[dict[str, Any]] = []
        self._vision: ScreenVision | None = None
        self._last_preview_img: np.ndarray | None = None

    def _get_vision(self) -> ScreenVision:
        cfg = self.cfg_mgr.data
        rt = cfg.get("runtime", {})
        if self._vision is None:
            self._vision = ScreenVision(
                ocr_confidence=float(rt.get("ocr_confidence", 0.55)),
                template_threshold=float(rt.get("template_threshold", 0.80)),
            )
        else:
            self._vision.ocr.min_confidence = float(rt.get("ocr_confidence", 0.55))
            self._vision.template_threshold = float(rt.get("template_threshold", 0.80))
        return self._vision

    def _build_ldplayer(self) -> LDPlayerController:
        emu = self.cfg_mgr.data.get("emulator", {})
        return LDPlayerController(emu.get("ldplayer_dir"))

    def _build_device(self, ldplayer: LDPlayerController) -> ADBDevice:
        cfg = self.cfg_mgr.data
        emu = cfg.get("emulator", {})
        rt = cfg.get("runtime", {})
        dev = ADBDevice(
            ldplayer=ldplayer,
            instance_index=int(emu.get("instance_index", 0)),
            serial=str(emu.get("adb_serial", "")),
            action_delay_range=(
                float(rt.get("action_delay_min", 0.45)),
                float(rt.get("action_delay_max", 0.95)),
            ),
            click_jitter_px=int(rt.get("click_jitter_px", 5)),
        )
        dev.set_stop_checker(self._stop_event.is_set)
        return dev

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def get_status(self) -> dict[str, Any]:
        ld = self._build_ldplayer()
        instances: list[dict[str, Any]] = []
        ld_error = ""
        try:
            instances = [inst.to_dict() for inst in ld.list_instances()]
        except Exception as exc:
            ld_error = str(exc)

        vision = self._get_vision()
        return {
            "state": self.state,
            "running": self.is_running,
            "current_task": self.current_task,
            "last_run_at": self.last_run_at,
            "last_finish_at": self.last_finish_at,
            "last_error": self.last_error,
            "last_results": self.last_results,
            "ldplayer_dir": str(ld.base_dir),
            "ldplayer_error": ld_error,
            "instances": instances,
            "templates": vision.list_templates(),
        }

    def start_async(self, task_names: list[str] | None = None, *, trigger: str = "手動") -> bool:
        """在背景執行緒啟動指定任務清單."""
        with self._lock:
            if self.is_running:
                logger.warning("已有任務正在執行中，忽略此次觸發（%s）", trigger)
                return False
            self._stop_event.clear()
            self.state = "running"
            self.last_error = ""
            tasks = self._normalize_task_names(task_names)
            self._worker_thread = threading.Thread(
                target=self._run_worker,
                args=(tasks, trigger),
                name="ALBotWorker",
                daemon=True,
            )
            self._worker_thread.start()
            return True

    def run_sync(self, task_names: list[str] | None = None, *, trigger: str = "命令列") -> list[TaskResult]:
        """同步執行指定任務（供 CLI 與 Windows 工作排程器使用，執行完即退出釋放記憶體）."""
        with self._lock:
            if self.is_running:
                raise RuntimeError("已有任務正在執行中")
            self._stop_event.clear()
            self.state = "running"
            self.last_error = ""
        tasks = self._normalize_task_names(task_names)
        return self._run_worker(tasks, trigger)

    def stop(self) -> bool:
        """安全通知正在運行的任務中止."""
        if not self.is_running:
            return False
        logger.warning("收到停止請求，正在安全中止當前任務...")
        self._stop_event.set()
        self.state = "stopping"
        return True

    @staticmethod
    def _clean_dock(nav: GameNavigator, cfg: dict[str, Any]) -> TaskResult:
        """船塢已滿時自動整理；整理本身出錯只算這次沒清到，不拖垮後面的任務."""
        stop_on_dock_full, nav.stop_on_dock_full = nav.stop_on_dock_full, False  # 正在處理這件事，不用再通報
        try:
            return DockCleanupTask(nav, cfg).run()
        except (
            InterruptedError, AccountLoginRequiredError, GameUpdateRequiredError, GameMaintenanceError,
            DeviceLostError, GameCrashedError,
        ):
            raise
        except Exception as exc:
            logger.exception("整理船塢發生異常：%s", exc)
            return TaskResult(DockCleanupTask.display_name, False, f"執行異常：{exc}")
        finally:
            nav.stop_on_dock_full = stop_on_dock_full

    def other_running_emulators(self) -> list[str]:
        """本工具以外、還在執行的雷電實例名稱（例如別的遊戲的自動化正在用）."""
        mine = int(self.cfg_mgr.data.get("emulator", {}).get("instance_index", 0))
        return [i.name for i in self._build_ldplayer().list_instances() if i.index != mine and i.in_android]

    def close_emulator_if_started(self) -> None:
        """關掉這次執行才打開的模擬器；玩家本來就開著的不動."""
        if self._started_emulator:
            ld, index = self._build_ldplayer(), int(self.cfg_mgr.data.get("emulator", {}).get("instance_index", 0))
            ld.quit(index)
            # 還沒關完就睡眠的話，醒來才會繼續關，下一趟會撞上關到一半的模擬器
            deadline = time.time() + 30
            while ld.is_running(index) and time.time() < deadline:
                time.sleep(1.0)
            time.sleep(3.0)

    def _normalize_task_names(self, task_names: list[str] | None) -> list[str]:
        custom_order = self.cfg_mgr.data.get("schedule", {}).get("task_order")
        if not task_names or "all" in task_names:
            # 優先依玩家自訂順序執行（預設：時效性任務 -> 戰鬥類日常）
            return sort_tasks_by_order(list(DEFAULT_TASK_ORDER), custom_order)
        expanded: list[str] = []
        for name in task_names:
            if name == "daily":
                daily_defaults = [
                    "daily_routine",
                    "research",
                    "event_shop",
                    "daily_raids",
                    "daily_hard",
                    "pvp",
                ]
                expanded.extend(sort_tasks_by_order(daily_defaults, custom_order))
            elif name in TASK_REGISTRY:
                expanded.append(name)
        # 去重保持順序
        return list(dict.fromkeys(expanded))

    def _recover_from_crash(
        self, exc: Exception, ld: LDPlayerController, nav: GameNavigator, emu_cfg: dict[str, Any], used: int
    ) -> int:
        """
        模擬器或遊戲閃退後重新開啟並回到遊戲，回傳累計重開次數；超過上限就把原本的錯誤丟出去。
        帳號登出、維護中、要更新等狀況照樣停下來，不會硬重開。
        """
        limit = max(0, int(emu_cfg.get("max_crash_restarts", 3)))
        index = int(emu_cfg.get("instance_index", 0))
        while True:
            if self._stop_event.is_set():
                raise InterruptedError("收到使用者停止指令")
            if used >= limit or (isinstance(exc, DeviceLostError) and not emu_cfg.get("auto_launch", True)):
                raise exc
            used += 1
            resume, self.current_task = self.current_task, "閃退後重新開啟"
            logger.warning("%s，自動重新開啟（第 %d/%d 次），之後接著做【%s】", exc, used, limit, resume)
            try:
                nav.device.sleep(5.0)  # 剛關閉時雷電的狀態還沒更新
                if emu_cfg.get("auto_launch", True):
                    ld.ensure_running(index, timeout_sec=int(emu_cfg.get("boot_timeout_sec", 120)))
                self._reconnect(nav.device)
                nav.ensure_game_ready(auto_start=True, timeout_sec=180)
                self.current_task = resume
                return used
            except (DeviceLostError, GameCrashedError) as again:
                self.current_task = resume
                exc = again

    @staticmethod
    def _reconnect(device: ADBDevice, timeout_sec: int = 90) -> None:
        """模擬器剛開機時 ADB 要過一會才連得上."""
        deadline = time.time() + timeout_sec
        while True:
            try:
                device.connect()
                return
            except DeviceError:
                if time.time() >= deadline:
                    raise
                device.sleep(3.0)

    def _run_worker(self, task_names: list[str], trigger: str) -> list[TaskResult]:
        self.last_run_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.last_results = []
        self.was_busy = self._started_emulator = False
        results: list[TaskResult] = []
        cfg = self.cfg_mgr.load()
        emu_cfg = cfg.get("emulator", {})
        rt_cfg = cfg.get("runtime", {})

        ld = self._build_ldplayer()
        instance_idx = int(emu_cfg.get("instance_index", 0))
        started_successfully = False
        lock = InstanceLock(instance_idx)

        try:
            # 必須在碰模擬器之前取得：排程與桌面版曾同時操作同一台而互相搶畫面
            lock.acquire()
            set_keep_awake(True)
            self._started_emulator = not ld.is_running(instance_idx)
            logger.info("=== 開始代打批次（觸發方式：%s，任務：%s）===", trigger, ", ".join(task_names))
            self.current_task = "準備雷電模擬器"

            if emu_cfg.get("auto_launch", True):
                ld.ensure_running(instance_idx, timeout_sec=int(emu_cfg.get("boot_timeout_sec", 120)))
            elif not ld.is_running(instance_idx):
                raise RuntimeError(f"雷電模擬器實例 #{instance_idx} 未啟動，且未勾選自動啟動模擬器")

            self.current_task = "連接 ADB 與啟動遊戲"
            device = self._build_device(ld)
            device.connect()

            vision = self._get_vision()
            nav = GameNavigator(
                device=device,
                vision=vision,
                package_name=str(emu_cfg.get("package_name", "com.hkmanjuu.azurlane.gp")),
                stop_on_dock_full=bool(rt_cfg.get("stop_on_dock_full", True)),
                save_error_screenshots=bool(rt_cfg.get("save_error_screenshots", True)),
                low_cpu_sleep_sec=float(rt_cfg.get("low_cpu_sleep_sec", 1.5)),
                max_update_mb=float(emu_cfg.get("max_update_mb", 2000)),
            )
            nav.ensure_game_ready(auto_start=bool(emu_cfg.get("auto_start_game", True)))
            started_successfully = True

            dock_cfg = cfg.get("dock_cleanup", {})
            dock_mode = str(dock_cfg.get("mode", "auto_clean")).lower()
            max_cleanups = max(1, int(dock_cfg.get("max_cleanups_per_run", 3)))
            cleanups_done = 0
            crash_restarts = 0

            # 當 mode == auto_clean 時，即使 runtime.stop_on_dock_full 為 false 也讓 navigator 拋出 DockFullError 交由引擎整理
            if dock_mode == "auto_clean":
                nav.stop_on_dock_full = True

            routine_cfg = cfg.get("daily_routine", {})
            can_claim = bool(routine_cfg.get("enabled", True) and routine_cfg.get("missions", True))
            unclaimed = False  # 上次領獎之後又做了別的任務，可能有新達成的獎勵
            queue = deque(task_names)
            while queue or (can_claim and unclaimed):
                if self._stop_event.is_set():
                    raise InterruptedError("收到使用者停止指令")
                # 收菜時領過一次，之後副本、演習、大世界達成的要再領：打大世界前、快換日時、全部做完時
                claim_now = can_claim and unclaimed and (
                    not queue or queue[0] == "opsi" or seconds_to_daily_reset() < CLAIM_BEFORE_RESET_SEC
                )
                t_key = "mission_claim" if claim_now else queue.popleft()
                unclaimed = t_key not in ("mission_claim", "daily_routine")
                task_cls = TASK_REGISTRY[t_key]

                while True:
                    task = task_cls(nav, cfg)
                    self.current_task = task.display_name
                    t0 = time.time()
                    try:
                        res = task.run()
                        elapsed = int(time.time() - t0)
                        logger.info("任務【%s】結束（耗時 %d 秒）：%s", res.name, elapsed, res.summary)
                        results.append(res)
                        self.last_results = [r.to_dict() for r in results]
                        if res.details.get("paused_for_reset"):
                            queue.appendleft(t_key)
                        break
                    except DockFullError as exc:
                        if dock_mode == "auto_clean" and t_key != "dock_cleanup" and cleanups_done < max_cleanups:
                            cleanups_done += 1
                            logger.warning(
                                "偵測到船塢已滿，自動觸發第 %d/%d 次【船塢整理（強化+退役）】後繼續執行 %s...",
                                cleanups_done,
                                max_cleanups,
                                task.display_name,
                            )
                            self.current_task = "船塢已滿自動整理"
                            try:
                                cleanup_res = self._clean_dock(nav, cfg)
                            except (DeviceLostError, GameCrashedError) as crash:
                                crash_restarts = self._recover_from_crash(crash, ld, nav, emu_cfg, crash_restarts)
                                continue
                            results.append(cleanup_res)
                            self.last_results = [r.to_dict() for r in results]
                            if cleanup_res.actions <= 0:
                                logger.error("船塢整理未能釋放出空間（可能皆為受保護艦船），為避免無限循環安全中止 %s", task.display_name)
                                results.append(TaskResult(task.display_name, False, "船塢已滿且無可安全清理艦船，已中止"))
                                self.last_results = [r.to_dict() for r in results]
                                break
                            continue

                        logger.error("%s", exc)
                        res = TaskResult(task.display_name, False, str(exc))
                        results.append(res)
                        self.last_results = [r.to_dict() for r in results]
                        break
                    except (DeviceLostError, GameCrashedError) as exc:
                        crash_restarts = self._recover_from_crash(exc, ld, nav, emu_cfg, crash_restarts)
                        continue
                    except (
                        InterruptedError, AccountLoginRequiredError, GameUpdateRequiredError,
                        GameMaintenanceError,
                    ):
                        raise  # 後面的任務都跑不了；登入視窗也不能存截圖（可能含手機號）
                    except Exception as exc:
                        # 單一任務出錯不拖垮整批：記下失敗、回母港後繼續下一項
                        logger.exception("任務【%s】發生異常，回母港後繼續下一項：%s", task.display_name, exc)
                        nav.save_debug_screenshot(f"{t_key}_exception")
                        results.append(TaskResult(task.display_name, False, f"執行異常：{exc}"))
                        self.last_results = [r.to_dict() for r in results]
                        nav.return_to_main()  # 若連裝置都斷線，這裡會再丟例外而結束整批
                        break

            self.state = "idle"
            logger.info("=== 本次代打批次全部完成 ===")
        except InstanceBusyError as exc:
            self.was_busy = True
            self.state = "idle"
            self.last_error = str(exc)
            logger.warning("%s", exc)
        except InterruptedError as exc:
            self.state = "idle"
            self.last_error = str(exc)
            logger.warning("任務已手動中止：%s", exc)
        except (DeviceLostError, GameCrashedError) as exc:
            self.state = "error"
            self.last_error = f"{exc}，沒有再自動重開，已停止這次執行"
            logger.error("%s", self.last_error)
        except Exception as exc:
            self.state = "error"
            self.last_error = str(exc)
            logger.exception("代打執行發生異常：%s", exc)
        finally:
            self.current_task = ""
            self.last_finish_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if started_successfully and emu_cfg.get("auto_close_after_run", False) and not self._stop_event.is_set():
                try:
                    ld.quit(instance_idx)
                except Exception as exc:
                    logger.warning("自動關閉雷電模擬器失敗：%s", exc)
            set_keep_awake(False)
            lock.release()
        return results

    # ------------------------------------------------------------------
    # 即時畫面預覽、OCR 測試與範本採樣（供 Web 控制台校準工具使用）
    # ------------------------------------------------------------------
    def capture_preview(self) -> tuple[bytes, int, int]:
        """擷取目前模擬器畫面並回傳 JPEG 位元組（1280x720 邏輯大小）."""
        ld = self._build_ldplayer()
        device = self._build_device(ld)
        device.connect()
        img = device.screenshot()
        self._last_preview_img = img
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("JPEG 畫面編碼失敗")
        return buf.tobytes(), img.shape[1], img.shape[0]

    def run_ocr_on_preview(self) -> list[dict[str, Any]]:
        """對最新預覽畫面執行一次 OCR，回傳所有文字框方便除錯與關鍵字校對."""
        if self._last_preview_img is None:
            self.capture_preview()
        assert self._last_preview_img is not None
        vision = self._get_vision()
        boxes = vision.ocr.scan(self._last_preview_img)
        return [
            {
                "text": b.text,
                "norm_text": b.norm_text,
                "score": round(b.score, 3),
                "x1": b.x1,
                "y1": b.y1,
                "x2": b.x2,
                "y2": b.y2,
            }
            for b in boxes
        ]

    def save_template_from_preview(self, name: str, x1: int, y1: int, x2: int, y2: int) -> str:
        """從最新預覽畫面框選裁切並儲存為按鈕範本 PNG."""
        if self._last_preview_img is None:
            self.capture_preview()
        assert self._last_preview_img is not None
        vision = self._get_vision()
        path = vision.save_template_crop(self._last_preview_img, name, x1, y1, x2, y2)
        return path.name
