"""純標準庫輕量 Web 控制台伺服器：關閉瀏覽器後待機不渲染、不佔多餘資源."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from al_bot.config import (
    ConfigManager,
    DEFAULT_TASK_ORDER,
    GUILD_LOGISTICS_ITEMS,
    OPSI_MISSION_ITEMS,
    OPSI_SHOP_ITEMS,
    OPSI_SHOP_RECOMMENDED_ENABLED,
    RESEARCH_TYPES,
    TASK_ORDER_ITEMS,
)
from al_bot.engine.runner import BotRunner
from al_bot.engine.windows_tasks import SCHEDULE_SLOTS, WindowsTaskWatcher, apply_schedules
from al_bot.logger import get_logger, memory_log_handler

logger = get_logger("web")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class _AppContext:
    def __init__(
        self,
        cfg_mgr: ConfigManager,
        runner: BotRunner,
    ) -> None:
        self.cfg_mgr = cfg_mgr
        self.runner = runner
        self.windows_tasks = WindowsTaskWatcher()


def _make_handler(ctx: _AppContext):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # 避免每筆輪詢 API 塞滿主控台日誌
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    html_bytes = (STATIC_DIR / "index.html").read_bytes()
                    self._send_bytes(html_bytes, "text/html; charset=utf-8")
                    return

                if path == "/api/status":
                    data = ctx.runner.get_status()
                    data["schedule"] = ctx.windows_tasks.info()
                    # 舊版的內建排程已移除；以前靠它跑的玩家要重新套用
                    data["schedule"]["legacy_enabled"] = bool(ctx.cfg_mgr.data.get("schedule", {}).get("enabled"))
                    data["schedule"]["slots"] = SCHEDULE_SLOTS
                    self._send_json(data)
                    return

                if path == "/api/config":
                    self._send_json(
                        {
                            **ctx.cfg_mgr.data,
                            "_meta": {
                                "research_types": RESEARCH_TYPES,
                                "guild_items": GUILD_LOGISTICS_ITEMS,
                                "opsi_mission_items": OPSI_MISSION_ITEMS,
                                "opsi_shop_items": OPSI_SHOP_ITEMS,
                                "opsi_shop_recommended": OPSI_SHOP_RECOMMENDED_ENABLED,
                                "task_order_items": TASK_ORDER_ITEMS,
                                "default_task_order": DEFAULT_TASK_ORDER,
                            },
                        }
                    )
                    return

                if path == "/api/logs":
                    qs = parse_qs(parsed.query)
                    since = int((qs.get("since") or ["0"])[0])
                    self._send_json({"logs": memory_log_handler.get_logs(since_id=since)})
                    return

                if path == "/api/screenshot":
                    jpg, _, _ = ctx.runner.capture_preview()
                    self._send_bytes(jpg, "image/jpeg")
                    return

                self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                logger.warning("GET %s 錯誤：%s", path, exc)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/config":
                    patch = self._read_json_body()
                    updated = ctx.cfg_mgr.update(patch)
                    logger.info("已透過 Web 控制台更新並儲存設定檔")
                    self._send_json({"ok": True, "config": updated})
                    return

                if path == "/api/schedule":
                    origin = self.headers.get("Origin")
                    if origin and urlparse(origin).netloc != self.headers.get("Host"):
                        self._send_json({"ok": False, "error": "只能從控制台設定排程"}, status=HTTPStatus.FORBIDDEN)
                        return
                    order = ctx.cfg_mgr.data.get("schedule", {}).get("task_order")
                    try:
                        apply_schedules(self._read_json_body().get("schedules") or [], order)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return
                    finally:
                        ctx.windows_tasks.reload()
                    self._send_json({"ok": True})
                    return

                if path == "/api/run":
                    body = self._read_json_body()
                    tasks = body.get("tasks") or ["all"]
                    started = ctx.runner.start_async(tasks, trigger="Web控制台")
                    if not started:
                        self._send_json({"ok": False, "error": "已有任務正在執行中"}, status=HTTPStatus.CONFLICT)
                        return
                    self._send_json({"ok": True})
                    return

                if path == "/api/stop":
                    stopped = ctx.runner.stop()
                    self._send_json({"ok": stopped})
                    return

                if path == "/api/logs/clear":
                    memory_log_handler.clear()
                    self._send_json({"ok": True})
                    return

                if path == "/api/ocr_test":
                    boxes = ctx.runner.run_ocr_on_preview()
                    self._send_json({"ok": True, "boxes": boxes})
                    return

                if path == "/api/template":
                    body = self._read_json_body()
                    name = str(body.get("name", "")).strip()
                    x1 = int(body["x1"])
                    y1 = int(body["y1"])
                    x2 = int(body["x2"])
                    y2 = int(body["y2"])
                    filename = ctx.runner.save_template_from_preview(name, x1, y1, x2, y2)
                    self._send_json({"ok": True, "filename": filename})
                    return

                self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                logger.warning("POST %s 錯誤：%s", path, exc)
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return DashboardHandler


def start_web_server(
    cfg_mgr: ConfigManager,
    runner: BotRunner,
    *,
    host: str | None = None,
    port: int | None = None,
) -> ThreadingHTTPServer:
    web_cfg = cfg_mgr.data.get("web", {})
    bind_host = host if host is not None else str(web_cfg.get("host", "127.0.0.1"))
    bind_port = int(port if port is not None else web_cfg.get("port", 8765))
    ctx = _AppContext(cfg_mgr, runner)
    server = ThreadingHTTPServer((bind_host, bind_port), _make_handler(ctx))
    actual_host, actual_port = server.server_address
    logger.info("輕量 Web 控制台已啟動：http://%s:%d", actual_host, actual_port)
    return server
