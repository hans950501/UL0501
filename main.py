"""碧藍航線繁中服自動代打工具（雷電模擬器版）統一進入點.

常用啟動方式：
  python main.py                  # 啟動輕量 Web 控制台 + 內建每日排程器（自動開啟瀏覽器）
  python main.py --no-browser     # 啟動 Web 控制台 + 排程器（不自動開瀏覽器）
  python main.py --daemon         # 純背景低資源每日排程常駐（不開 Web 伺服器）
  python main.py --run all        # 無頭執行一次（每日副本 + 每日例行 + 大型作戰）後立即退出
  python main.py --run daily      # 無頭執行一次每日副本 + 每日例行
  python main.py --run opsi       # 無頭執行一次大型作戰
  python main.py --test-adb       # 檢測雷電模擬器多開、ADB 連線、螢幕解析度與遊戲套件
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import webbrowser

from al_bot.config import ConfigManager
from al_bot.device.adb import ADBDevice
from al_bot.device.ldplayer import LDPlayerController
from al_bot.engine.runner import BotRunner
from al_bot.engine.scheduler import DailyScheduler
from al_bot.logger import get_logger, setup_logging
from al_bot.web.server import start_web_server


def _cmd_test_adb(cfg_mgr: ConfigManager) -> int:
    logger = get_logger("cli")
    emu = cfg_mgr.data.get("emulator", {})
    ld = LDPlayerController(emu.get("ldplayer_dir"))
    logger.info("雷電模擬器目錄：%s", ld.base_dir)
    logger.info("ldconsole 路徑：%s（存在：%s）", ld.ldconsole_path, ld.ldconsole_path.exists())
    logger.info("adb 路徑：%s（存在：%s）", ld.adb_path, ld.adb_path.exists())

    instances = ld.list_instances()
    logger.info("偵測到 %d 個雷電實例：", len(instances))
    for inst in instances:
        status = "執行中" if inst.in_android else "已關閉"
        logger.info(
            "  #%d %-12s [%s] 解析度=%dx%d DPI=%d 預期ADB=%s",
            inst.index,
            inst.name,
            status,
            inst.width,
            inst.height,
            inst.dpi,
            inst.expected_emulator_serial,
        )

    idx = int(emu.get("instance_index", 0))
    if not ld.is_running(idx):
        logger.warning("設定目標實例 #%d 目前未啟動，請先開啟模擬器再測試 ADB 截圖。", idx)
        return 0

    dev = ADBDevice(ld, instance_index=idx, serial=str(emu.get("adb_serial", "")))
    try:
        serial = dev.connect()
        img = dev.screenshot()
    except Exception as exc:
        logger.error("ADB 連線檢測未通過：%s", exc)
        logger.info("解決方式：請在雷電模擬器右上角『設定 -> 其他設定 -> ADB 偵錯』切換為『開啟本地連線』並重啟模擬器後再試。")
        return 1
    logger.info("ADB 連線成功：%s，已擷取正規化畫面 %dx%d", serial, img.shape[1], img.shape[0])
    try:
        pkg = dev.resolve_game_package(str(emu.get("package_name", "")))
        logger.info("已確認碧藍航線套件：%s", pkg)
    except Exception as exc:
        logger.warning("套件偵測提醒：%s", exc)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="碧藍航線繁中服自動代打工具（雷電模擬器版）")
    parser.add_argument("--config", type=str, default=None, help="指定設定檔 YAML 路徑")
    parser.add_argument(
        "--run",
        nargs="+",
        choices=[
            "all",
            "daily",
            "daily_raids",
            "daily_hard",
            "daily_routine",
            "research",
            "pvp",
            "meta_assist",
            "event_shop",
            "dock_cleanup",
            "opsi_shop",
            "opsi",
        ],
        help="立即無頭執行指定任務並結束",
    )
    parser.add_argument("--daemon", action="store_true", help="純背景低資源每日排程常駐（不啟動 Web UI）")
    parser.add_argument("--no-browser", action="store_true", help="啟動 Web 控制台時不自動開啟瀏覽器")
    parser.add_argument("--host", type=str, default=None, help="覆寫 Web 伺服器監聽位址")
    parser.add_argument("--port", type=int, default=None, help="覆寫 Web 伺服器埠號")
    parser.add_argument("--test-adb", action="store_true", help="檢測雷電模擬器與 ADB 連線狀態")
    parser.add_argument("--debug", action="store_true", help="開啟詳細除錯日誌")

    args = parser.parse_args(argv)
    setup_logging(level=logging.DEBUG if args.debug else logging.INFO)
    logger = get_logger("main")

    cfg_mgr = ConfigManager(args.config)

    if args.test_adb:
        return _cmd_test_adb(cfg_mgr)

    runner = BotRunner(cfg_mgr)

    # 模式 1：無頭單次執行（最適合 Windows 工作排程器，平時 0 MB 佔用）
    if args.run:
        results = runner.run_sync(args.run, trigger="命令列無頭執行")
        ok = all(r.success for r in results) if results else (runner.state != "error")
        return 0 if ok else 1

    scheduler = DailyScheduler(cfg_mgr, runner)
    scheduler.start()

    # 模式 2：純背景排程常駐
    if args.daemon:
        logger.info("已進入純背景低資源排程模式，按 Ctrl+C 結束。")
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            logger.info("正在安全關閉背景排程器...")
            runner.stop()
            scheduler.stop()
            return 0

    # 模式 3：輕量本機 Web 控制台 + 背景排程器
    server = start_web_server(cfg_mgr, runner, scheduler, host=args.host, port=args.port)
    bind_host, bind_port = server.server_address
    url = f"http://{bind_host}:{bind_port}"
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    logger.info("請在瀏覽器開啟控制台：%s（關閉瀏覽器分頁不影響背景自動排程，按 Ctrl+C 結束程式）", url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("正在關閉 Web 控制台與排程器...")
    finally:
        runner.stop()
        scheduler.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
