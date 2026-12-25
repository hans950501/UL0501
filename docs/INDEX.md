# 文件索引

| 想知道 | 看這裡 |
| --- | --- |
| 專案用途與安裝 | [README](../README.md) |
| AI 與協作規則 | [AGENTS](../AGENTS.md) |
| 怎麼貢獻 | [CONTRIBUTING](../CONTRIBUTING.md) |
| 安全問題怎麼報 | [SECURITY](../SECURITY.md) |
| 版本變更 | [CHANGELOG](../CHANGELOG.md) |
| GitHub 設定做到哪 | [GITHUB-SETUP](GITHUB-SETUP.md) |
| 按鈕範本怎麼採樣 | [assets/templates/README.txt](../assets/templates/README.txt) |

## 任務 → 程式 → 測試

| 任務 | 程式 | 測試 |
| --- | --- | --- |
| 模擬器啟動 / ADB | `al_bot/device/` | `tests/test_core.py` |
| 畫面辨識 / OCR | `al_bot/vision/` | `tests/test_core.py` |
| 判斷目前是哪個畫面 | `al_bot/game/screen.py` | `tests/test_screen.py` |
| 導航與鑽石防呆 | `al_bot/game/navigator.py` | `tests/test_core.py`（`detect_dialog_gem_danger`） |
| 每日任務、委託、學院、科研 | `al_bot/game/tasks/daily_*.py`、`research.py` | `tests/test_core.py` |
| 船塢整理 | `al_bot/game/tasks/dock_cleanup.py` | `tests/test_dock_flow.py`、`tests/test_core.py` |
| 大型作戰與商店 | `al_bot/game/tasks/opsi*.py` | `tests/test_screen.py`（畫面判讀）＋ 實機 |
| 大世界打法與依據 | [OPSI_STRATEGY.md](OPSI_STRATEGY.md) | — |
| 排程與執行（含防止兩個程式同時操作） | `al_bot/engine/` | `tests/test_core.py`、`tests/test_screen.py` |
| Web 控制台 | `al_bot/web/` | `tests/test_core.py` |
| 打包 Windows 發行版 | `packaging/build.ps1`、`packaging/azurlane_bot.spec` | `tests/test_core.py`（`_project_root`）＋ 實機執行 exe |
