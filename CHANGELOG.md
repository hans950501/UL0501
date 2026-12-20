# 變更紀錄

格式參考 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。

## [Unreleased]

## [0.1.0] - 2026-12-21
第一個正式發行版。

### Added
- Windows 免安裝版：`AzurLaneBot-v0.1.0-win64.zip`，內含 Python 與 RapidOCR 模型。`AzurLaneBot.exe` 開控制台，`AzurLaneBotW.exe` 無視窗給排程用；設定與日誌放在 exe 旁邊。打包腳本：`packaging/build.ps1`。
- `register_task.ps1` 偵測到 `AzurLaneBotW.exe` 時改用它建立排程。
- 首次發布功能：LDPlayer + Web 控制台 + 每日自訂任務與大型作戰。
- 大型作戰：Gear Lab 刷取、戰略搜索、港口 HUD 恢復。
- 大型作戰商店：Gear Lab 與 +13 港口商店自動購買、一鍵推薦預設、拖曳排序。
- 全域零鑽石消費防呆（所有對話框與後宅餵食）。
- 倉庫治理（依 waydefu/agent-skills `repository-governance-bootstrap` 公開倉庫範本）：`AGENTS.md`（`CLAUDE.md` 引用之）、CI `final-gate`（actions 釘 SHA）、issue 表單、PR 範本、標籤字典與主分支規則集、`docs/INDEX.md`、`docs/GITHUB-SETUP.md`、`SECURITY.md`、`CONTRIBUTING.md`、Dependabot、`.gitattributes`、`.editorconfig`。
### Fixed
- 活動總覽頁左側「每月簽到」分頁被誤判為簽到彈窗，反覆點擊下方空白處而無法回母港；改為點右上角回主頁。

### Known issues
- 每日流程仍有多項任務無法進入或回報 0 次，見 #5。

[Unreleased]: https://github.com/hans950501/UL0501/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hans950501/UL0501/releases/tag/v0.1.0
