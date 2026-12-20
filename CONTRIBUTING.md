# 貢獻指南

## 開發環境
```powershell
.\install.bat                                   # 建立 .venv 並安裝相依
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## 分支與提交
- `main` 永遠保持可執行；新功能請開分支（如 `feat/opsi-shop`、`fix/dock-retire`）並發 PR。
- Commit 訊息採 [Conventional Commits](https://www.conventionalcommits.org/)：`feat(模組): …`、`fix(模組): …`、`docs: …`、`test: …`、`chore: …`。
- 每次合併到 `main` 時，在 `CHANGELOG.md` 的 `[Unreleased]` 段落補一行。

## 不可違反的規則
1. **零鑽石消費**：任何新的點擊確認流程都必須通過鑽石防呆（`detect_dialog_gem_danger`），偵測到鑽石圖示時一律取消。
2. **不得誤退役/誤拆**：船塢、裝備相關操作必須保留現有的保護條件與確認彈窗煞車。
3. **個資不進版控**：`config/config.yaml`、`logs/`、使用者自行採樣的 `assets/templates/*.png` 不可提交。
4. **設定向後相容**：新增設定鍵時同步更新 `config/config.example.yaml`，並在程式中提供預設值，讓舊的 `config.yaml` 免修改即可執行。

## 測試
- 純邏輯（評分、解析、排序、防呆判斷）都要有單元測試，放在 `tests/`。
- 需要實機畫面的流程，請在 PR 中註明測試的模擬器版本與解析度。
