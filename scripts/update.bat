@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ======================================================
echo   碧藍航線自動代打工具 — 一鍵更新（保留個人設定檔）
echo ======================================================

git --version >nul 2>&1
if errorlevel 1 (
    echo [提示] 未安裝 Git，請直接到 GitHub 下載最新版本壓縮檔覆蓋（保留您的 config\config.yaml）。
    pause
    exit /b 1
)

echo [1/2] 正在從 GitHub 拉取最新版本...
git pull --ff-only
if errorlevel 1 (
    echo [警告] 更新未完成，請確認是否為透過 git clone 下載的目錄。
    pause
    exit /b 1
)

if exist ".venv\Scripts\pip.exe" (
    echo [2/2] 正在同步更新相依套件...
    ".venv\Scripts\pip.exe" install --quiet -r requirements.txt
)

echo.
echo 更新完成！您的 config\config.yaml 與自訂範本皆完整保留。
pause
