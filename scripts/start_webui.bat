@echo off
chcp 65001 >nul
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo 首次使用，正在自動執行一鍵環境安裝...
    call install.bat
    if not exist ".venv\Scripts\python.exe" exit /b 1
)

echo ======================================================
echo   碧藍航線自動代打控制台（繁中服 / 雷電模擬器版）
echo   網址：http://127.0.0.1:8765
echo   關閉瀏覽器分頁不會中斷背景每日排程，按 Ctrl+C 可結束
echo ======================================================
".venv\Scripts\python.exe" main.py
pause
