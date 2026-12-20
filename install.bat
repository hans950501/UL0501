@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==============================================================
echo   碧藍航線繁中服自動代打工具 — 一鍵環境安裝精靈
echo ==============================================================

python --version >nul 2>&1
if errorlevel 1 (
    echo [錯誤] 系統找不到 Python！
    echo 請先至 https://www.python.org/downloads/ 安裝 Python 3.10 以上版本，
    echo 安裝時請務必勾選「Add Python to PATH」，裝完後重新雙擊此檔案。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在建立獨立 Python 虛擬環境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [錯誤] 建立虛擬環境失敗！
        pause
        exit /b 1
    )
) else (
    echo [1/3] 偵測到虛擬環境 .venv 已存在，略過建立。
)

echo [2/3] 正在安裝/更新必要套件（OpenCV / RapidOCR / ONNXRuntime）...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [錯誤] 套件安裝失敗，請檢查網路連線後重試。
    pause
    exit /b 1
)

if not exist "config\config.yaml" (
    if exist "config\config.example.yaml" (
        copy /y "config\config.example.yaml" "config\config.yaml" >nul
        echo [3/3] 已從範本建立個人設定檔 config\config.yaml
    )
) else (
    echo [3/3] 偵測到已有個人設定檔 config\config.yaml，保留原設定不覆蓋。
)

echo.
echo 正在偵測雷電模擬器與 ADB 狀態...
".venv\Scripts\python.exe" main.py --test-adb

echo.
echo ==============================================================
echo   安裝完成！接下來雙擊 scripts\start_webui.bat 即可啟動控制台。
echo ==============================================================
pause
