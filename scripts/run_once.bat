@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo 正在以低資源無頭模式執行一次完整代打（每日 + 大型作戰）...
".venv\Scripts\python.exe" main.py --run all
echo 執行完畢！
pause
