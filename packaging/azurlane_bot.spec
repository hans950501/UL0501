# -*- mode: python ; coding: utf-8 -*-
# PyInstaller 打包設定：產生 onedir 資料夾，內含兩個共用同一份 _internal 的執行檔
#   AzurLaneBot.exe  ：有主控台視窗，開 Web 控制台用
#   AzurLaneBotW.exe ：無視窗，給 Windows 工作排程背景執行用
# 用法（在倉庫根目錄）：.\packaging\build.ps1
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent

# RapidOCR 的 ONNX 模型是第一次執行時才下載的；build.ps1 會先下載好，這裡一併打包。
rapidocr_datas = collect_data_files("rapidocr", includes=["**/*.yaml", "**/*.onnx", "**/*.txt"])
missing = [m for m in ("det", "rec", "cls") if not any(m in Path(src).name and src.endswith(".onnx") for src, _ in rapidocr_datas)]
if missing:
    raise SystemExit(f"RapidOCR 模型不完整（缺 {missing}），請先執行 build.ps1 讓它下載模型")

datas = [
    (str(ROOT / "al_bot" / "web" / "static"), "al_bot/web/static"),
    *rapidocr_datas,
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=collect_dynamic_libs("onnxruntime"),
    datas=datas,
    hiddenimports=collect_submodules("rapidocr") + collect_submodules("al_bot"),
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

common = dict(
    exclude_binaries=True,
    debug=False,
    strip=False,
    upx=False,
    version=None,
)
exe_console = EXE(pyz, a.scripts, [], name="AzurLaneBot", console=True, **common)
exe_window = EXE(pyz, a.scripts, [], name="AzurLaneBotW", console=False, **common)

coll = COLLECT(
    exe_console,
    exe_window,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AzurLaneBot",
)
