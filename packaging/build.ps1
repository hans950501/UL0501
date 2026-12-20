<#
.SYNOPSIS
    打包 Windows 發行版：dist\AzurLaneBot-v<版本>-win64.zip
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\packaging\build.ps1
#>
param(
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $Python) {
    $venvPy = Join-Path $Root ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) { $Python = $venvPy } else { $Python = "python" }
}

$Version = & $Python -c "import al_bot; print(al_bot.__version__)"
if ($LASTEXITCODE -ne 0) { throw "讀不到 al_bot.__version__" }
Write-Host "版本：$Version"

# 1. 先初始化一次 RapidOCR，確保 ONNX 模型已下載到套件目錄（spec 會檢查）
& $Python -c "from rapidocr import RapidOCR; RapidOCR()"
if ($LASTEXITCODE -ne 0) { throw "RapidOCR 模型下載失敗" }

# 2. PyInstaller
& $Python -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\azurlane_bot.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 失敗" }

# 3. 放入使用者需要的檔案（設定範例、範本說明、排程腳本、文件）
$Out = Join-Path $Root "dist\AzurLaneBot"
New-Item -ItemType Directory -Force (Join-Path $Out "config") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Out "assets\templates") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Out "scripts") | Out-Null
Copy-Item config\config.example.yaml (Join-Path $Out "config\") -Force
Copy-Item assets\templates\README.txt (Join-Path $Out "assets\templates\") -Force
Copy-Item scripts\register_task.ps1 (Join-Path $Out "scripts\") -Force
Copy-Item README.md, LICENSE, CHANGELOG.md $Out -Force
Copy-Item packaging\使用說明.txt $Out -Force

# 4. 壓縮
$Zip = Join-Path $Root "dist\AzurLaneBot-v$Version-win64.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
# 用 Python zipfile：PowerShell 5.1 的 Compress-Archive 會寫入反斜線路徑，非 Windows 工具解壓會出錯
& $Python -c "import shutil,sys; shutil.make_archive(sys.argv[1][:-4], 'zip', root_dir=sys.argv[2], base_dir='AzurLaneBot')" $Zip (Join-Path $Root 'dist')
if ($LASTEXITCODE -ne 0) { throw "壓縮失敗" }
$hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
"$hash  $(Split-Path -Leaf $Zip)" | Out-File -Encoding ascii "$Zip.sha256"
Write-Host "完成：$Zip"
Write-Host "SHA256：$hash"
