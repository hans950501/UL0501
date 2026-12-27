<#
.SYNOPSIS
    一鍵註冊 Windows 工作排程器每日自動代打任務（平時不常駐、零記憶體佔用）。
.DESCRIPTION
    會在 Windows 工作排程器建立名為 "AzurLaneAutoDaily" 的任務，
    於每日指定時間背景呼叫 .venv\Scripts\pythonw.exe 執行每日與大型作戰代打。
    搭配 config.yaml 中的 emulator.auto_launch=true 與 auto_close_after_run=true，
    即可實現「時間到自動開雷電 -> 刷完每日與大世界 -> 自動關模擬器釋放記憶體」。
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\register_task.ps1 -Times "00:20","20:00" -Tasks "all"
.EXAMPLE
    # 白天只收菜、晚上全部，睡眠時會喚醒電腦
    powershell -ExecutionPolicy Bypass -File .\scripts\register_task.ps1 -Times "08:00,12:00" -Tasks "daily_routine research" -Wake
    powershell -ExecutionPolicy Bypass -File .\scripts\register_task.ps1 -Times "22:00" -Tasks "all" -TaskName "AzurLaneAutoNight" -Wake
#>

param(
    [string[]]$Times = @("00:20", "20:00"),
    [string]$Tasks = "all",
    [string]$TaskName = "AzurLaneAutoDaily",
    # 電腦在睡眠時先喚醒再執行（關機無法喚醒；電源選項要允許喚醒計時器）
    [switch]$Wake,
    # 跑完後讓電腦睡眠（有人在用電腦或別的模擬器還在跑時不會睡，睡前有 60 秒可以取消）
    [switch]$SleepAfter
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BundledExe = Join-Path $ProjectRoot "AzurLaneBotW.exe"
$PythonW = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
$MainPy = Join-Path $ProjectRoot "main.py"

if (Test-Path $BundledExe) {
    # 發行版（exe）：用無視窗版本背景執行
    $Executable = $BundledExe
    $ArgPrefix = ""
} elseif (Test-Path $PythonW) {
    # 原始碼版：用虛擬環境的 pythonw 執行 main.py
    $Executable = $PythonW
    $ArgPrefix = "`"$MainPy`" "
} else {
    Write-Error "找不到 AzurLaneBotW.exe 或虛擬環境直譯器：$PythonW。原始碼版請先執行 install.bat。"
    exit 1
}

# 相容 powershell -File 傳入逗號分隔字串（例如 "00:20,20:00"）
$ParsedTimes = @()
foreach ($entry in $Times) {
    foreach ($part in ($entry -split '[,，\s]+')) {
        $trimmed = $part.Trim()
        if ($trimmed) {
            $ParsedTimes += $trimmed
        }
    }
}
if ($ParsedTimes.Count -eq 0) {
    Write-Error "請提供至少一個觸發時間（例如 00:20）"
    exit 1
}

$ArgString = "$ArgPrefix--run $Tasks"
if ($SleepAfter) { $ArgString += " --sleep-after" }
$Action = New-ScheduledTaskAction -Execute $Executable -Argument $ArgString -WorkingDirectory $ProjectRoot

$Triggers = @()
foreach ($t in $ParsedTimes) {
    $Triggers += New-ScheduledTaskTrigger -Daily -At ([DateTime]::ParseExact($t, "HH:mm", $null))
}

# 重疊時排隊：上一趟讓電腦睡眠後要等醒來才算結束，用 IgnoreNew 的話喚醒電腦的那一趟會被略過
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4) `
    -MultipleInstances Queue `
    -WakeToRun:$Wake

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Triggers `
    -Settings $Settings `
    -Description "碧藍航線繁中服每日與大型作戰自動代打（雷電模擬器無頭低資源排程）" `
    -Force | Out-Null

Write-Host "已成功註冊 Windows 每日工作排程：$TaskName" -ForegroundColor Green
Write-Host "觸發時間：$($ParsedTimes -join ', ')  |  執行任務：$Tasks"
Write-Host "若要移除此排程，可執行：Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"
