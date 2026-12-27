# qc.ps1 - керування прототипом з ПК (PowerShell).
# Використання:  qc <команда> [параметри]      (функцію qc додано в профіль PowerShell)
#   qc deploy              - скопіювати скрипти з теки pi\ на Pi (після кожного оновлення скриптів)
#   qc calibrate [розмір] [af] - тестовий знімок: кадр з рамкою, ділянка і вхід моделі; відкриває їх на ПК
#                            af - автофокус і оцінка відстані до предмета
#   qc inspect [вузол] [стан] [кількість] [розмірpx] ["примітка"] - оцінка паяння; усі параметри необов'язкові
#                            розмірpx (напр. 900px) - сторона ділянки замість crop_px з конфігурації
#                            вузол: power | motors | controller;  стан: bad | good (для журналу тесту)
#   qc check               - тестова вибірка датасету на Pi і порівняння з результатами Colab
#   qc pull                - завантажити всі знімки й журнали з Pi в теку pi_data
#   qc benchmark           - затримка і пам'ять 5 архітектур (усі ядра і 1 потік), ~5 хв
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)][string[]]$Rest
)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$Root = $PSScriptRoot
$Out = Join-Path $Root "captures"
$Py = "PYTHONIOENCODING=utf-8 ~/qc/venv/bin/python"
# Хост Pi: qc - звичайна мережа; qc-ap - власна мережа прототипу (ПК отримує адресу 10.42.0.x)
$H = "qc"
if ($env:QC_HOST) { $H = $env:QC_HOST }
elseif (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -like "10.42.0.*" }) { $H = "qc-ap" }
if ($H -ne "qc") { Write-Host "Підключення до Pi через $H" }

function Invoke-Pi([string]$cmd) {
    $lines = & ssh $H $cmd
    if ($LASTEXITCODE -ne 0) { throw "Команда на Pi завершилася з помилкою (код $LASTEXITCODE). Деталі - у рядках вище." }
    return $lines
}

function Get-PiFiles($lines, [switch]$Open) {
    $f = $lines | Where-Object { $_ -like "FILES:*" } | Select-Object -Last 1
    if (-not $f) { return @() }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    $local = @()
    foreach ($p in ($f.Substring(6).Trim() -split "\s+")) {
        & scp -q "${H}:$p" "$Out\"
        if ($LASTEXITCODE -ne 0) { throw "Не вдалося завантажити $p" }
        $local += (Join-Path $Out (Split-Path $p -Leaf))
    }
    if ($Open) { foreach ($l in $local) { Start-Process $l } }
    return $local
}

switch ($Command) {
    "deploy" {
        $files = Get-ChildItem (Join-Path $Root "pi") -File
        & scp -q $files.FullName "${H}:qc/scripts/"
        if ($LASTEXITCODE -ne 0) { throw "Не вдалося скопіювати скрипти на Pi" }
        Invoke-Pi "test -f ~/qc/config.json || cp ~/qc/scripts/config.default.json ~/qc/config.json; echo 'Скрипти на Pi:'; ls ~/qc/scripts; echo 'Конфігурація ~/qc/config.json:'; cat ~/qc/config.json" | Write-Host
    }
    "calibrate" {
        $opts = @()
        foreach ($r in $Rest) {
            if ($r -match '^\d+$') { $opts += "--size $r" }
            elseif ($r -eq "af") { $opts += "--af" }
            else { throw "Невідомий параметр: $r. Приклади: qc calibrate | qc calibrate 1200 | qc calibrate af" }
        }
        $a = $opts -join " "
        $lines = Invoke-Pi "$Py ~/qc/scripts/calibrate.py $a"
        $lines | Where-Object { $_ -notlike "FILES:*" } | Write-Host
        $got = Get-PiFiles $lines -Open
        Write-Host "Збережено на ПК:"
        $got | ForEach-Object { Write-Host "  $_" }
    }
    "inspect" {
        # усі параметри необов'язкові й розпізнаються в будь-якому порядку
        $node = "other"
        $state = "unknown"
        $n = 1
        $sizeArg = ""
        $noteParts = @()
        foreach ($r in $Rest) {
            if ($r -match '^(\d+)px$') { $sizeArg = "--size $($Matches[1])" }
            elseif (@("power", "motors", "controller", "other") -contains $r) { $node = $r }
            elseif (@("bad", "good", "unknown") -contains $r) { $state = $r }
            elseif ($r -match '^\d+$') { $n = [int]$r }
            else { $noteParts += $r }
        }
        $note = $noteParts -join " "
        $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($note))
        $noteArg = ""
        if ($note) { $noteArg = "--note-b64 $b64" }
        for ($k = 1; $k -le $n; $k++) {
            if ($k -gt 1) {
                $ans = Read-Host "Трохи зсунь плату й натисни Enter (q - зупинити серію)"
                if ($ans -eq "q") { break }
            }
            $tag = @($node, $state) | Where-Object { $_ -notin @("other", "unknown") }
            if ($tag) { Write-Host "--- Знімок $k з $n ($($tag -join ', ')) ---" } else { Write-Host "--- Знімок $k з $n ---" }
            $lines = Invoke-Pi "$Py ~/qc/scripts/qc_inspect.py --node $node --state $state $sizeArg $noteArg"
            $lines | Where-Object { $_ -notlike "FILES:*" } | Write-Host
            $got = Get-PiFiles $lines -Open:($n -eq 1)
        }
        $logDir = Join-Path $Root "logs"
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        & scp -q "${H}:qc/logs/inspect_log.csv" "$logDir\"
        Write-Host "Журнал усіх оцінок: $(Join-Path $logDir 'inspect_log.csv')"
    }
    "check" {
        $zip = Join-Path $Root "data\dataset.zip"
        & ssh $H "test -f ~/qc/data/dataset.zip"
        if ($LASTEXITCODE -ne 0) {
            if (-not (Test-Path $zip)) { throw "Поклади архів датасету сюди: $zip" }
            Write-Host "Копіюю dataset.zip на Pi..."
            Invoke-Pi "mkdir -p ~/qc/data" | Out-Null
            & scp -q $zip "${H}:qc/data/dataset.zip"
            if ($LASTEXITCODE -ne 0) { throw "Не вдалося скопіювати dataset.zip" }
        }
        $lines = Invoke-Pi "$Py ~/qc/scripts/check.py ~/qc/data/dataset.zip"
        $lines | Where-Object { $_ -notlike "FILES:*" } | Write-Host
        $got = Get-PiFiles $lines
        $got | ForEach-Object { Write-Host "Збережено на ПК: $_" }
    }
    "benchmark" {
        $models = @("mnv3s.onnx", "shufflenet.onnx", "mnv2.onnx", "effb0.onnx", "resnet18.onnx")
        Write-Host "Бенчмарк: 5 моделей x 2 режими (усі ядра, 1 потік), по 20 прогрівальних і 100 вимірювань. Не запускай інших команд до завершення."
        foreach ($t in @(0, 1)) {
            foreach ($m in $models) {
                Invoke-Pi "$Py ~/qc/scripts/benchmark.py --model $m --threads $t" | Write-Host
            }
        }
        $logDir = Join-Path $Root "logs"
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        & scp -q "${H}:qc/logs/benchmark.csv" "$logDir\"
        Write-Host "Результати: $(Join-Path $logDir 'benchmark.csv')"
    }
    "pull" {
        $dest = Join-Path $Root "pi_data"
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        & scp -r -q "${H}:qc/logs" "${H}:qc/captures" "$dest\"
        if ($LASTEXITCODE -ne 0) { throw "Не вдалося завантажити дані з Pi" }
        Write-Host "Усі знімки й журнали з Pi: $dest"
    }
    default {
        Write-Host "Команди:"
        Write-Host "  qc deploy              - скопіювати скрипти з теки pi\ на Pi"
        Write-Host "  qc calibrate [розмір]  - тестовий знімок з рамкою ділянки обрізання (розмір у пікселях, за замовчуванням 1450)"
        Write-Host "  qc calibrate af        - те саме з автофокусом: показує відстань до предмета в сантиметрах"
        Write-Host '  qc inspect [вузол] [стан] [кількість] [розмірpx] ["примітка"]  - оцінка паяння (900px - інша ділянка); просто qc inspect - один знімок без позначок; для тесту: qc inspect power bad 5 "холодна пайка; лампа увімк."'
        Write-Host "      вузол: power | motors | controller | other;  стан: bad | good | unknown"
        Write-Host "  qc check               - тестова вибірка датасету на Pi і порівняння з Colab (потрібен data\dataset.zip)"
        Write-Host "  qc pull                - завантажити всі знімки й журнали з Pi в теку pi_data"
        Write-Host "  qc benchmark           - затримка і пам'ять 5 архітектур на Pi (~5 хв)"
    }
}
