param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8765,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

if (-not $Python) {
    if ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
        $Python = Join-Path $env:CONDA_PREFIX "python.exe"
    } elseif ($env:VIRTUAL_ENV -and (Test-Path (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"))) {
        $Python = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $Python = "python"
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $Python = "py"
    } else {
        Write-Host "[RPS Arena] Python executable not found in PATH or active virtual/conda env." -ForegroundColor Red
        exit 1
    }
}

$MetaPath = Join-Path $RepoRoot "models\arena\arena_meta.json"
if (-not (Test-Path $MetaPath)) {
    $RawPrimary = Join-Path $RepoRoot "data\external\hm_rps_public\data\human_data\rps_human_trial_data.csv"
    if (-not (Test-Path $RawPrimary)) {
        Write-Host "[RPS Arena] Pretrained models not found at models\arena\arena_meta.json." -ForegroundColor Yellow
        Write-Host "[RPS Arena] Step 1: Fetch pinned public datasets -> $Python scripts\download_data.py" -ForegroundColor Yellow
        Write-Host "[RPS Arena] Step 2: Train local arena models     -> $Python arena\train_arena_models.py" -ForegroundColor Yellow
        Write-Host "[RPS Arena] Or open arena\static\player-a.html for the offline single-file case replay." -ForegroundColor Cyan
        exit 1
    }
    Write-Host "[RPS Arena] Training arena models locally from pinned public datasets..." -ForegroundColor Cyan
    & $Python arena\train_arena_models.py
}

Write-Host "[RPS Arena] Launching server on http://${HostAddr}:${Port}/?mode=classroom (manual keys 1/2/3 require no camera)" -ForegroundColor Green
& $Python arena\server.py --host $HostAddr --port $Port
