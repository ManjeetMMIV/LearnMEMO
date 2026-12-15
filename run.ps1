<#
.SYNOPSIS
  One-command MemLayer demo: install, start the API, seed the demo user, open the UI.

.EXAMPLE
  .\run.ps1              # full demo
  .\run.ps1 -NoSeed      # keep existing data
  .\run.ps1 -NoBrowser   # don't open the browser automatically
  .\run.ps1 -ApiPort 8010 -UiPort 8510

  If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\run.ps1
#>
param(
    [switch]$NoSeed,
    [switch]$NoBrowser,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [string]$DemoUser = "demo_story"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

function Test-PortFree([int]$port) {
    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) { $listener.Stop() }
    }
}

function Wait-Http([string]$url, [int]$seconds, $proc, [string]$errLog) {
    # The first start in a fresh environment can take a minute (cold imports), so be patient,
    # but fail at once if the process died.
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        if ($proc -and $proc.HasExited) {
            Write-Host ""
            if (Test-Path $errLog) { Get-Content $errLog -Tail 20 | Write-Host }
            return $false
        }
        try {
            $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { Write-Host ""; return $true }
        } catch {
            Write-Host -NoNewline "."
            Start-Sleep -Seconds 1
        }
    }
    Write-Host ""
    return $false
}

# 1. .env with a real API key
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Put your OpenAI key in OPENAI_API_KEY, then re-run." -ForegroundColor Yellow
    exit 1
}
$keyLine = Select-String -Path ".env" -Pattern '^\s*OPENAI_API_KEY\s*=\s*(.+)$' | Select-Object -First 1
if (-not $keyLine -or $keyLine.Matches[0].Groups[1].Value.Trim() -in @("", "your-openai-api-key-here")) {
    Write-Host "OPENAI_API_KEY is not set in .env. Add your key, then re-run." -ForegroundColor Yellow
    exit 1
}

# 2. Dependencies
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Step "Installing dependencies (uv sync)"
    uv sync --quiet
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
    $py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
} else {
    Write-Step "uv not found; using python -m venv + pip"
    if (-not (Test-Path ".venv")) { python -m venv .venv }
    $py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    & $py -m pip install --quiet -e .
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
}

# 3. Ports
foreach ($p in @($ApiPort, $UiPort)) {
    if (-not (Test-PortFree $p)) {
        Write-Host "Port $p is already in use. Stop whatever is using it, or pass -ApiPort/-UiPort." -ForegroundColor Red
        exit 1
    }
}

$apiUrl = "http://127.0.0.1:$ApiPort"
$uiUrl = "http://localhost:$UiPort"
$env:MEMLAYER_API_URL = $apiUrl
$env:MEMLAYER_DEFAULT_USER = $DemoUser
$api = $null
$ui = $null

try {
    # 4. API
    Write-Step "Starting API on $apiUrl"
    $api = Start-Process -FilePath $py -ArgumentList @("-m", "uvicorn", "memlayer.api:app", "--port", "$ApiPort") `
        -PassThru -NoNewWindow -RedirectStandardOutput "api.log" -RedirectStandardError "api.err.log"
    if (-not (Wait-Http "$apiUrl/health" 180 $api "api.err.log")) { throw "API did not start; see api.err.log" }

    # 5. Seed
    if (-not $NoSeed) {
        Write-Step "Seeding demo user '$DemoUser' through the real pipeline (cached after the first run)"
        & $py -m scripts.seed_demo --api-url $apiUrl --user $DemoUser
        if ($LASTEXITCODE -ne 0) { throw "Seeding failed" }
    }

    # 6. UI
    Write-Step "Starting UI on $uiUrl"
    $ui = Start-Process -FilePath $py -ArgumentList @(
        "-m", "streamlit", "run", "ui/app.py",
        "--server.port", "$UiPort", "--server.headless", "true",
        "--browser.gatherUsageStats", "false"
    ) -PassThru -NoNewWindow -RedirectStandardOutput "ui.log" -RedirectStandardError "ui.err.log"
    if (-not (Wait-Http "$uiUrl/_stcore/health" 180 $ui "ui.err.log")) { throw "UI did not start; see ui.err.log" }

    if (-not $NoBrowser) { Start-Process $uiUrl }
    Write-Host ""
    Write-Host "MemLayer demo is running." -ForegroundColor Green
    Write-Host "  UI:       $uiUrl   (user '$DemoUser' is preselected)"
    Write-Host "  API docs: $apiUrl/docs"
    Write-Host "  Walkthrough: docs/DEMO_SCRIPT.md"
    Write-Host "Press Ctrl+C to stop."
    Wait-Process -Id $ui.Id
} finally {
    foreach ($proc in @($ui, $api)) {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "Stopped."
}
