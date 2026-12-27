<#
.SYNOPSIS
    Driftwise developer commands for Windows (PowerShell 5.1 and 7+). Same commands as
    scripts/dev.sh and the Makefile.

.DESCRIPTION
    Docker stack
      up              Build and start the full stack, wait until healthy
      demo            Same as up, plus demo data and live simulated traffic
      mcp             Add the MCP server for AI tools to the running stack
      notebooks       Add the JupyterLab workspace to the running stack
      down            Stop the stack (data is kept)
      clean [-Yes]    Stop the stack and DELETE all data volumes
      logs [service]  Follow logs (all services, or one)
      ps              Show service status
      build           Build the Docker images
      smoke           Run the smoke test against the running stack

    Local development (no Docker)
      setup           Create backend\.venv and install backend + frontend dependencies
      dev             API with in-process worker (SQLite) + Vite dev server
      dev-demo        Same as dev, with demo models, history and drift seeded
      dev-mock        Frontend only, with the mock API (no backend needed)

    Quality
      test            Backend, client and frontend test suites
      test-backend    pytest with coverage
      test-client     pytest of the Python client against the real API
      test-frontend   vitest with coverage
      test-infra      Validate compose files, lint scripts, test the bucket init
      lint            ruff, ruff format --check, mypy, eslint, tsc, prettier --check
      format          Auto-format backend and frontend code
      doctor          Check prerequisites (Docker, Python, Node.js)

.PARAMETER Command
    The command to run (tab-completes). Defaults to "help".

.PARAMETER Service
    Optional service name for "logs" (api, worker, web, mlflow, postgres, objectstore, ...).

.PARAMETER Yes
    Skip the confirmation prompt of "clean".

.EXAMPLE
    .\scripts\dev.ps1 up

.EXAMPLE
    .\scripts\dev.ps1 logs api

.EXAMPLE
    .\scripts\dev.ps1 clean -Yes

.NOTES
    If script execution is disabled, run once:
        Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
    or call: powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1 up
#>
#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'up', 'demo', 'mcp', 'notebooks', 'down', 'clean', 'logs', 'ps', 'build', 'smoke',
        'setup', 'dev', 'dev-demo', 'dev-mock', 'test', 'test-backend', 'test-client',
        'test-frontend', 'test-infra', 'lint', 'format', 'doctor')]
    [string]$Command = 'help',

    [Parameter(Position = 1)]
    [string]$Service,

    [switch]$Yes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$OnWindows = ($PSVersionTable.PSEdition -eq 'Desktop') -or ((Test-Path variable:IsWindows) -and $IsWindows)
if ($OnWindows) {
    $VenvDir = Join-Path $Root 'backend\.venv'
    $VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
    $VenvDriftwise = Join-Path $VenvDir 'Scripts\driftwise.exe'
}
else {
    $VenvDir = Join-Path $Root 'backend/.venv'
    $VenvPython = Join-Path $VenvDir 'bin/python'
    $VenvDriftwise = Join-Path $VenvDir 'bin/driftwise'
}

# --- output helpers ----------------------------------------------------------

function Write-Step([string]$Message) { Write-Host "> $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Write-Host "[ok] $Message" -ForegroundColor Green }
function Write-Note([string]$Message) { Write-Host "[..] $Message" -ForegroundColor DarkGray }
function Write-Warn([string]$Message) { Write-Host "[!]  $Message" -ForegroundColor Yellow }

function Stop-WithError([string]$Message) {
    Write-Host "[x]  $Message" -ForegroundColor Red
    exit 1
}

# Run a native command, echo it, and fail on a non-zero exit code.
function Invoke-Native {
    param(
        [Parameter(Mandatory)] [string]$FilePath,
        [string[]]$ArgumentList = @()
    )
    Write-Host ("`$ {0} {1}" -f $FilePath, ($ArgumentList -join ' ')) -ForegroundColor DarkGray
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "'$FilePath $($ArgumentList -join ' ')' failed with exit code $LASTEXITCODE"
    }
}

function Invoke-Compose([string[]]$ArgumentList) {
    Invoke-Native -FilePath 'docker' -ArgumentList (@('compose') + $ArgumentList)
}

# Run a script block with the working directory set to a sub-folder.
function Invoke-InDirectory([string]$Path, [scriptblock]$Script) {
    Push-Location (Join-Path $Root $Path)
    try { & $Script } finally { Pop-Location }
}

# --- prerequisites ------------------------------------------------------------

function Find-Python {
    foreach ($candidate in @('python', 'python3', 'py')) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { continue }
        $prefix = @()
        if ($candidate -eq 'py') { $prefix = @('-3') }
        # The Microsoft Store alias "python" prints a hint instead of running Python.
        $ok = & $cmd.Source @prefix -c 'import sys; print(1 if sys.version_info >= (3, 11) else 0)' 2>$null
        if ($LASTEXITCODE -eq 0 -and "$ok".Trim() -eq '1') {
            return [pscustomobject]@{ Path = $cmd.Source; Prefix = $prefix }
        }
    }
    return $null
}

function Test-Prerequisite([ValidateSet('docker', 'python', 'node', 'venv', 'node_modules')] [string]$Name) {
    switch ($Name) {
        'docker' {
            if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { return 'Docker Desktop is not installed - https://docs.docker.com/desktop/setup/install/windows-install/' }
            & docker compose version *> $null
            if ($LASTEXITCODE -ne 0) { return "Docker Compose v2 is required ('docker compose')" }
            & docker info *> $null
            if ($LASTEXITCODE -ne 0) { return 'Docker is installed but not running - start Docker Desktop' }
        }
        'python' {
            if ($null -eq (Find-Python)) { return 'Python 3.11+ is required - https://www.python.org/downloads/ (tick "Add python.exe to PATH")' }
        }
        'node' {
            if (-not (Get-Command node -ErrorAction SilentlyContinue)) { return 'Node.js 22 is required - https://nodejs.org/' }
            $major = [int](& node -p "process.versions.node.split('.')[0]")
            if ($major -lt 20) { return "Node.js 20.19+ is required (22 recommended), found $(& node --version)" }
        }
        'venv' {
            if (-not (Test-Path $VenvPython)) { return 'backend\.venv not found - run: .\scripts\dev.ps1 setup' }
        }
        'node_modules' {
            if (-not (Test-Path (Join-Path $Root 'frontend/node_modules'))) { return 'frontend\node_modules not found - run: .\scripts\dev.ps1 setup' }
        }
    }
    return $null
}

function Assert-Prerequisite([string[]]$Names) {
    foreach ($name in $Names) {
        $problem = Test-Prerequisite $name
        if ($problem) { Stop-WithError $problem }
    }
}

# Value of a setting for display: process environment, then .env, then the default.
function Get-Setting([string]$Name, [string]$Default) {
    $value = [Environment]::GetEnvironmentVariable($Name)
    $envFile = Join-Path $Root '.env'
    if (-not $value -and (Test-Path $envFile)) {
        $line = Get-Content $envFile | Where-Object { $_ -match "^$Name=" } | Select-Object -Last 1
        if ($line) { $value = ($line -replace "^$Name=", '').Trim().Trim('"', "'") }
    }
    if ($value) { return $value }
    return $Default
}

function Show-Urls {
    Write-Host ''
    Write-Host ('  Console    http://localhost:{0}' -f (Get-Setting 'DRIFTWISE_WEB_PORT' '3000')) -ForegroundColor White
    Write-Host ('  API docs   http://localhost:{0}/api/docs' -f (Get-Setting 'DRIFTWISE_API_PORT' '8000'))
    Write-Host ('  MLflow     http://localhost:{0}' -f (Get-Setting 'DRIFTWISE_MLFLOW_PORT' '5000'))
    $storagePort = Get-Setting 'DRIFTWISE_OBJECT_STORE_CONSOLE_PORT' '9001'
    Write-Host ('  Storage    {0}' -f (Get-Setting 'DRIFTWISE_OBJECT_STORE_CONSOLE_URL' ('http://localhost:{0}/rustfs/console/' -f $storagePort)))
    Write-Host ('  Sign in    {0} / {1}' -f (Get-Setting 'DRIFTWISE_ADMIN_EMAIL' 'admin@driftwise.dev'), (Get-Setting 'DRIFTWISE_ADMIN_PASSWORD' 'driftwise'))
    Write-Host ''
}

# --- commands -----------------------------------------------------------------

function Show-Help {
    $help = Get-Help $PSCommandPath
    Write-Host $help.Synopsis -ForegroundColor White
    Write-Host ''
    Write-Host 'Usage: .\scripts\dev.ps1 <command> [service] [-Yes]' -ForegroundColor Cyan
    Write-Host ''
    foreach ($paragraph in $help.description) { Write-Host $paragraph.Text }
    Write-Host ''
    Write-Host 'Details: Get-Help .\scripts\dev.ps1 -Full' -ForegroundColor DarkGray
}

function Invoke-Doctor {
    $failed = $false
    foreach ($check in @(
            @{ Name = 'docker'; Label = 'Docker Desktop + Compose v2 (running)' },
            @{ Name = 'python'; Label = 'Python 3.11+' },
            @{ Name = 'node'; Label = 'Node.js 20.19+' })) {
        $problem = Test-Prerequisite $check.Name
        if ($problem) { Write-Warn $problem; $failed = $true } else { Write-Ok $check.Label }
    }
    if (Test-Path $VenvPython) { Write-Ok 'backend\.venv present' } else { Write-Note 'backend\.venv not created yet (.\scripts\dev.ps1 setup)' }
    if (Test-Path (Join-Path $Root 'frontend/node_modules')) { Write-Ok 'frontend\node_modules present' } else { Write-Note 'frontend dependencies not installed yet (.\scripts\dev.ps1 setup)' }
    if (Test-Path (Join-Path $Root '.env')) { Write-Ok '.env present' } else { Write-Note 'no .env - development defaults apply (Copy-Item .env.example .env to customise)' }
    if ($failed) { exit 1 }
}

function Invoke-Up {
    Assert-Prerequisite 'docker'
    if (-not (Test-Path (Join-Path $Root '.env'))) {
        Write-Warn 'No .env file: using development defaults (insecure passwords). See docs\configuration.md.'
    }
    Invoke-Compose @('up', '-d', '--build', '--wait')
    Write-Ok 'Driftwise is up'
    Show-Urls
}

function Invoke-Demo {
    Assert-Prerequisite 'docker'
    $previous = $env:DRIFTWISE_DEMO_MODE
    $env:DRIFTWISE_DEMO_MODE = 'true'
    try {
        Invoke-Compose @('--profile', 'demo', 'up', '-d', '--build', '--wait')
    }
    finally {
        $env:DRIFTWISE_DEMO_MODE = $previous
    }
    Write-Ok 'Driftwise demo is up - seeding finished, the simulator keeps sending traffic'
    Show-Urls
}

function Invoke-Mcp {
    Assert-Prerequisite 'docker'
    # Only this service: the running stack may be the demo, which other settings would restart.
    if (-not (& docker compose ps -q api)) { Stop-WithError 'Start the stack first: .\scripts\dev.ps1 up (or demo)' }
    Invoke-Compose @('--profile', 'mcp', 'up', '-d', '--build', '--wait', '--no-deps', 'mcp')
    Write-Ok ('MCP server on http://localhost:{0}/mcp' -f (Get-Setting 'DRIFTWISE_MCP_PORT' '8090'))
    Write-Note "Switch on 'MCP server' in Settings > Features, then see docs\user-guide.md, 'Asking an AI tool'"
}

function Invoke-Notebooks {
    Assert-Prerequisite 'docker'
    # Only this service, like mcp: the running stack may be the demo.
    if (-not (& docker compose ps -q api)) { Stop-WithError 'Start the stack first: .\scripts\dev.ps1 up (or demo)' }
    Invoke-Compose @('--profile', 'notebooks', 'up', '-d', '--build', '--wait', '--no-deps', 'notebooks')
    $port = Get-Setting 'DRIFTWISE_NOTEBOOK_PORT' '8888'
    $bind = Get-Setting 'DRIFTWISE_NOTEBOOK_BIND_ADDRESS' '127.0.0.1'
    if ($bind -eq '0.0.0.0') { $bind = '127.0.0.1' }
    $address = 'http://{0}:{1}' -f $bind, $port
    $token = Get-Setting 'DRIFTWISE_NOTEBOOK_TOKEN' ''
    if ((Get-Setting 'DRIFTWISE_NOTEBOOK_PASSWORD' '') -and -not $token) {
        Write-Ok "JupyterLab on $address/lab (sign in with DRIFTWISE_NOTEBOOK_PASSWORD)"
    }
    else {
        if (-not $token) {
            $found = & docker compose logs --no-log-prefix notebooks 2>$null |
                Select-String -Pattern 'lab\?token=([A-Za-z0-9_-]+)' | Select-Object -Last 1
            if ($found) { $token = $found.Matches[0].Groups[1].Value }
        }
        $suffix = if ($token) { "?token=$token" } else { '' }
        Write-Ok "JupyterLab on $address/lab$suffix"
    }
    Write-Note "Examples are in the folder 'examples'. For a link in the console, set DRIFTWISE_NOTEBOOK_URL=$address in .env,"
    Write-Note "run '.\scripts\dev.ps1 up' (or demo) again and switch on 'Notebooks' in Settings > Features."
}

function Invoke-Clean {
    Assert-Prerequisite 'docker'
    if (-not $Yes) {
        if ([Console]::IsInputRedirected) {
            Stop-WithError "Refusing to delete volumes without confirmation: run '.\scripts\dev.ps1 clean -Yes'"
        }
        $answer = Read-Host 'This deletes ALL Driftwise data (database, artifacts, datasets). Type "yes" to continue'
        if ($answer -ne 'yes') { Stop-WithError 'Aborted - nothing was deleted' }
    }
    Invoke-Compose @('--profile', 'demo', '--profile', 'mcp', '--profile', 'notebooks', 'down', '-v', '--remove-orphans')
    Write-Ok 'Stack stopped and all volumes deleted'
}

function Invoke-Setup {
    Assert-Prerequisite @('python', 'node')
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not (Test-Path $VenvPython)) {
        if ($uv) {
            Invoke-Native -FilePath $uv.Source -ArgumentList @('venv', $VenvDir)
        }
        else {
            $python = Find-Python
            Invoke-Native -FilePath $python.Path -ArgumentList ($python.Prefix + @('-m', 'venv', $VenvDir))
        }
    }
    if ($uv) {
        Invoke-Native -FilePath $uv.Source -ArgumentList @('pip', 'install', '--python', $VenvPython, '-c', 'backend/requirements-dev.lock', '-e', 'backend[dev]', '-e', 'clients/python[mcp]')
    }
    else {
        Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'pip', 'install', '--upgrade', 'pip')
        Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'pip', 'install', '-c', 'backend/requirements-dev.lock', '-e', 'backend[dev]', '-e', 'clients/python[mcp]')
    }
    Invoke-InDirectory 'frontend' { Invoke-Native -FilePath 'npm' -ArgumentList @('ci') }
    Write-Ok 'Setup complete - next: .\scripts\dev.ps1 dev'
}

function Stop-ProcessTree([System.Diagnostics.Process]$Process) {
    if ($null -eq $Process -or $Process.HasExited) { return }
    if ($OnWindows) {
        & taskkill.exe /PID $Process.Id /T /F *> $null
    }
    else {
        Stop-Process -Id $Process.Id -ErrorAction SilentlyContinue
    }
}

function Invoke-Dev([switch]$Demo) {
    Assert-Prerequisite @('venv', 'node_modules')
    New-Item -ItemType Directory -Force -Path (Join-Path $Root '.driftwise') | Out-Null
    $apiArgs = @('dev')
    if ($Demo) {
        $apiArgs += '--demo'
        Write-Step 'Seeding demo data first (about 15 s the first time, skipped once seeded)'
    }
    Write-Step 'API + in-process worker on http://localhost:8000 (SQLite under .driftwise\)'
    Write-Step 'Console with hot reload on http://localhost:5173 - Ctrl+C stops both'
    $api = Start-Process -FilePath $VenvDriftwise -ArgumentList $apiArgs -NoNewWindow -PassThru
    try {
        Invoke-InDirectory 'frontend' { & npm run dev }
    }
    finally {
        Stop-ProcessTree $api
    }
}

function Invoke-TestBackend {
    Assert-Prerequisite 'venv'
    Invoke-InDirectory 'backend' {
        Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'pytest', '--cov', '--cov-report=term-missing', '--cov-report=xml')
    }
}

function Invoke-TestClient {
    Assert-Prerequisite 'venv'
    & $VenvPython -c 'import driftwise_client, mcp' 2>$null
    if ($LASTEXITCODE -ne 0) { Stop-WithError 'The Python client is not installed in backend\.venv - run: .\scripts\dev.ps1 setup' }
    Invoke-InDirectory 'clients/python' { Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'pytest') }
}

function Invoke-TestFrontend {
    Assert-Prerequisite 'node_modules'
    Invoke-InDirectory 'frontend' { Invoke-Native -FilePath 'npm' -ArgumentList @('run', 'test:coverage') }
}

function Invoke-TestInfra {
    Assert-Prerequisite 'docker'
    Invoke-Compose @('config', '-q')
    Invoke-Compose @('--profile', 'demo', 'config', '-q')
    Invoke-Compose @('--profile', 'mcp', 'config', '-q')
    Invoke-Compose @('--profile', 'notebooks', 'config', '-q')
    Invoke-Compose @('-f', 'docker-compose.yml', '-f', 'docker-compose.override.example.yml', 'config', '-q')
    Write-Ok 'compose files valid'
    $powershell = (Get-Process -Id $PID).Path
    Invoke-Native -FilePath $powershell -ArgumentList @('-NoProfile', '-File', (Join-Path $PSScriptRoot 'check-powershell.ps1'))
    Write-Ok 'PowerShell scripts parse'
    $python = if (Test-Path $VenvPython) { [pscustomobject]@{ Path = $VenvPython; Prefix = @() } } else { Find-Python }
    if ($null -ne $python) {
        & $python.Path @($python.Prefix) -c 'import boto3, moto, pytest' 2>$null
        if ($LASTEXITCODE -eq 0) {
            Invoke-Native -FilePath $python.Path -ArgumentList ($python.Prefix + @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'docker/mlflow'))
            Write-Ok 'bucket init tests passed'
            Invoke-Native -FilePath $python.Path -ArgumentList ($python.Prefix + @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'docker/nginx'))
            Write-Ok 'nginx tests passed'
            return
        }
    }
    Write-Warn "boto3/moto/pytest not installed - bucket init tests skipped (pip install boto3 'moto[s3]' pytest)"
}

function Invoke-Lint {
    Assert-Prerequisite @('venv', 'node_modules')
    foreach ($directory in @('backend', 'clients/python')) {
        Invoke-InDirectory $directory {
            Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'ruff', 'check', '.')
            Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'ruff', 'format', '--check', '.')
            Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'mypy')
        }
    }
    Invoke-InDirectory 'frontend' {
        Invoke-Native -FilePath 'npm' -ArgumentList @('run', 'lint')
        Invoke-Native -FilePath 'npm' -ArgumentList @('run', 'typecheck')
        Invoke-Native -FilePath 'npm' -ArgumentList @('run', 'format:check')
    }
    Write-Ok 'Lint passed'
}

function Invoke-Format {
    Assert-Prerequisite @('venv', 'node_modules')
    foreach ($directory in @('backend', 'clients/python')) {
        Invoke-InDirectory $directory {
            Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'ruff', 'check', '--fix', '.')
            Invoke-Native -FilePath $VenvPython -ArgumentList @('-m', 'ruff', 'format', '.')
        }
    }
    Invoke-InDirectory 'frontend' { Invoke-Native -FilePath 'npm' -ArgumentList @('run', 'format') }
    Write-Ok 'Formatted'
}

# --- dispatch -------------------------------------------------------------------

switch ($Command) {
    'help' { Show-Help }
    'up' { Invoke-Up }
    'demo' { Invoke-Demo }
    'mcp' { Invoke-Mcp }
    'notebooks' { Invoke-Notebooks }
    'down' { Assert-Prerequisite 'docker'; Invoke-Compose @('--profile', 'demo', '--profile', 'mcp', '--profile', 'notebooks', 'down') }
    'clean' { Invoke-Clean }
    'logs' {
        Assert-Prerequisite 'docker'
        $composeArgs = @('logs', '-f', '--tail=200')
        if ($Service) { $composeArgs += $Service }
        Invoke-Compose $composeArgs
    }
    'ps' { Assert-Prerequisite 'docker'; Invoke-Compose @('--profile', 'demo', '--profile', 'mcp', '--profile', 'notebooks', 'ps', '-a') }
    'build' { Assert-Prerequisite 'docker'; Invoke-Compose @('build') }
    'smoke' { & (Join-Path $PSScriptRoot 'smoke.ps1'); exit $LASTEXITCODE }
    'setup' { Invoke-Setup }
    'dev' { Invoke-Dev }
    'dev-demo' { Invoke-Dev -Demo }
    'dev-mock' {
        Assert-Prerequisite 'node_modules'
        Write-Step 'Console with the mock API on http://localhost:5173 (no backend needed)'
        Invoke-InDirectory 'frontend' { & npm run dev:mock }
    }
    'test' { Invoke-TestBackend; Invoke-TestClient; Invoke-TestFrontend; Write-Ok 'All test suites passed' }
    'test-backend' { Invoke-TestBackend }
    'test-client' { Invoke-TestClient }
    'test-frontend' { Invoke-TestFrontend }
    'test-infra' { Invoke-TestInfra }
    'lint' { Invoke-Lint }
    'format' { Invoke-Format }
    'doctor' { Invoke-Doctor }
}
