<#
.SYNOPSIS
    Driftwise full-stack smoke test (PowerShell twin of scripts/smoke.sh).

.DESCRIPTION
    Waits for the stack to become healthy, logs in as the admin, waits until the
    database and MLflow are reachable, lists models and (when a model with a
    champion exists) makes a prediction. Exits with code 0 when every step
    passed, 1 otherwise.

    Only public routes of the web port are used (/healthz and /api/v1/...): the
    operator-only /readyz and /metrics are not proxied there, so readiness is
    read from the authenticated GET /api/v1/system/health.

    Defaults come from DRIFTWISE_SMOKE_URL, DRIFTWISE_ADMIN_EMAIL and
    DRIFTWISE_ADMIN_PASSWORD and fall back to the docker compose dev defaults.

.PARAMETER BaseUrl
    URL of the web console or the API (default http://localhost:3000).

.PARAMETER Email
    Admin e-mail used to sign in.

.PARAMETER Password
    Admin password used to sign in.

.PARAMETER Model
    Model to predict with (default: iris-classifier, else the first model with a champion).

.PARAMETER TimeoutSeconds
    How long to wait for liveness and for readiness (default 180).

.PARAMETER SkipCertificateCheck
    Accept self-signed TLS certificates (PowerShell 7+ only).

.EXAMPLE
    .\scripts\smoke.ps1

.EXAMPLE
    .\scripts\smoke.ps1 -BaseUrl https://driftwise.example.com -TimeoutSeconds 60
#>
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$BaseUrl = $(if ($env:DRIFTWISE_SMOKE_URL) { $env:DRIFTWISE_SMOKE_URL } else { 'http://localhost:{0}' -f $(if ($env:DRIFTWISE_WEB_PORT) { $env:DRIFTWISE_WEB_PORT } else { '3000' }) }),
    [string]$Email = $(if ($env:DRIFTWISE_ADMIN_EMAIL) { $env:DRIFTWISE_ADMIN_EMAIL } else { 'admin@driftwise.dev' }),
    [string]$Password = $(if ($env:DRIFTWISE_ADMIN_PASSWORD) { $env:DRIFTWISE_ADMIN_PASSWORD } else { 'driftwise' }),
    [string]$Model = $env:DRIFTWISE_SMOKE_MODEL,
    [ValidateRange(1, 3600)]
    [int]$TimeoutSeconds = 180,
    [switch]$SkipCertificateCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is much faster without it

$BaseUrl = $BaseUrl.TrimEnd('/')
$script:Token = $null
$script:Passed = 0

function Write-Pass([string]$Message) {
    Write-Host ' PASS ' -ForegroundColor Black -BackgroundColor Green -NoNewline
    Write-Host " $Message"
    $script:Passed++
}

function Write-Skip([string]$Message) {
    Write-Host ' SKIP ' -ForegroundColor Black -BackgroundColor Yellow -NoNewline
    Write-Host " $Message"
}

function Stop-Smoke([string]$Message, [string]$Detail) {
    Write-Host ' FAIL ' -ForegroundColor White -BackgroundColor Red -NoNewline
    Write-Host " $Message" -ForegroundColor Red
    if ($Detail) { Write-Host "       $Detail" -ForegroundColor DarkGray }
    exit 1
}

# Calls the API and returns @{ Status = <int>; Body = <parsed JSON or $null>; Raw = <string> }.
# Never throws for HTTP errors, so callers can report the status code.
function Invoke-Api {
    param(
        [ValidateSet('GET', 'POST')] [string]$Method = 'GET',
        [Parameter(Mandatory)] [string]$Path,
        [object]$Body
    )
    $request = @{
        Uri             = "$BaseUrl$Path"
        Method          = $Method
        Headers         = @{ Accept = 'application/json' }
        TimeoutSec      = 30
        UseBasicParsing = $true
    }
    if ($script:Token) { $request.Headers['Authorization'] = "Bearer $($script:Token)" }
    if ($null -ne $Body) {
        $request.Body = ($Body | ConvertTo-Json -Depth 6 -Compress)
        $request.ContentType = 'application/json'
    }
    if ($SkipCertificateCheck) {
        if ($PSVersionTable.PSVersion.Major -lt 6) { Stop-Smoke '-SkipCertificateCheck needs PowerShell 7+' }
        $request.SkipCertificateCheck = $true
    }

    $status = 0
    $raw = ''
    try {
        $response = Invoke-WebRequest @request
        $status = [int]$response.StatusCode
        $raw = [string]$response.Content
    }
    catch {
        $exceptionResponse = $null
        if ($_.Exception.PSObject.Properties['Response']) { $exceptionResponse = $_.Exception.Response }
        if ($null -ne $exceptionResponse) { $status = [int]$exceptionResponse.StatusCode }
        if ($_.ErrorDetails -and $_.ErrorDetails.Message) { $raw = $_.ErrorDetails.Message }
        elseif ($status -eq 0) { $raw = $_.Exception.Message }
    }

    $parsed = $null
    if ($raw) {
        try {
            $parsed = $raw | ConvertFrom-Json
            if ($null -ne $parsed) { $raw = $parsed | ConvertTo-Json -Depth 6 -Compress }
        }
        catch { $parsed = $null }
    }
    return [pscustomobject]@{ Status = $status; Body = $parsed; Raw = $raw }
}

function Wait-ForEndpoint([string]$Path, [string]$Label) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    Write-Host "... waiting for $Label ($BaseUrl$Path, up to ${TimeoutSeconds}s)" -ForegroundColor DarkGray
    while ($true) {
        $result = Invoke-Api -Path $Path
        if ($result.Status -eq 200) { return }
        if ((Get-Date) -ge $deadline) {
            Stop-Smoke "$Label not ready after ${TimeoutSeconds}s (last HTTP status $($result.Status))" $result.Raw
        }
        Start-Sleep -Seconds 3
    }
}

# Lists may be a bare array or a paginated {items, total} object.
function Get-Items($Body) {
    if ($null -eq $Body) { return @() }
    if ($Body.PSObject.Properties['items']) { return @($Body.items) }
    return @($Body)
}

Write-Host "Driftwise smoke test -> $BaseUrl" -ForegroundColor White

Wait-ForEndpoint '/healthz' 'API liveness'
Write-Pass 'liveness   GET /healthz -> 200'

$info = Invoke-Api -Path '/api/v1/system/info'
if ($info.Status -ne 200) { Stop-Smoke "GET /api/v1/system/info -> $($info.Status)" $info.Raw }
Write-Pass ('system     {0} {1} ({2})' -f $info.Body.app_name, $info.Body.version, $info.Body.environment)

$login = Invoke-Api -Method POST -Path '/api/v1/auth/login' -Body @{ email = $Email; password = $Password }
if ($login.Status -ne 200) { Stop-Smoke "login as $Email -> HTTP $($login.Status)" $login.Raw }
$script:Token = $login.Body.access_token
$role = '?'
if ($login.Body.PSObject.Properties['user'] -and $login.Body.user.PSObject.Properties['role']) { $role = $login.Body.user.role }
Write-Pass "login      $Email ($role)"

# Readiness: the components /readyz checks (database, MLflow), read through the
# authenticated component-health endpoint. The worker is reported, not required.
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ($true) {
    $health = Invoke-Api -Path '/api/v1/system/health'
    if ($health.Status -eq 200 -and
        $health.Body.components.database.status -eq 'up' -and
        $health.Body.components.mlflow.status -eq 'up') { break }
    if ((Get-Date) -ge $deadline) {
        Stop-Smoke "database/MLflow not ready after ${TimeoutSeconds}s (GET /api/v1/system/health -> $($health.Status))" $health.Raw
    }
    Start-Sleep -Seconds 3
}
Write-Pass "readiness  database and MLflow up (worker: $($health.Body.components.worker.status))"

$modelsResponse = Invoke-Api -Path '/api/v1/models'
if ($modelsResponse.Status -ne 200) { Stop-Smoke "GET /api/v1/models -> $($modelsResponse.Status)" $modelsResponse.Raw }
$models = Get-Items $modelsResponse.Body
$names = @($models | ForEach-Object { $_.name })
$summary = "models     $($models.Count) registered"
if ($models.Count -gt 0) { $summary += ': ' + ($names -join ', ') }
Write-Pass $summary

$withChampion = @($models | Where-Object { $_.PSObject.Properties['champion'] -and $_.champion } | ForEach-Object { $_.name })
$target = $null
if ($Model) { $target = $Model }
elseif ($withChampion -contains 'iris-classifier') { $target = 'iris-classifier' }
elseif ($withChampion.Count -gt 0) { $target = $withChampion[0] }

if (-not $target) {
    Write-Skip 'predict    no model with a champion yet (run .\scripts\dev.ps1 demo to seed one)'
}
else {
    $detail = Invoke-Api -Path "/api/v1/models/$target"
    if ($detail.Status -ne 200) { Stop-Smoke "GET /api/v1/models/$target -> $($detail.Status)" $detail.Raw }
    $iris = @{ sepal_length = 5.1; sepal_width = 3.5; petal_length = 1.4; petal_width = 0.2 }
    $instance = [ordered]@{}
    foreach ($feature in $detail.Body.schema.features) {
        $value = 1.0
        if ($iris.ContainsKey($feature.name)) { $value = $iris[$feature.name] }
        $instance[$feature.name] = $value
    }
    $prediction = Invoke-Api -Method POST -Path "/api/v1/models/$target/predict" -Body @{ instances = @($instance); return_probabilities = $true }
    if ($prediction.Status -ne 200) { Stop-Smoke "POST /api/v1/models/$target/predict -> $($prediction.Status)" $prediction.Raw }
    $p = $prediction.Body
    Write-Pass ('predict    {0} v{1} -> {2} in {3:N1} ms' -f $p.model_name, $p.model_version, $p.predictions[0].prediction, [double]$p.latency_ms)
}

Write-Host ''
Write-Host "Smoke test passed - $($script:Passed) checks against $BaseUrl" -ForegroundColor Green
exit 0
