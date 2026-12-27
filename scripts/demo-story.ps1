<#
.SYNOPSIS
    Driftwise demo story: simulated drift, followed from detection to the approval gate
    (PowerShell twin of scripts/demo-story.sh).

.DESCRIPTION
    Starts the demo story for one model (the same as "Simulate drift" in the console) and
    prints its four steps as they happen: simulated traffic, drift check, retrain and approval
    gate. Open the system map next to it to show the loop at work. Everything the story sends
    is made up and marked as simulated.

    Sign in with an API key with full access (DRIFTWISE_API_KEY) or, by default, with the admin
    of the local stack (DRIFTWISE_ADMIN_EMAIL, DRIFTWISE_ADMIN_PASSWORD). Needs an editor or
    admin, and "Simulate drift" switched on under Settings -> Features. Exits with code 0 when
    the story finished, 1 when a step failed or it timed out.

.PARAMETER Model
    Model to run the story for (default iris-classifier, the demo model).

.PARAMETER BaseUrl
    URL of the web console or the API (default DRIFTWISE_URL, else http://localhost:3000).

.PARAMETER ApiKey
    API key with full access. Without one, the script signs in with Email and Password.

.PARAMETER Drift
    How far the inputs move, 0.1 to 1 (default 0.7).

.PARAMETER Requests
    How many made-up requests to send (default 600).

.PARAMETER Features
    Inputs to move, comma-separated (default: every input).

.PARAMETER NoRetrain
    Do not queue a retrain when the model's policy would not.

.EXAMPLE
    .\scripts\demo-story.ps1

.EXAMPLE
    .\scripts\demo-story.ps1 iris-classifier -Drift 0.9 -Features petal_length,petal_width
#>
#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Model = 'iris-classifier',
    [string]$BaseUrl = $(if ($env:DRIFTWISE_URL) { $env:DRIFTWISE_URL } else { 'http://localhost:{0}' -f $(if ($env:DRIFTWISE_WEB_PORT) { $env:DRIFTWISE_WEB_PORT } else { '3000' }) }),
    [string]$ApiKey = $env:DRIFTWISE_API_KEY,
    [string]$Email = $(if ($env:DRIFTWISE_ADMIN_EMAIL) { $env:DRIFTWISE_ADMIN_EMAIL } else { 'admin@driftwise.dev' }),
    [string]$Password = $(if ($env:DRIFTWISE_ADMIN_PASSWORD) { $env:DRIFTWISE_ADMIN_PASSWORD } else { 'driftwise' }),
    [ValidateRange(0.1, 1.0)]
    [double]$Drift = 0,
    [ValidateRange(0, 5000)]
    [int]$Requests = 0,
    [string]$Features = '',
    [switch]$NoRetrain,
    [ValidateRange(1, 7200)]
    [int]$TimeoutSeconds = 600,
    [switch]$SkipCertificateCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$BaseUrl = $BaseUrl.TrimEnd('/')
$script:Token = $null

function Stop-Story([string]$Message, [object]$Result) {
    Write-Host "x $Message" -ForegroundColor Red
    if ($null -ne $Result -and $null -ne $Result.Body -and $Result.Body.PSObject.Properties['error']) {
        Write-Host ('  {0}: {1}' -f $Result.Body.error.code, $Result.Body.error.message) -ForegroundColor DarkGray
    }
    exit 1
}

# Calls the API and returns @{ Status = <int>; Body = <parsed JSON or $null> }. Never throws for
# HTTP errors, so callers can report the status code.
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
    if ($ApiKey) { $request.Headers['X-API-Key'] = $ApiKey }
    elseif ($script:Token) { $request.Headers['Authorization'] = "Bearer $($script:Token)" }
    if ($null -ne $Body) {
        $request.Body = ($Body | ConvertTo-Json -Depth 6 -Compress)
        $request.ContentType = 'application/json'
    }
    if ($SkipCertificateCheck) {
        if ($PSVersionTable.PSVersion.Major -lt 6) { Stop-Story '-SkipCertificateCheck needs PowerShell 7+' $null }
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
    }
    $parsed = $null
    if ($raw) {
        try { $parsed = $raw | ConvertFrom-Json } catch { $parsed = $null }
    }
    return [pscustomobject]@{ Status = $status; Body = $parsed }
}

$modelPath = [uri]::EscapeDataString($Model)
Write-Host "Driftwise demo story -> $Model on $BaseUrl"
Write-Host 'Simulated: the traffic is made up for a demonstration. The retrain is real.' -ForegroundColor Yellow
Write-Host ''

if (-not $ApiKey) {
    $login = Invoke-Api -Method POST -Path '/api/v1/auth/login' -Body @{ email = $Email; password = $Password }
    if ($login.Status -ne 200) { Stop-Story "sign-in as $Email -> HTTP $($login.Status)" $login }
    $script:Token = $login.Body.access_token
}

$body = @{ retrain = (-not $NoRetrain) }
if ($Drift -gt 0) { $body.drift = $Drift }
if ($Requests -gt 0) { $body.n = $Requests }
if ($Features) { $body.drift_features = @($Features.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }

$started = Invoke-Api -Method POST -Path "/api/v1/models/$modelPath/demo-story" -Body $body
if ($started.Status -eq 429) {
    Stop-Story ('a story ran for {0} a moment ago; try again in {1} s' -f $Model, $started.Body.error.details.retry_after) $null
}
if ($started.Status -ne 202) { Stop-Story "could not start the story (HTTP $($started.Status))" $started }
Write-Host ('Story started as job #{0}. Follow it on the system map: {1}/map?model={2}' -f $started.Body.job_id, $BaseUrl, $modelPath)
Write-Host ''

$shown = @{}
$story = $started.Body
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$index = 0
while ($true) {
    $index = 0
    foreach ($step in $story.steps) {
        $index++
        if ($shown.ContainsKey($step.key) -and $shown[$step.key] -eq $step.state) { continue }
        $detail = if ($step.detail) { " - $($step.detail)" } else { '' }
        switch ($step.state) {
            'running' { Write-Host "... $index/4 $($step.label)" -ForegroundColor DarkGray }
            'done' { Write-Host "ok  $index/4 $($step.label)$detail" -ForegroundColor Green }
            'skipped' { Write-Host "--  $index/4 $($step.label)$detail" -ForegroundColor Yellow }
            'failed' { Write-Host "x   $index/4 $($step.label)$detail" -ForegroundColor Red }
            default { continue }
        }
        $shown[$step.key] = $step.state
    }
    if ($story.status -eq 'finished') {
        Write-Host ''
        Write-Host "Story finished. Open $BaseUrl/models/$modelPath to see the result." -ForegroundColor Green
        exit 0
    }
    if ($story.status -in @('failed', 'cancelled')) { Stop-Story "the story $($story.status)" $null }
    if ((Get-Date) -ge $deadline) { Stop-Story "the story did not finish within ${TimeoutSeconds}s" $null }
    Start-Sleep -Seconds 2
    $result = Invoke-Api -Path "/api/v1/models/$modelPath/demo-story"
    if ($result.Status -ne 200) { Stop-Story "GET /api/v1/models/$Model/demo-story -> HTTP $($result.Status)" $result }
    $story = $result.Body
}
