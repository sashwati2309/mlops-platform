<#
.SYNOPSIS
    Syntax-checks every PowerShell script in scripts/ (used by CI and `dev test-infra`).

.DESCRIPTION
    Parses each *.ps1 file with the PowerShell language parser and fails on any parse
    error. When the PSScriptAnalyzer module is installed, its warnings and errors are
    reported too (errors fail the check).

.EXAMPLE
    pwsh -NoProfile -File scripts/check-powershell.ps1
#>
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Path = $PSScriptRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$files = @(Get-ChildItem -Path $Path -Filter '*.ps1' -File | Sort-Object Name)
if ($files.Count -eq 0) {
    Write-Host "No PowerShell scripts found in $Path" -ForegroundColor Yellow
    exit 0
}

$failed = $false
foreach ($file in $files) {
    $tokens = $null
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$errors)
    if ($errors.Count -gt 0) {
        $failed = $true
        Write-Host "FAIL  $($file.Name)" -ForegroundColor Red
        foreach ($e in $errors) {
            Write-Host ("      line {0}: {1}" -f $e.Extent.StartLineNumber, $e.Message) -ForegroundColor Red
        }
    }
    else {
        Write-Host "ok    $($file.Name)" -ForegroundColor Green
    }
}

if (Get-Module -ListAvailable -Name PSScriptAnalyzer) {
    $findings = @(Invoke-ScriptAnalyzer -Path $Path -Severity Warning, Error)
    foreach ($f in $findings) {
        $colour = if ($f.Severity -eq 'Error') { 'Red' } else { 'Yellow' }
        Write-Host ("{0,-7} {1}:{2} {3} - {4}" -f $f.Severity, $f.ScriptName, $f.Line, $f.RuleName, $f.Message) -ForegroundColor $colour
    }
    if (@($findings | Where-Object { $_.Severity -eq 'Error' }).Count -gt 0) { $failed = $true }
    Write-Host "PSScriptAnalyzer: $($findings.Count) finding(s)" -ForegroundColor Cyan
}
else {
    Write-Host 'PSScriptAnalyzer not installed - parser check only (Install-Module PSScriptAnalyzer -Scope CurrentUser)' -ForegroundColor DarkGray
}

if ($failed) { exit 1 }
exit 0
