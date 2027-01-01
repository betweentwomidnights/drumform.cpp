# Checks that what a Windows release ships needs nothing but Windows and a graphics driver.
# Usage: releases/check-windows.ps1 <stage-dir>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"

$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
$dumpbin = Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" | Select-Object -Last 1
$failed = $false
foreach ($file in "Drumform\Drumform.vst3\Contents\x86_64-win\Drumform.vst3", "Drumform\Drumform.exe", "drumform-cli\drumform-cli.exe") {
    $path = Join-Path $Stage $file
    $lines = & $dumpbin.FullName /nologo /dependents $path
    if ($LASTEXITCODE -ne 0) { throw "dumpbin could not read $path" }
    $delayed = $false
    $needs = @()
    foreach ($line in $lines) {
        if ($line -match "delay load dependencies") { $delayed = $true }
        elseif ($line -match "^\s+(\S+\.dll)$" -and -not $delayed) { $needs += $Matches[1] }
    }
    Write-Host "$file needs $($needs -join ', ')"
    if (-not $needs) { Write-Host "  FAIL: no dependencies found"; $failed = $true }
    foreach ($dll in $needs) {
        if ($dll -match "^(msvcp|vcruntime|vcomp|ggml|vulkan|api-ms)" -or -not (Test-Path "$env:SystemRoot\System32\$dll")) {
            Write-Host "  FAIL: $dll is not part of Windows"
            $failed = $true
        }
    }
}
if ($failed) { exit 1 }
Write-Host "Windows release checks passed"
