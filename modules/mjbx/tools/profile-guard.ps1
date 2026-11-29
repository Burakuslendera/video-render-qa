<#
.SYNOPSIS
  Detect toolchain or Blender side effects in the user profile (issue C).

.DESCRIPTION
  -Save <file>   records file count, total bytes and newest write time of the watched profile paths.
  -Check <file>  compares the current state with the saved one; exit 1 and a list when anything
                 changed. Watched: the Miri cache (%LOCALAPPDATA%\rust-lang), the real Blender
                 userpref.blend, ~/.cargo, ~/.rustup.
  Blender tests that install or enable extensions must run with BLENDER_USER_RESOURCES=<temp dir>
  (the Rust devTools env.ps1 sets it); run this guard around them.
#>
param([string]$Save = '', [string]$Check = '')
$ErrorActionPreference = 'Stop'
$paths = [ordered]@{
    'miri-cache'    = Join-Path $env:LOCALAPPDATA 'rust-lang'
    'blender-prefs' = Join-Path $env:APPDATA 'Blender Foundation\Blender'
    'dot-cargo'     = Join-Path $env:USERPROFILE '.cargo'
    'dot-rustup'    = Join-Path $env:USERPROFILE '.rustup'
}
function Get-State {
    $s = [ordered]@{}
    foreach ($k in $paths.Keys) {
        $p = $paths[$k]
        if (-not (Test-Path -LiteralPath $p)) { $s[$k] = 'absent'; continue }
        $files = @(Get-ChildItem -LiteralPath $p -Recurse -File -Force -ErrorAction SilentlyContinue)
        $newest = if ($files.Count) { ($files | Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum.ToString('o') } else { 'none' }
        $bytes = if ($files.Count) { ($files | Measure-Object -Property Length -Sum).Sum } else { 0 }
        $s[$k] = "files=$($files.Count) bytes=$bytes newest=$newest"
    }
    $s
}
if ($Save) {
    (Get-State).GetEnumerator() | ForEach-Object { "$($_.Key)`t$($_.Value)" } | Set-Content -LiteralPath $Save -Encoding ascii
    Write-Output "saved $Save"
    exit 0
}
if ($Check) {
    $old = @{}
    Get-Content -LiteralPath $Check | ForEach-Object { $k, $v = $_ -split "`t", 2; $old[$k] = $v }
    $bad = 0
    foreach ($e in (Get-State).GetEnumerator()) {
        if ($old[$e.Key] -ne $e.Value) { Write-Output "CHANGED $($e.Key): was [$($old[$e.Key])] now [$($e.Value)]"; $bad++ }
        else { Write-Output "unchanged $($e.Key)" }
    }
    exit $(if ($bad) { 1 } else { 0 })
}
Write-Error 'use -Save <file> or -Check <file>'
exit 2
