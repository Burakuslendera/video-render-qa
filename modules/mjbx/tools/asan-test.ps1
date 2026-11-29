<#
.SYNOPSIS
  Run `cargo test` for a crate under AddressSanitizer (Windows MSVC, nightly).

.DESCRIPTION
  Sets RUSTFLAGS=-Zsanitizer=address, a separate CARGO_TARGET_DIR (so normal and ASan builds never
  mix), and the cargo target runner asan-run.ps1, then runs `cargo test --target x86_64-pc-windows-msvc`.
  `--target` keeps build scripts and proc macros (serde_derive) out of the instrumented build.
  Needs the shared Rust toolchain environment (env.ps1 in the Rust devTools directory): run it first, or
  set MJBX_RUST_ENV to its path and it is dot-sourced here when RUSTUP_HOME is unset. It must set
  RUSTUP_HOME, CARGO_HOME and CARGO_TARGET_DIR_BASE; nothing is written to the user profile.

  -SelfCheck  builds tools/asan_selfcheck and requires that a deliberate heap overflow and a deliberate
              stack overflow are each reported as AddressSanitizer errors with a file:line, and that
              the clean test passes. Exit 0 only when all three hold.
  -Manifest   Cargo.toml to test (default: modules/mjbx/Cargo.toml, the workspace).
  -TargetDir  CARGO_TARGET_DIR for the ASan build (default $env:CARGO_TARGET_DIR_BASE\mjbx-asan).
  Extra arguments after `--` go to the test harness.
#>
param(
    [switch]$SelfCheck,
    [string]$Manifest = '',
    [string]$TargetDir = '',
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$TestArgs
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:RUSTUP_HOME) {
    if (-not $env:MJBX_RUST_ENV) { throw 'run the Rust devTools env.ps1 first, or set MJBX_RUST_ENV to its path' }
    . $env:MJBX_RUST_ENV
}
if (-not $TargetDir) {
    if (-not $env:CARGO_TARGET_DIR_BASE) { throw 'pass -TargetDir or set CARGO_TARGET_DIR_BASE' }
    $TargetDir = Join-Path $env:CARGO_TARGET_DIR_BASE 'mjbx-asan'
}
if ($env:RUSTUP_HOME.StartsWith($env:USERPROFILE, [StringComparison]::OrdinalIgnoreCase)) { throw 'RUSTUP_HOME points into the user profile; refusing to run' }
$target = 'x86_64-pc-windows-msvc'
if ($here -match '\s') { throw "tools path contains whitespace; cargo splits the runner string on spaces: $here" }
$runner = "pwsh -NoProfile -File $here\asan-run.ps1"
Set-Item -Path 'Env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER' -Value $runner
$env:RUSTFLAGS = '-Zsanitizer=address'
$env:CARGO_TARGET_DIR = $TargetDir
$env:ASAN_OPTIONS = 'detect_leaks=0:abort_on_error=0'  # LSan is not available on Windows

function Invoke-Cargo([string[]]$CargoArgs) {
    $out = & cargo @CargoArgs 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Code = $LASTEXITCODE; Text = ($out -join "`n") }
}

if ($SelfCheck) {
    $m = Join-Path $here 'asan_selfcheck\Cargo.toml'
    $env:CARGO_TARGET_DIR = "$TargetDir-selfcheck"
    $fail = 0
    $clean = Invoke-Cargo @('test', '--manifest-path', $m, '--target', $target, '--', 'clean_passes')
    if ($clean.Code -ne 0) { Write-Output $clean.Text; Write-Error 'selfcheck: clean test failed'; $fail++ } else { Write-Output 'selfcheck: clean test passed' }
    foreach ($t in @('heap_overflow', 'stack_overflow')) {
        $r = Invoke-Cargo @('test', '--manifest-path', $m, '--target', $target, '--', '--ignored', $t)
        $kind = if ($t -eq 'heap_overflow') { 'heap-buffer-overflow' } else { 'stack-buffer-overflow' }
        $hit = ($r.Text -match "AddressSanitizer: $kind") -and ($r.Text -match 'asan_selfcheck[\\/]src[\\/]lib\.rs:\d+') -and ($r.Code -ne 0)
        if ($hit) { Write-Output "selfcheck: $t reported by ASan with file:line (exit $($r.Code))" }
        else { Write-Output $r.Text; Write-Error "selfcheck: $t was NOT reported"; $fail++ }
    }
    exit $(if ($fail -eq 0) { 0 } else { 1 })
}

if (-not $Manifest) { $Manifest = Join-Path (Split-Path -Parent $here) 'Cargo.toml' }
$a = @('test', '--manifest-path', $Manifest, '--target', $target)
if ($TestArgs) { $a += $TestArgs }
& cargo @a
exit $LASTEXITCODE
