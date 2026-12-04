<#
.SYNOPSIS
  Cargo target runner for AddressSanitizer builds on Windows MSVC (nightly).

.DESCRIPTION
  An ASan-instrumented exe (including every `cargo test` harness) cannot start unless
  clang_rt.asan_dynamic-x86_64.dll is on PATH: Windows reports 0xC0000135 STATUS_DLL_NOT_FOUND
  (Git Bash shows exit 127). This script finds the MSVC runtime with vswhere, prepends its directory to
  PATH for the child process only, runs the program, and turns the silent loader failure into an
  explicit error. Only the MSVC Hostx64\x64 copy is used; the LLVM copy under VC\Tools\Llvm is a
  different build.

  Used as `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER`; see asan-test.ps1. Do not put it in a global
  cargo config.

  `asan-run.ps1 --check` only looks for the runtime: exit 0 when it is found, 3 when it is not (package D8: a
  missing runtime is NOTM for the gate, never a pass).

  Exit codes: the program's own code; 3 when the ASan runtime cannot be found; 4 when the program
  failed to load the runtime.
#>
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { [Console]::Error.WriteLine("asan-run: vswhere.exe not found at $vswhere"); exit 3 }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { [Console]::Error.WriteLine('asan-run: no Visual Studio with the x64 C++ tools found'); exit 3 }
$verFile = Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
if (-not (Test-Path -LiteralPath $verFile)) { [Console]::Error.WriteLine("asan-run: $verFile missing"); exit 3 }
$ver = (Get-Content -LiteralPath $verFile -TotalCount 1).Trim()
$dir = Join-Path $vs "VC\Tools\MSVC\$ver\bin\Hostx64\x64"
if (-not (Test-Path -LiteralPath (Join-Path $dir 'clang_rt.asan_dynamic-x86_64.dll'))) {
    [Console]::Error.WriteLine("asan-run: clang_rt.asan_dynamic-x86_64.dll not found in $dir (install the 'C++ AddressSanitizer' component)")
    exit 3
}
$env:Path = "$dir;$env:Path"
if ($args.Count -ge 1 -and $args[0] -eq '--check') { [Console]::Out.WriteLine("asan-run: runtime found in $dir"); exit 0 }
if ($args.Count -eq 0) { [Console]::Error.WriteLine('asan-run: usage: asan-run.ps1 <exe> [args...]'); exit 2 }
$exe = $args[0]
$rest = @()
if ($args.Count -gt 1) { $rest = $args[1..($args.Count - 1)] }
& $exe @rest
$code = $LASTEXITCODE
if ($code -eq -1073741515) {
    [Console]::Error.WriteLine("asan-run: STATUS_DLL_NOT_FOUND (0xC0000135) while starting $exe")
    exit 4
}
exit $code
