# Paired timings (plan point D.3.3): alternate one Stata fit and one Python fit of the same
# configuration, so both see the same state of the machine. PowerShell only (Stata).
#
# Usage, from the project root:
#   python -m validation.bench_cases do          # once: datasets and do-files
#   powershell -File tools\paired_bench.ps1 [-Reps 5] [-Keys N1000_T10_nc_2r,...]
#   python -m validation.bench_cases paired      # medians and Stata / Python ratio
#
# The keys must be among validation.bench_cases.PAIRED (a do-file exists for each).
param(
    [int]$Reps = 5,
    [string[]]$Keys = @("N1000_T10_nc_2r", "N5000_T10_c_2r", "N10000_T10_c_2r")
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\python.exe"
$csv = Join-Path $root "validation\out\bench_paired.csv"
$env:PYTHONPATH = $root
Set-Location $root
New-Item -ItemType Directory -Force (Split-Path $csv) | Out-Null
"key,rep,seconds" | Out-File $csv -Encoding ascii
for ($r = 1; $r -le $Reps; $r++) {
    foreach ($key in $Keys) {
        Write-Host "[$r/$Reps] $key"
        & (Join-Path $root "validation\run_stata.ps1") -Do "validation\stata\bench_pair_$key.do" -TimeoutSec 1800 -Quiet
        & $python -m validation.bench_cases pair-python $key
    }
}
& $python -m validation.bench_cases paired
