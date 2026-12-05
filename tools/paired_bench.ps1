# Paired timings (plan points D.3.3 and F.5.2): alternate one Stata fit and one Python fit of
# the same configuration, so both see the same state of the machine. PowerShell only (Stata).
#
# Usage, from the project root:
#   python -m validation.bench_cases do          # once: datasets and do-files
#   powershell -File tools\paired_bench.ps1 [-Reps 5] [-Stage F]
#   & .\tools\paired_bench.ps1 -Keys N1000_T10_nc_2r,N5000_T10_c_2r   # some keys, from a
#                                     # PowerShell prompt (with -File the list is one string)
#   python -m validation.bench_cases paired [--stage F]   # medians and Stata / Python ratio
#
# The keys must be among validation.bench_cases.PAIRED, or PAIRED_F with -Stage F (a do-file
# exists for each); by default, all of them. With -Stage, the runs go to
# validation\out\bench_paired_<stage>.csv.
param(
    [int]$Reps = 5,
    [string[]]$Keys = @(),
    [string]$Stage = ""
)
$ErrorActionPreference = "Stop"
if ($Keys.Count -eq 0) {
    $Keys = if ($Stage -eq "F") {
        @("N200_T10_c_2r", "N1000_T10_nc_2r", "N5000_T10_c_2r", "N10000_T10_c_2r",
          "N5000_T20_nc_2r", "N10000_T20_nc_2r", "N10000_T20_c_2r")  # PAIRED_F
    } else {
        @("N1000_T10_nc_2r", "N5000_T10_c_2r", "N10000_T10_c_2r")  # PAIRED
    }
}
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\python.exe"
$suffix = if ($Stage) { "_$Stage" } else { "" }
$stageArgs = if ($Stage) { @("--stage", $Stage) } else { @() }
$csv = Join-Path $root "validation\out\bench_paired$suffix.csv"
$env:PYTHONPATH = $root
Set-Location $root
New-Item -ItemType Directory -Force (Split-Path $csv) | Out-Null
"key,rep,seconds" | Out-File $csv -Encoding ascii
for ($r = 1; $r -le $Reps; $r++) {
    foreach ($key in $Keys) {
        Write-Host "[$r/$Reps] $key"
        & (Join-Path $root "validation\run_stata.ps1") -Do "validation\stata\bench_pair${suffix}_$key.do" -TimeoutSec 1800 -Quiet
        & $python -m validation.bench_cases pair-python $key @stageArgs
    }
}
& $python -m validation.bench_cases paired @stageArgs
