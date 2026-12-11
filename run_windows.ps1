# Part A: run every Windows step of the DCE guide and save the output.
#
# Run from PowerShell, in this folder:
#     powershell -ExecutionPolicy Bypass -File .\run_windows.ps1
#
# Needs Python 3.12 (the "py" launcher). Takes about 20 to 40 minutes.
# Everything is written to the "results" folder next to this script.

Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$results = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
$summary = Join-Path $results "summary_windows.txt"
"DCE Windows run, started $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Out-File -FilePath $summary -Encoding utf8

function Write-Summary([string]$line) {
    Write-Host $line
    $line | Out-File -FilePath $summary -Encoding utf8 -Append
}

# 1. Python environment -------------------------------------------------------
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Creating the Python 3.12 environment (.venv)..."
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $py)) {
        Write-Summary "FAILED: could not create .venv. Is Python 3.12 installed? Try: py -3.12 --version"
        exit 1
    }
}
Write-Host "Installing the pinned packages (a few minutes the first time)..."
& $py -m pip install --disable-pip-version-check -q -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) {
    Write-Summary "FAILED: pip install -r requirements-lock.txt"
    exit 1
}

# Runs one step, shows its output, saves it to results\<name>.txt, records PASS or FAIL.
function Invoke-Step([string]$name, [string[]]$arguments) {
    $out = Join-Path $results "$name.txt"
    Write-Host ""
    Write-Host "=== $name : python $($arguments -join ' ') ===" -ForegroundColor Cyan
    $lines = & $py @arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $lines | ForEach-Object { Write-Host $_ }
    $lines | Out-File -FilePath $out -Encoding utf8
    if ($code -eq 0) { Write-Summary "PASS  $name" } else { Write-Summary "FAIL  $name (exit code $code)" }
}

# 2. Version, tests, reference root ------------------------------------------
Invoke-Step "00_version" @("-c", "import benchmark_tolerance as b; print(b.SCRIPT_VERSION)")
Invoke-Step "00_tests" @("-m", "unittest", "-v", "test_dce_runtime", "test_dce_tolerance")
Invoke-Step "00_reference_root" @("dce_benchmark.py")

# 3. Paper benchmarks (Q1 to Q3) -------------------------------------------------
Invoke-Step "01_benchmark_dce" @("benchmark_dce.py")
Invoke-Step "01_realistic_hash_once" @("benchmark_realistic.py", "--h5ad", "pbmc3k_raw.h5ad", "--hash-input-once")
Invoke-Step "01_realistic_hash_each" @("benchmark_realistic.py", "--h5ad", "pbmc3k_raw.h5ad")

# 4. Tolerance benchmark, recorded on this PC ---------------------------------
if (Test-Path "run_win") {
    $old = "run_win_old_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
    Rename-Item -Path "run_win" -NewName $old
    Write-Host "An earlier run_win folder was kept as $old"
}
Invoke-Step "02_tolerance_windows" @("benchmark_tolerance.py", "all", "--h5ad", "pbmc3k_raw.h5ad", "--out", "run_win", "--latex")

# 5. Windows half of the S3 fingerprint ---------------------------------------
Invoke-Step "03_fingerprint_windows" @("s3_fingerprint.py", "run_win", "--out", "results\fp_windows.json", "--probe")

# 6. Pack the recording for Colab (zip made by Python so paths use "/") ------
& $py -c "import shutil; shutil.make_archive('results/run_win', 'zip', '.', 'run_win')"
if (Test-Path (Join-Path $results "run_win.zip")) {
    Write-Summary "PASS  packed results\run_win.zip for Colab"
} else {
    Write-Summary "FAIL  could not create results\run_win.zip"
}

Write-Host ""
Write-Host "Part A finished. Summary:" -ForegroundColor Green
Get-Content $summary | ForEach-Object { Write-Host "  $_" }
Write-Host ""
Write-Host "Next: Part B. In Colab, upload dce_colab.ipynb and, when asked, these two files:"
Write-Host "  $(Join-Path $PSScriptRoot 'results\run_win.zip')"
Write-Host "  the repository zip (GitHub: Code > Download ZIP)"
