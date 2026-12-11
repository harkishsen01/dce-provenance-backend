# Part C: bring in the Colab results, compare the fingerprints, pack everything.
#
# Run from PowerShell, in this folder, after Part B:
#     powershell -ExecutionPolicy Bypass -File .\finish_windows.ps1
#
# It looks for colab_results.zip in this folder first, then in your Downloads folder
# (the newest one if the browser saved several, e.g. "colab_results (1).zip").

Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$results = Join-Path $PSScriptRoot "results"
if (-not (Test-Path $py)) { Write-Host "Run Part A (run_windows.ps1) first."; exit 1 }

$zip = Get-ChildItem -Path $PSScriptRoot, (Join-Path $HOME "Downloads") -Filter "colab_results*.zip" -ErrorAction SilentlyContinue |
       Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) {
    Write-Host "colab_results.zip not found here or in Downloads. Download it from Colab (Part B, last cell) and run this again."
    exit 1
}
Write-Host "Using $($zip.FullName)"

$colab = Join-Path $results "colab"
if (Test-Path $colab) { Remove-Item $colab -Recurse -Force }
& $py -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $zip.FullName $colab

$fpColab = Get-ChildItem -Path $colab -Recurse -Filter "fp_colab.json" | Select-Object -First 1
$fpWin = Join-Path $results "fp_windows.json"
$out = Join-Path $results "09_fingerprint_compare.txt"
if ($fpColab -and (Test-Path $fpWin)) {
    $lines = & $py s3_fingerprint.py --compare $fpWin $fpColab.FullName 2>&1 | ForEach-Object { "$_" }
    $lines | ForEach-Object { Write-Host $_ }
    $lines | Out-File -FilePath $out -Encoding utf8
} else {
    "Missing fp_windows.json or fp_colab.json; comparison not run." | Tee-Object -FilePath $out
}

$all = Join-Path $PSScriptRoot "results_all.zip"
if (Test-Path $all) { Remove-Item $all -Force }
& $py -c "import shutil; shutil.make_archive('results_all', 'zip', '.', 'results')"
Write-Host ""
Write-Host "Done. All results are packed in:" -ForegroundColor Green
Write-Host "  $all"
