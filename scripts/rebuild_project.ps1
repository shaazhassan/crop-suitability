$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Project virtual environment not found. Create .venv and install requirements.txt first.' }
function Invoke-ProjectScript([string]$ScriptPath) {
    & $Python $ScriptPath
    if ($LASTEXITCODE -ne 0) { throw "Failed: $ScriptPath (exit $LASTEXITCODE)" }
}
Invoke-ProjectScript 'scripts\download_public_sources.py'
Invoke-ProjectScript 'scripts\03_prepare_study_area.py'
Invoke-ProjectScript 'scripts\04_download_nasa_power.py'
Invoke-ProjectScript 'scripts\05_extract_landsat_parallel.py'
Invoke-ProjectScript 'scripts\07_build_model_dataset.py'
Invoke-ProjectScript 'scripts\09_compare_models.py'
Invoke-ProjectScript 'scripts\08_train_and_evaluate.py'
Write-Host 'Rebuild finished. Start the dashboard with: .\.venv\Scripts\python.exe -m streamlit run app\dashboard.py'
