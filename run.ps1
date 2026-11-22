# PowerShell Runner for Heat-Aware Pedestrian Routing
$env:MPLCONFIGDIR = "$env:TEMP\mpl"
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Launching Heat-Aware Pedestrian Routing GIS Application..." -ForegroundColor Green
Write-Host "Study Area: HSR Layout, Bengaluru, Karnataka, India" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

# Locate correct python (prefers Python 3.13 where packages are installed)
$targetPython = "C:\Users\Dell\AppData\Local\Programs\Python\Python313\python.exe"
if (Test-Path $targetPython) {
    $pyExe = $targetPython
} elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
    $pyExe = "py"
} else {
    $pyExe = "python"
}

& $pyExe -m streamlit run app.py
