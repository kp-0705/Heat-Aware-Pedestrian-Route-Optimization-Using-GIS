# PowerShell Script to Push to GitHub
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Pushing Heat-Aware Pedestrian Routing Project to GitHub..." -ForegroundColor Green
Write-Host "Repository: https://github.com/kp-0705/Heat-Aware-Pedestrian-Route-Optimization-Using-GIS.git" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Git is not installed on your system or not found in PATH!" -ForegroundColor Red
    Write-Host "Please download and install Git from: https://git-scm.com/download/win" -ForegroundColor Yellow
    Write-Host "After installing, re-open this terminal and run this script again." -ForegroundColor Yellow
    pause
    exit 1
}

Write-Host "[1/5] Initializing Git repository..." -ForegroundColor Cyan
git init

Write-Host "[2/5] Staging files..." -ForegroundColor Cyan
git add .

Write-Host "[3/5] Creating commit..." -ForegroundColor Cyan
git commit -m "Initial commit: Heat-Aware Pedestrian Route Optimization Using GIS"

Write-Host "[4/5] Setting main branch and remote origin..." -ForegroundColor Cyan
git branch -M main
git remote remove origin 2>$null
git remote add origin https://github.com/kp-0705/Heat-Aware-Pedestrian-Route-Optimization-Using-GIS.git

Write-Host "[5/5] Pushing to GitHub..." -ForegroundColor Cyan
git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[SUCCESS] Project successfully pushed to GitHub!" -ForegroundColor Green
} else {
    Write-Host "`n[NOTICE] Please authorize GitHub sign-in in your browser if prompted." -ForegroundColor Yellow
}
