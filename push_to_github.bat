@echo off
echo ======================================================================
echo Pushing Heat-Aware Pedestrian Routing Project to GitHub...
echo Repository: https://github.com/kp-0705/Heat-Aware-Pedestrian-Route-Optimization-Using-GIS.git
echo ======================================================================

where git >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Git is not installed on your computer or not in PATH!
    echo Please download and install Git from: https://git-scm.com/download/win
    echo Then run this script again.
    pause
    exit /b 1
)

echo [1/5] Initializing Git repository...
git init

echo [2/5] Staging all files...
git add .

echo [3/5] Creating commit...
git commit -m "Initial commit: Heat-Aware Pedestrian Route Optimization Using GIS"

echo [4/5] Setting main branch and remote origin...
git branch -M main
git remote remove origin >nul 2>nul
git remote add origin https://github.com/kp-0705/Heat-Aware-Pedestrian-Route-Optimization-Using-GIS.git

echo [5/5] Pushing to GitHub...
git push -u origin main

echo.
if %ERRORLEVEL% EQU 0 (
    echo [SUCCESS] Project pushed successfully to GitHub!
) else (
    echo [NOTICE] If prompted above, please sign in with your GitHub account in your browser.
)
pause
