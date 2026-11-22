@echo off
set MPLCONFIGDIR=%TEMP%\mpl
echo ======================================================================
echo Launching Heat-Aware Pedestrian Routing GIS Application...
echo Study Area: HSR Layout, Bengaluru, Karnataka, India
echo ======================================================================
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -m streamlit run app.py
) else (
    "C:\Users\Dell\AppData\Local\Programs\Python\Python313\python.exe" -m streamlit run app.py
)
pause
