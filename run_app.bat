@echo off
setlocal

REM Launch Streamlit app with system Python
py -3 -m streamlit run "%~dp0streamlit_app.py"

endlocal
