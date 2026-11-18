@echo off
rem DeBlur v00.01.01b launcher (project root). Starts app_v00.01.01b, a self-contained copy of app v00.01b.
rem Double-click it, or run it from any folder. Extra arguments are passed through (for example --check).
call "%~dp0app_v00.01.01b\run_deblur.cmd" %*
exit /b %ERRORLEVEL%
