@echo off
rem DeBlur v00.01.01b launcher (self-contained copy of app v00.01b in THIS folder). Same venv/weights resolution as app\run_deblur.cmd.
rem Runs from this checkout/worktree; weights and v03/v04 code are read from the MAIN checkout (DEBLUR_REPO_ROOT, auto-detected).
setlocal
set "HERE=%~dp0.."
pushd "%HERE%" || exit /b 1
set "ROOT=%CD%"
rem MAIN checkout: DEBLUR_REPO_ROOT if set; else parent of .worktrees when run from a worktree; else this checkout.
if not defined DEBLUR_REPO_ROOT (
  for %%I in ("%ROOT%\..") do if /i "%%~nxI"==".worktrees" for %%J in ("%ROOT%\..\..") do set "DEBLUR_REPO_ROOT=%%~fJ"
)
if not defined DEBLUR_REPO_ROOT set "DEBLUR_REPO_ROOT=%ROOT%"
rem Python: DEBLUR_PYTHON, else venv in this checkout, else venv in MAIN checkout.
if not defined DEBLUR_PYTHON (
  if exist "%ROOT%\v03\motion_cmp\.venv_motion\Scripts\python.exe" (set "DEBLUR_PYTHON=%ROOT%\v03\motion_cmp\.venv_motion\Scripts\python.exe") else set "DEBLUR_PYTHON=%DEBLUR_REPO_ROOT%\v03\motion_cmp\.venv_motion\Scripts\python.exe"
)
if not exist "%DEBLUR_PYTHON%" (echo Python not found: %DEBLUR_PYTHON% & popd & exit /b 2)
rem Entry is run_app.py (registers this folder as package app before any import). Never python -m app.* here.
if /i "%~1"=="--check" goto :check
"%DEBLUR_PYTHON%" "%~dp0run_app.py" %*
set RC=%ERRORLEVEL%
popd
exit /b %RC%

:check
"%DEBLUR_PYTHON%" "%~dp0run_app.py" --check
set RC=%ERRORLEVEL%
popd
exit /b %RC%
