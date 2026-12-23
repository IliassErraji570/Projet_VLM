@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Installation du projet (environ 2 Go a telecharger) ===
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.12 est introuvable. Installez-le depuis https://www.python.org/downloads/ puis relancez.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto :erreur
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :erreur
".venv\Scripts\python.exe" src\check_machine.py
if errorlevel 1 goto :erreur
echo.
echo === Installation terminee. Lancez lancer_demo.bat ===
pause
exit /b 0
:erreur
echo.
echo *** Un probleme est survenu : lisez le message ci-dessus et la section Problemes frequents du README ***
pause
exit /b 1
