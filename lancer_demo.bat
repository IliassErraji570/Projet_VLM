j@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lancez d'abord installer.bat
  pause
  exit /b 1
)
echo La demo s'ouvrira dans le navigateur : http://127.0.0.1:7860
echo Pour l'arreter : fermez cette fenetre.
".venv\Scripts\python.exe" demo\app.py --ouvrir
pause
