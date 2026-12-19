rem Builds LASDA-Helper.exe in backend\dist. Analysis packages are installed by the helper on first use.
cd /d "%~dp0"

rmdir /s /q build-venv build dist 2>nul
del /q *.spec 2>nul
python -m venv build-venv
call build-venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python write_build_info.py
python make_icons.py

pyinstaller ^
  --onefile ^
  --windowed ^
  --name "LASDA-Helper" ^
  --add-data "..\index.html;." ^
  --add-data "..\helper.html;." ^
  --icon icon.ico ^
  --collect-all webview ^
  --hidden-import=build_info ^
  --hidden-import=tkinter ^
  --collect-submodules uvicorn ^
  --collect-submodules lasda_core ^
  --add-data "lasda_core\library;lasda_core\library" ^
  --add-data "..\README.md;source" --add-data "..\HOW_IT_WORKS.md;source" --add-data "app.py;source" ^
  --add-data "lasda_core\*.py;source\lasda_core" ^
  --exclude-module pandas --exclude-module numpy --exclude-module matplotlib --exclude-module scipy ^
  app.py

call build-venv\Scripts\deactivate.bat
