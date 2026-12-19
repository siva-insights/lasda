#!/bin/bash
# Builds "LASDA Helper.app" in backend/dist. The analysis packages are not bundled: the helper installs
# its own Python environment on first use (Step 1.4), which keeps this app small.
set -e
cd "$(dirname "$0")"

rm -rf build-venv build dist ./*.spec
python3 -m venv build-venv
source build-venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python write_build_info.py
python make_icons.py

pyinstaller \
  --windowed \
  --name "LASDA Helper" \
  --add-data "../index.html:." \
  --add-data "../helper.html:." \
  --icon icon.icns \
  --osx-bundle-identifier org.lasda.helper \
  --collect-all webview \
  --hidden-import=build_info \
  --hidden-import=tkinter \
  --collect-submodules uvicorn \
  --collect-submodules lasda_core \
  --add-data "lasda_core/library:lasda_core/library" \
  --add-data "../README.md:source" --add-data "../HOW_IT_WORKS.md:source" --add-data "app.py:source" \
  --add-data "lasda_core/*.py:source/lasda_core" \
  --exclude-module pandas --exclude-module numpy --exclude-module matplotlib --exclude-module scipy \
  app.py

deactivate
echo "Done: dist/LASDA Helper.app"
