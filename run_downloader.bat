@echo off
cd /d %~dp0
python -c "import yaml" 2>nul || pip install pyyaml
python civitai_downloader.py
pause
