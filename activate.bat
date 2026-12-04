@echo off

:: Check if the .venv directory does NOT exist
if not exist .venv (
    echo .venv not found. Creating virtual environment...
    python -m venv .venv
) else (
    echo .venv already exists. Skipping creation.
)

:: Activate the virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Checking for missing packages...
python src/requirements.py

if not exist src\compute\models (
    echo Models directory not found. Creating models directory...
    python src/compute/download_models.py
) else (
    echo Models directory already exists. Skipping creation.
)