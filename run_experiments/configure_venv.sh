#!/bin/bash
# configure_venv.sh
# Set up the Python virtual environment for replication experiments.

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/venvsingularity}"
REQUIREMENTS="${REQUIREMENTS:-$PROJECT_ROOT/requirements.txt}"

if [ ! -f "$REQUIREMENTS" ]; then
    echo "Error: requirements file not found: $REQUIREMENTS"
    exit 1
fi

echo "================================================================"
echo "Configuring Python Virtual Environment"
echo "================================================================"
echo "Project Root: $PROJECT_ROOT"
echo "Venv Path:    $VENV_PATH"
echo "Requirements: $REQUIREMENTS"
echo "================================================================"
echo ""

if [ -d "$VENV_PATH" ]; then
    echo "Virtual environment already exists at: $VENV_PATH"
    echo "  To recreate it, remove the directory first."
else
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_PATH"
    echo "Virtual environment created"
fi

echo ""
echo "Activating virtual environment..."
source "$VENV_PATH/bin/activate"

echo "Python location: $(which python)"
echo "Python version:  $(python --version)"
echo ""

echo "Upgrading pip..."
pip install --upgrade pip

echo ""
echo "Installing dependencies from requirements.txt..."
pip install -r "$REQUIREMENTS"

echo ""
echo "================================================================"
echo "Virtual environment configured successfully"
echo "================================================================"
echo ""
echo "To use this environment:"
echo "  source $VENV_PATH/bin/activate"
echo ""
