#!/bin/sh
# One command for the local web demo: ./demo.sh
set -e
cd "$(dirname "$0")"
if [ ! -f checkpoints/resnet34.pt ]; then
    echo "No trained model at checkpoints/resnet34.pt. See 'How to run' in README.md to train it." >&2
    exit 1
fi
if [ ! -x .venv/bin/python ]; then
    echo "First run: creating .venv and installing pinned packages (needs Python 3.11)..."
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python app.py
