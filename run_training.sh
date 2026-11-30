#!/bin/bash
# Train the three models one after another with identical settings.
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python -u -m src.train --model scratch
.venv/bin/python -u -m src.train --model resnet34
.venv/bin/python -u -m src.train --model resnet34 --no-pretrained --run-name resnet34_noimagenet
