#!/bin/sh
# Exploratory fixes for images from other sources. Nothing here changes the shipped model.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY -m src.train --model resnet34 --augment strong --run-name resnet34_strongaug
$PY -m src.evaluate --run-name resnet34_strongaug
$PY -m src.evaluate --run-name resnet34_strongaug --tta
$PY -m src.external --runs resnet34_strongaug --exploratory
$PY -m src.colour_fix
