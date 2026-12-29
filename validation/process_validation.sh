#!/usr/bin/env bash
set -e

# Data paths are relative to the repository root
cd "$(dirname "$0")/.."

python validation/annual_validation.py
python validation/roc_validation.py
python validation/validation_summary.py
