#!/bin/zsh
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Python environment missing. Follow installation steps in README.md."
  exit 1
fi
exec .venv/bin/python -m banknote_yolo.web
