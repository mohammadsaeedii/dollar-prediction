#!/bin/zsh
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Python environment missing. Follow installation steps in README.md."
  exit 1
fi
.venv/bin/python -m scripts.restore_release_assets || exit 1
exec .venv/bin/python -m banknote_yolo.web
