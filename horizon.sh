#!/bin/sh
# Project Horizon — DeepSeek-V4.1-Flash-1017 (748B 4-bit MXFP4 + MXFP8 Engram + D-Spark) on your own GPUs.
# Zero external Python packages required (100% Python 3.10+ stdlib). System Python is never modified.
cd "$(dirname "$0")" || exit 1

ok_py() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }

PY=""
if [ -x .venv/bin/python ] && ok_py .venv/bin/python; then
  PY=".venv/bin/python"
else
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && ok_py "$c"; then
      PY="$c"
      break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Project Horizon requires Python 3.10 or newer. Install it and re-run ./setup.sh:"
    echo "  Ubuntu/Debian: sudo apt-get install -y python3 python3-venv"
    echo "  Fedora:        sudo dnf install -y python3"
    echo "  Arch:          sudo pacman -S python"
    exit 1
  fi
  # Create optional local .venv when venv module is available; otherwise run cleanly on system python3 stdlib.
  "$PY" -m venv .venv >/dev/null 2>&1 && PY=".venv/bin/python"
fi

exec "$PY" -u horizon.py "$@"
