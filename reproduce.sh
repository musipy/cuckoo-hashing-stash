#!/bin/sh
# Thin wrapper around reproduce.py (macOS / Linux).  Usage: sh reproduce.sh [--quick]
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec "$PY" reproduce.py "$@"
