#!/bin/sh
# Project Horizon — alias for ./horizon.sh.
# First run checks hardware, builds the engine, packs or verifies 4K slabs, and starts http://127.0.0.1:8080.
# Later runs start the engine + dashboard immediately. Run ./setup.sh --help for options.
cd "$(dirname "$0")" || exit 1
exec ./horizon.sh "$@"
