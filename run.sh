#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/backend/.deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 &
backend_pid=$!
trap 'kill "$backend_pid" 2>/dev/null || true' EXIT INT TERM
npm run dev --prefix frontend -- --host 127.0.0.1
