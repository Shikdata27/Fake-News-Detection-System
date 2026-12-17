#!/usr/bin/env bash
# Start the API (port 8000) and the web app (port 5173). Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

die() { echo "run.sh: $*" >&2; exit 1; }
[ -x .venv/bin/uvicorn ] || die 'backend not installed: .venv/bin/pip install -e ".[embeddings,app,dev]"'
command -v npm >/dev/null || die "Node.js (npm) is not on PATH"
for port in 8000 5173; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then die "port $port is already in use"; fi
done
[ -d frontend/node_modules ] || npm --prefix frontend install

trap 'trap - EXIT INT TERM; kill 0' EXIT INT TERM

.venv/bin/uvicorn fakenews.service.api:app --port 8000 &
api=$!
echo "Waiting for the API to load its models..."
until curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null; do
  kill -0 "$api" 2>/dev/null || die "the API stopped; see the messages above"
  sleep 2
done

npm --prefix frontend run dev -- --strictPort &
echo "Open http://localhost:5173"
wait -n   # if either server stops, stop the other
