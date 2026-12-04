#!/usr/bin/env bash
# Stop the local dev servers (FastAPI :8000, Vite :5173) if they are running.
set -u
for port in 8000 5173; do
  pids=""
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
  else
    pids="$(ss -ltnp 2>/dev/null | awk -v p=":$port" '$4 ~ p' | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | sort -u)"
  fi
  if [ -n "$pids" ]; then
    echo "stopping port $port (pids: $pids)"
    kill $pids 2>/dev/null || true
  else
    echo "port $port: nothing listening"
  fi
done
