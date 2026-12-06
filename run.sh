#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -x "/opt/anaconda3/bin/python3" ]; then
  PY="/opt/anaconda3/bin/python3"
else
  PY="$(command -v python3)"
fi

if [ ! -f "ml/artifacts/datelens_models.pkl" ]; then
  echo "Training DateLens ML models..."
  "$PY" -m ml.train
fi

echo "Starting DateLens on http://${HOST:-127.0.0.1}:${PORT:-8000} ..."
exec "$PY" -m backend.main
