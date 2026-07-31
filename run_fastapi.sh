#!/usr/bin/env bash
set -euo pipefail

uvicorn api:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}"
