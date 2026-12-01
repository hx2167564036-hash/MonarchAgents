#!/usr/bin/env bash
set -euo pipefail

# Build a standalone single-binary distribution of MonarchAgents using PyInstaller.
# Requires: pip install pyinstaller

.venv/bin/python -m PyInstaller \
  --name monarchagents \
  --onefile \
  --add-data "src/monarchagents/web/static:monarchagents/web/static" \
  --hidden-import "uvicorn.logging" \
  --hidden-import "uvicorn.loops.auto" \
  --hidden-import "uvicorn.protocols.http.auto" \
  --hidden-import "uvicorn.lifespan.on" \
  src/monarchagents/__main__.py

echo "Built dist/monarchagents"
