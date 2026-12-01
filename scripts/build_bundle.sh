#!/usr/bin/env bash
set -euo pipefail

# Build a standalone macOS MonarchAgents.app bundle using PyInstaller.
# Requires: uv sync --extra desktop

ARCH="$(uname -m)"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYINSTALLER_CONFIG_DIR="${PYINSTALLER_CONFIG_DIR:-$PWD/build/pyinstaller-cache}"

"$PYTHON_BIN" -m PyInstaller \
  --noconfirm \
  --clean \
  --name MonarchAgents \
  --windowed \
  --onedir \
  --osx-bundle-identifier "ai.monarchagents.desktop" \
  --paths "src" \
  --add-data "src/monarchagents/web/static:monarchagents/web/static" \
  --hidden-import "uvicorn.logging" \
  --hidden-import "uvicorn.loops.auto" \
  --hidden-import "uvicorn.protocols.http.auto" \
  --hidden-import "uvicorn.lifespan.on" \
  --hidden-import "webview" \
  scripts/desktop_entry.py

rm -f "dist/MonarchAgents-macos-${ARCH}.zip"
ditto -c -k --sequesterRsrc --keepParent "dist/MonarchAgents.app" "dist/MonarchAgents-macos-${ARCH}.zip"
rm -f MonarchAgents.spec
echo "Built dist/MonarchAgents.app and dist/MonarchAgents-macos-${ARCH}.zip"
