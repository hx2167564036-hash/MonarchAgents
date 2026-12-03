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
  --icon "scripts/monarch.icns" \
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

# Stamp the real package version into the bundle (PyInstaller defaults to 0.0.0).
# PyInstaller's Info.plist has CFBundleShortVersionString but no CFBundleVersion,
# and PlistBuddy Set fails on a missing key — under `set -e` that would abort the
# script before the zip/DMG steps. Set when present, Add when missing.
APP_VERSION="$(grep -m1 '^version' pyproject.toml | sed -E 's/.*"([^"]+)".*/\1/')"
APP_PLIST="dist/MonarchAgents.app/Contents/Info.plist"
for KEY in CFBundleShortVersionString CFBundleVersion; do
  /usr/libexec/PlistBuddy -c "Set :$KEY $APP_VERSION" "$APP_PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Add :$KEY string $APP_VERSION" "$APP_PLIST"
done

rm -f "dist/MonarchAgents-macos-${ARCH}.zip"
ditto -c -k --sequesterRsrc --keepParent "dist/MonarchAgents.app" "dist/MonarchAgents-macos-${ARCH}.zip"

# Package a drag-to-install DMG (the .app plus an /Applications shortcut).
DMG_STAGE="build/dmg-staging"
rm -rf "$DMG_STAGE"
mkdir -p "$DMG_STAGE"
ditto "dist/MonarchAgents.app" "$DMG_STAGE/MonarchAgents.app"
ln -s /Applications "$DMG_STAGE/Applications"
rm -f "dist/MonarchAgents-macos-${ARCH}.dmg"
hdiutil create -volname "MonarchAgents" -srcfolder "$DMG_STAGE" -ov -format UDZO "dist/MonarchAgents-macos-${ARCH}.dmg"
rm -rf "$DMG_STAGE"

rm -f MonarchAgents.spec
echo "Built dist/MonarchAgents.app, dist/MonarchAgents-macos-${ARCH}.dmg and dist/MonarchAgents-macos-${ARCH}.zip"
