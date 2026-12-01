$ErrorActionPreference = "Stop"

# Build a standalone Windows MonarchAgents.exe using PyInstaller.
# Requires: uv sync --extra desktop

$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { ".venv\Scripts\python.exe" }

& $PythonBin -m PyInstaller `
  --noconfirm `
  --clean `
  --name MonarchAgents `
  --windowed `
  --onefile `
  --paths "src" `
  --add-data "src\monarchagents\web\static;monarchagents\web\static" `
  --hidden-import "uvicorn.logging" `
  --hidden-import "uvicorn.loops.auto" `
  --hidden-import "uvicorn.protocols.http.auto" `
  --hidden-import "uvicorn.lifespan.on" `
  --hidden-import "webview" `
  scripts\desktop_entry.py

if (Test-Path "dist\MonarchAgents-windows-x64.zip") {
  Remove-Item "dist\MonarchAgents-windows-x64.zip" -Force
}
Compress-Archive -Path "dist\MonarchAgents.exe" -DestinationPath "dist\MonarchAgents-windows-x64.zip"
Remove-Item -ErrorAction SilentlyContinue "MonarchAgents.spec"
Write-Host "Built dist\MonarchAgents.exe and dist\MonarchAgents-windows-x64.zip"
