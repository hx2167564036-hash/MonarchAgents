$ErrorActionPreference = "Stop"

# Build a standalone Windows MonarchAgents.exe using PyInstaller.
# Requires: uv sync --extra desktop

$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { ".venv\Scripts\python.exe" }

& $PythonBin -m PyInstaller `
  --noconfirm `
  --clean `
  --name MonarchAgents `
  --windowed `
  --icon "scripts\monarch.ico" `
  --version-file "scripts\version_info.txt" `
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

# Optional: build the Inno Setup installer when Inno Setup 6 is available.
$Version = (Select-String -Path "pyproject.toml" -Pattern '^version\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
$Iscc = (Get-Command "ISCC.exe" -ErrorAction SilentlyContinue).Source
if (-not $Iscc) {
    foreach ($Candidate in @("$env:ProgramFiles\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $Candidate) { $Iscc = $Candidate; break }
    }
}
if ($Iscc) {
    & $Iscc "/DAppVersion=$Version" "scripts\installer_windows.iss"
    Write-Host "Built dist\MonarchAgents-Setup-x64.exe (installer, version $Version)"
} else {
    Write-Host "Inno Setup 6 not found - skipped the installer. Install it from https://jrsoftware.org/isdl.php and re-run, or run ISCC.exe on scripts\installer_windows.iss manually."
}
