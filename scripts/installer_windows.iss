; Inno Setup script for the MonarchAgents Windows installer.
; Manual build:  ISCC.exe /DAppVersion=0.1.6 scripts\installer_windows.iss
; scripts\build_windows.ps1 runs this automatically when Inno Setup 6 is installed.

#ifndef AppVersion
  #define AppVersion "0.1.6"
#endif

[Setup]
AppId={{8F3A2C1E-5B7D-4E90-A4C6-1D2B3E4F5A60}
AppName=MonarchAgents
AppVersion={#AppVersion}
AppPublisher=Hux Chen
AppPublisherURL=https://github.com/hx2167564036-hash/MonarchAgents
AppSupportURL=https://github.com/hx2167564036-hash/MonarchAgents/issues
DefaultDirName={autopf}\MonarchAgents
DefaultGroupName=MonarchAgents
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=MonarchAgents-Setup-x64
Compression=lzma2
SolidCompression=yes
WizardStyle=classic
DisableWelcomePage=no
WizardImageFile=wizard-image.bmp
WizardSmallImageFile=wizard-small.bmp
SetupIconFile=monarch.ico
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayName=MonarchAgents
; User data in %LOCALAPPDATA%\MonarchAgents is intentionally kept on uninstall.

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "..\dist\MonarchAgents.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\MonarchAgents"; Filename: "{app}\MonarchAgents.exe"
Name: "{autodesktop}\MonarchAgents"; Filename: "{app}\MonarchAgents.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MonarchAgents.exe"; Description: "Launch MonarchAgents"; Flags: nowait postinstall skipifsilent
