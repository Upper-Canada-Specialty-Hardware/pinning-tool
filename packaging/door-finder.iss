; Inno Setup script: the door finder's per-user Windows installer, no admin needed.
;
; Build the one-folder exe first (packaging\door_finder.spec), then, from the repository root:
;   iscc /DAppVersion=1.2.3 packaging\door-finder.iss
; which writes dist\DoorFinderSetup-1.2.3.exe. The release workflow passes the tag's version.
;
; It installs to %LOCALAPPDATA%\Programs\UCSH Door Finder with a Start menu entry and an
; uninstaller. Installing again replaces the installed copy in place. The installer carries no
; model file, and uninstalling leaves %LOCALAPPDATA%\UCSH\door-finder (the person's door.onnx,
; settings.json and log) where it is.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
; The same id on every version, so a new install replaces the old one.
AppId={{3B8E8F8B-077D-42E3-91AE-EF8F7A67EDFC}
AppName=Door Finder
AppVersion={#AppVersion}
AppPublisher=Upper Canada Specialty Hardware
AppPublisherURL=https://github.com/Upper-Canada-Specialty-Hardware/pinning-tool
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\UCSH Door Finder
DisableDirPage=yes
DisableProgramGroupPage=yes
UninstallDisplayName=Door Finder
UninstallDisplayIcon={app}\door-finder.exe
; A running finder holds its files open: close it so they can be replaced.
CloseApplications=force
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=DoorFinderSetup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[InstallDelete]
; The previous version's build, so nothing of it is left beside the new one.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\door-finder\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Door Finder"; Filename: "{app}\door-finder.exe"

[UninstallRun]
; Stop a running finder first, so its files can be removed.
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM door-finder.exe"; Flags: runhidden; RunOnceId: "StopDoorFinder"
