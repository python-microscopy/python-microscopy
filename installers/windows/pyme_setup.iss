; PYME Windows Installer — produced by InnoSetup on windows-latest.
;
; This installer does NOT ship a pre-built environment. A uv venv records the
; absolute path of its interpreter (venv\pyvenv.cfg "home="), so a venv built in
; CI would point at the CI runner's profile. Instead, the installer carries the
; hash-locked install-python-microscopy.bat (built by build-install-python-microscopy.sh)
; and runs it on the target machine. This needs internet access at install time,
; and gives exactly the same pinned package set as the Linux/macOS installer.
;
; The uv-managed Python lives in the installing user's profile, so this is a
; per-user install only.
;
; Typical CI invocation (after running build-install-python-microscopy.sh):
;   ISCC.exe /DInstallScript=C:\path\to\install-python-microscopy.bat /DAppVersion=<version> pyme_setup.iss

#ifndef InstallScript
  #define InstallScript "..\install-python-microscopy.bat"
#endif
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

#define AppName      "PYME"
#define AppPublisher "Baddeley Lab, University of Auckland"
; Icons ship with the package, so they exist once the install script has run.
; pymeLogo.png has no .ico equivalent — pmanal.ico is used in its place.
#define IconsDir     "{app}\venv\Lib\site-packages\PYME\resources\icons"

[Setup]
; AppId uniquely identifies this application for upgrades and uninstall — do not change.
AppId={{8F3A2E1D-6B4C-4D9F-A7E2-3C1B5F8A2D6E}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={%USERPROFILE}\PYME
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputBaseFilename=PYME-{#AppVersion}-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
; Avoid prompting to close running apps — PYME processes are independent.
CloseApplications=no
#if Ver >= EncodeVer(6, 7, 0)
; Inno 6.7+ enables Windows' RedirectionGuard by default, and the child processes
; we launch inherit it. That blocks uv from traversing the junctions it creates in
; its managed-Python directory ("untrusted mount point", os error 448). The guard
; protects elevated installers; this one never elevates.
RedirectionGuard=no
#endif

[Files]
; Extracted to a temp folder and run from CurStepChanged below.
Source: "{#InstallScript}"; DestDir: "{tmp}"; DestName: "install-python-microscopy.bat"; Flags: deleteafterinstall

[Icons]
Name: "{group}\PYMEAcquire";      Filename: "{app}\venv\Scripts\PYMEAcquire.exe";      WorkingDir: "{app}"; IconFilename: "{#IconsDir}\pmacquire.ico"
Name: "{group}\PYMEImage";        Filename: "{app}\venv\Scripts\PYMEImage.exe";        WorkingDir: "{app}"; IconFilename: "{#IconsDir}\pmanal.ico"
Name: "{group}\PYMEVis";          Filename: "{app}\venv\Scripts\PYMEVis.exe";          WorkingDir: "{app}"; IconFilename: "{#IconsDir}\pmvis.ico"
Name: "{group}\PYMEClusterOfOne"; Filename: "{app}\venv\Scripts\PYMEClusterOfOne.exe"; WorkingDir: "{app}"; IconFilename: "{#IconsDir}\pmanal.ico"
Name: "{group}\PYME Console";     Filename: "{cmd}"; Parameters: "/k ""{app}\venv\Scripts\activate.bat"""; WorkingDir: "{%USERPROFILE}"; IconFilename: "{#IconsDir}\pmanal.ico"
Name: "{group}\Uninstall PYME";   Filename: "{uninstallexe}"

[UninstallDelete]
; Everything created by install-python-microscopy.bat. The shared uv-managed
; Python in the user's profile is left in place.
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\bin"
Type: files;          Name: "{app}\*.cmd"
Type: files;          Name: "{app}\install.log"
Type: dirifempty;     Name: "{app}"

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  LogFile, Params: String;
begin
  if CurStep <> ssPostInstall then
    Exit;

  LogFile := ExpandConstant('{app}\install.log');
  // cmd /C strips the outer pair of quotes, leaving the inner quoting intact.
  // 'call' is needed for cmd /C to return the batch file's exit /b code reliably.
  Params := '/C "call "' + ExpandConstant('{tmp}\install-python-microscopy.bat') + '"' +
            ' --dest "' + ExpandConstant('{app}') + '" --yes' +
            ' > "' + LogFile + '" 2>&1"';

  WizardForm.StatusLabel.Caption :=
    'Installing Python and PYME packages (requires internet access; this can take several minutes)...';
  WizardForm.ProgressGauge.Style := npbstMarquee;
  try
    if not Exec(ExpandConstant('{cmd}'), Params, ExpandConstant('{app}'),
                SW_HIDE, ewWaitUntilTerminated, ResultCode) then
      ResultCode := -1;
  finally
    WizardForm.ProgressGauge.Style := npbstNormal;
  end;

  if ResultCode <> 0 then
    SuppressibleMsgBox(
      'PYME could not finish installing its Python environment (exit code ' +
      IntToStr(ResultCode) + ').' + #13#10#13#10 +
      'Details are in:' + #13#10 + LogFile + #13#10#13#10 +
      'Check your internet connection and run this installer again.',
      mbError, MB_OK, IDOK);
end;
