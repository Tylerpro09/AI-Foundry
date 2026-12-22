[Setup]
AppId=AI-Foundry
AppName=AI Foundry
AppVersion=0.1.0
DefaultDirName={localappdata}\AI Foundry
DefaultGroupName=AI Foundry
PrivilegesRequired=lowest
OutputDir=dist
OutputBaseFilename=AI-Foundry-Setup
Compression=lzma2
SolidCompression=yes
[Files]
Source: "studio.py"; DestDir: "{app}"
Source: "trainer_v2.py"; DestDir: "{app}"
Source: "config.py"; DestDir: "{app}"
Source: "model.py"; DestDir: "{app}"
Source: "requirements.txt"; DestDir: "{app}"
Source: "Install-Studio.cmd"; DestDir: "{app}"
Source: "Start-Studio.cmd"; DestDir: "{app}"
[Icons]
Name: "{group}\AI Foundry"; Filename: "{app}\Start-Studio.cmd"
[Run]
Filename: "{cmd}"; Parameters: "/c ""{app}\Install-Studio.cmd"""; WorkingDir: "{app}"; Flags: waituntilterminated
