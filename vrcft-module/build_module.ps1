# Builds the Dream Air VRCFT module and installs it into VRCFaceTracking.
# Called by "Build App.bat". Writes progress to the console (redirected into build_log.txt).
param([string]$Root, [string]$Tools)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# 1. find VRCFaceTracking.Core.dll in the Steam libraries (or a copy the user put in vrcft-ref)
$ref = Join-Path $Tools "vrcft-ref"
$core = $null
$candidates = @()
$steam = (Get-ItemProperty -Path "HKCU:\Software\Valve\Steam" -ErrorAction SilentlyContinue).SteamPath
if (-not $steam) { $steam = "${env:ProgramFiles(x86)}\Steam" }
$libs = @($steam)
$vdf = Join-Path $steam "steamapps\libraryfolders.vdf"
if (Test-Path $vdf) {
    Select-String -Path $vdf -Pattern '"path"\s+"([^"]+)"' | ForEach-Object { $libs += $_.Matches[0].Groups[1].Value -replace '\\\\', '\' }
}
foreach ($l in $libs) { $candidates += Join-Path $l "steamapps\common\VRCFaceTracking" }
$candidates += "${env:ProgramFiles}\VRCFaceTracking", "${env:LOCALAPPDATA}\Programs\VRCFaceTracking", $ref
foreach ($c in $candidates) {
    if (Test-Path $c) {
        $f = Get-ChildItem -Path $c -Filter "VRCFaceTracking.Core.dll" -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($f) { $core = $f; break }
    }
}
if (-not $core) { Write-Output "MODULE: VRCFaceTracking.Core.dll not found. Is VRCFaceTracking installed through Steam?"; exit 2 }
Write-Output "MODULE: using $($core.FullName)"
New-Item -ItemType Directory -Force -Path $ref | Out-Null
foreach ($n in "VRCFaceTracking.Core.dll", "VRCFaceTracking.SDK.dll", "Microsoft.Extensions.Logging.Abstractions.dll") {
    $src = Join-Path $core.DirectoryName $n
    if ((Test-Path $src) -and ($core.DirectoryName -ne $ref)) { Copy-Item $src $ref -Force }
}

# 2. which .NET version VRCFT uses
$bytes = [System.IO.File]::ReadAllBytes((Join-Path $ref "VRCFaceTracking.Core.dll"))
$text = [System.Text.Encoding]::ASCII.GetString($bytes)
$m = [regex]::Match($text, "\.NETCoreApp,Version=v(\d+)\.(\d+)")
$major = if ($m.Success) { [int]$m.Groups[1].Value } else { 8 }
$tfm = "net$major.0"
if ($text -match "net\d+\.\d+-windows") { $tfm = "$tfm-windows" }
Write-Output "MODULE: VRCFT targets $tfm"

# 3. .NET SDK (kept in build-tools\dotnet)
$dotnetDir = Join-Path $Tools "dotnet"
$dotnet = Join-Path $dotnetDir "dotnet.exe"
$channel = if ($major -ge 8) { "$major.0" } else { "8.0" }
$haveSdk = $false
if (Test-Path $dotnet) { $haveSdk = (& $dotnet --list-sdks) -match "^$major\." -or ($major -lt 8 -and (& $dotnet --list-sdks)) }
if (-not $haveSdk) {
    Write-Output "MODULE: downloading .NET SDK $channel"
    $inst = Join-Path $Tools "dotnet-install.ps1"
    Invoke-WebRequest -Uri "https://dot.net/v1/dotnet-install.ps1" -OutFile $inst
    & powershell -NoProfile -ExecutionPolicy Bypass -File $inst -Channel $channel -InstallDir $dotnetDir -NoPath
}
if (-not (Test-Path $dotnet)) { Write-Output "MODULE: .NET SDK install failed"; exit 3 }
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:DOTNET_NOLOGO = "1"

# 4. build
$out = Join-Path $Tools "module-out"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
& $dotnet build (Join-Path $Root "vrcft-module\DreamAirModule.csproj") -c Release -o $out "-p:VRCFT_DIR=$ref" "-p:VRCFT_TFM=$tfm"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $out "DreamAirModule.dll"))) { Write-Output "MODULE: build failed"; exit 4 }

# 5. install into VRCFaceTracking as VRCFT installs registry modules: CustomLibs\<ModuleId>\ with the DLL and module.json
#    (earlier builds dropped the DLL loose into CustomLibs; that copy is removed so the module isn't loaded twice)
$moduleId = "5f1d2c7e-0d3a-4c1e-9a43-6e2b8d7a1f01"
$moduleJson = [ordered]@{
    ModuleId = $moduleId; LastUpdated = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss+00:00"); Version = "1.1.0"
    IsLocal = $true; Downloads = 0; Ratings = 0; Rating = 0.0
    AuthorName = "Venti FBT LLC"; ModuleName = "Dream Air Eye Tracking"
    ModuleDescription = "Personal Dream Air eye tracking: gaze, eyelids, wide, squint, pupils, eyebrows."
    UsageInstructions = "Run Dream Air Eye Tracking and start live tracking. Remove other eye tracking modules; only one module can supply eyes."
    DownloadUrl = ""; ModulePageUrl = "https://github.com/VentiFBT-LLC/Dream-Air-Face-Tracking-Model"
    DllFileName = "DreamAirModule.dll"; FileHash = $null
} | ConvertTo-Json
$utf8 = New-Object System.Text.UTF8Encoding($false)
$custom = Join-Path $env:APPDATA "VRCFaceTracking\CustomLibs"
$target = Join-Path $custom $moduleId
$installed = $true
try {
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    Copy-Item (Join-Path $out "DreamAirModule.dll") $target -Force
    [System.IO.File]::WriteAllText((Join-Path $target "module.json"), $moduleJson, $utf8)
    $loose = Join-Path $custom "DreamAirModule.dll"
    if (Test-Path $loose) { Remove-Item $loose -Force; Write-Output "MODULE: removed the old loose copy $loose" }
} catch { $installed = $false; Write-Output "MODULE: couldn't install into VRCFT (is VRCFaceTracking open?) $($_.Exception.Message)" }
$zipDir = Join-Path $Tools "module-zip"
if (Test-Path $zipDir) { Remove-Item $zipDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $zipDir | Out-Null
Copy-Item (Join-Path $out "DreamAirModule.dll") $zipDir
[System.IO.File]::WriteAllText((Join-Path $zipDir "module.json"), $moduleJson, $utf8)
$zip = Join-Path $Root "App\DreamAirVRCFTModule.zip"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "App") | Out-Null
Compress-Archive -Path (Join-Path $zipDir "*") -DestinationPath $zip -Force
if ($installed) { Write-Output "MODULE: installed into $target" }
Write-Output "MODULE: OK"
exit $(if ($installed) { 0 } else { 5 })
