# Downloads and extracts the official Microsoft.ML.OnnxRuntime C++ SDK (via NuGet) into third_party/onnxruntime
param(
    [string]$Version = "1.23.2"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ThirdPartyDir = Join-Path $RepoRoot "third_party"
$TargetDir = Join-Path $ThirdPartyDir "onnxruntime"
$ExtractTemp = Join-Path $ThirdPartyDir "_ort_nupkg"
$NupkgZip = Join-Path $ThirdPartyDir "onnxruntime-$Version.zip"

if (Test-Path (Join-Path $TargetDir "include\onnxruntime_cxx_api.h")) {
    Write-Host "ONNX Runtime C++ SDK already present at $TargetDir"
    exit 0
}

# Query NuGet flatcontainer if requested version isn't matched; prefer matching Python ORT if installed
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    try {
        $PyOrtVer = & $VenvPython -c "import onnxruntime as ort; print(ort.__version__)" 2>$null
        if ($PyOrtVer) { $Version = $PyOrtVer.Trim() }
    } catch {}
}

$Idx = Invoke-RestMethod -Uri "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/index.json" -UseBasicParsing
if ($Idx.versions -notcontains $Version) {
    $Version = $Idx.versions[-1]
}

$Url = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$Version/microsoft.ml.onnxruntime.$Version.nupkg"
New-Item -ItemType Directory -Force -Path $ThirdPartyDir | Out-Null
Write-Host "Downloading Microsoft.ML.OnnxRuntime v$Version from $Url ..."
Invoke-WebRequest -Uri $Url -OutFile $NupkgZip -UseBasicParsing

if (Test-Path $ExtractTemp) { Remove-Item -Recurse -Force $ExtractTemp }
Expand-Archive -Path $NupkgZip -DestinationPath $ExtractTemp -Force

$IncludeSrc = Join-Path $ExtractTemp "build\native\include"
$NativeLibSrc = Join-Path $ExtractTemp "runtimes\win-x64\native"

New-Item -ItemType Directory -Force -Path (Join-Path $TargetDir "include") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $TargetDir "lib") | Out-Null

Copy-Item -Path (Join-Path $IncludeSrc "*") -Destination (Join-Path $TargetDir "include") -Recurse -Force
Copy-Item -Path (Join-Path $NativeLibSrc "*") -Destination (Join-Path $TargetDir "lib") -Recurse -Force

Remove-Item -Recurse -Force $ExtractTemp
Remove-Item -Force $NupkgZip

Write-Host "ONNX Runtime C++ SDK v$Version ready at $TargetDir"
