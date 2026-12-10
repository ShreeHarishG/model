param(
    [switch]$SetupOnly,
    [switch]$ForceSetup
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$LocalVenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$AltVenvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
$UniversalVenvPython = "W:\venv\Scripts\python.exe"

function Resolve-BootstrapPython {
    foreach ($cmd in @("python", "python3", "py")) {
        $found = Get-Command $cmd -ErrorAction SilentlyContinue
        if ($found) { return $cmd }
    }
    throw "Python 3.10+ not found on PATH."
}

$PythonExe = $null
if (Test-Path $LocalVenvPython) {
    $PythonExe = $LocalVenvPython
} elseif (Test-Path $AltVenvPython) {
    $PythonExe = $AltVenvPython
} elseif ((-not $ForceSetup) -and (Test-Path $UniversalVenvPython)) {
    $PythonExe = $UniversalVenvPython
} else {
    $SysPy = Resolve-BootstrapPython
    Write-Host "[setup] Creating virtual environment at $ProjectRoot\.venv ..."
    if ($SysPy -eq "py") { & py -3 -m venv (Join-Path $ProjectRoot ".venv") } else { & $SysPy -m venv (Join-Path $ProjectRoot ".venv") }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $PythonExe = $LocalVenvPython
    $ForceSetup = $true
}

if ($ForceSetup -or ($PythonExe -eq $LocalVenvPython -and -not (Test-Path (Join-Path $ProjectRoot ".venv\.hb_ready")))) {
    & $PythonExe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue) {
        & $PythonExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    }
    & $PythonExe -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    New-Item -ItemType File -Path (Join-Path $ProjectRoot ".venv\.hb_ready") -Force | Out-Null
}

$DesktopDir = Join-Path $ProjectRoot "desktop"
if (-not (Get-Command "npm" -ErrorAction SilentlyContinue)) { throw "Node.js / npm not found on PATH." }
if ($ForceSetup -or -not (Test-Path (Join-Path $DesktopDir "node_modules\electron"))) {
    Set-Location $DesktopDir
    npm install
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($SetupOnly) {
    Write-Host "[setup] Environment ready."
    exit 0
}

$env:HB_PYTHON = $PythonExe
Set-Location $DesktopDir
npm start
