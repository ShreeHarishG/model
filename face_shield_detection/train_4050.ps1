param(
    [int]$Epochs = 80,
    [int]$ImgSize = 640,
    [string]$Batch = "0.75",
    [string]$Model = "yolo11n.pt",
    [string]$Name = "yolo11n_face_shield_balanced_640",
    [int]$Workers = 2,
    [double]$Fraction = 1.0,
    [switch]$PrepareNegatives,
    [switch]$Resume,
    [switch]$TrainOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$LocalVenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$UniversalVenvPython = "W:\venv\Scripts\python.exe"

if (Test-Path $LocalVenvPython) {
    $Python = $LocalVenvPython
} elseif (Test-Path $UniversalVenvPython) {
    $Python = $UniversalVenvPython
} else {
    throw "CUDA Python environment not found at '$LocalVenvPython' or '$UniversalVenvPython'."
}

Write-Host "[Face Shield RTX 4050] Python: $Python"
& $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available!'; print('[CUDA OK]', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BalancedDir = Join-Path (Split-Path -Parent $ProjectRoot) "_datasets\face_shield_balanced"
if ($PrepareNegatives -or (-not (Test-Path $BalancedDir))) {
    Write-Host "[Face Shield RTX 4050] Building balanced positive + human-ROI negative dataset..."
    & $Python "scripts\prepare_negative_dataset.py" --device 0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Python "scripts\audit_dataset.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$TrainArgs = @(
    "scripts\train_yolo11.py",
    "--model", $Model,
    "--data", "data.yaml",
    "--epochs", $Epochs,
    "--imgsz", $ImgSize,
    "--batch", $Batch,
    "--workers", $Workers,
    "--fraction", $Fraction,
    "--name", $Name,
    "--device", "0"
)
if ($Resume) {
    $TrainArgs += "--resume"
}

& $Python @TrainArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $TrainOnly) {
    & $Python "scripts\evaluate_detector.py" --imgsz $ImgSize --device 0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python "scripts\export_onnx.py" --imgsz $ImgSize
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python "scripts\predict_sample.py" --imgsz $ImgSize --device 0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
