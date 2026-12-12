# Resumable training: trains + zero-day-tests each model, skipping models already done.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File run_training.ps1
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force runs | Out-Null
foreach ($m in "cz_resswin", "cz_resvit", "swin", "resnet", "cnn", "cz_rescvt", "cvt") {
    $run = "runs\${m}_contour"
    if (Test-Path "$run\zero_day.json") { Write-Host "[skip] $m already finished"; continue }
    if (-not (Test-Path "$run\prototypes.pt")) {
        Write-Host "[train] $m  (log: runs\train_$m.log)"
        & $py -u train.py --model $m *> "runs\train_$m.log"
    }
    Write-Host "[zero-day] $m"
    & $py -u zero_shot_eval.py --model $m *> "runs\zeroshot_$m.log"
    Get-Content "runs\zeroshot_$m.log"
}
Write-Host "All models done."
