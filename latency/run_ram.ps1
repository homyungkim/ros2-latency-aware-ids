# Peak memory and throughput per model, each in a fresh container (PowerShell). Run from this folder:
#   powershell -ExecutionPolicy Bypass -File .\run_ram.ps1 -Dataset edge -Folder edge_v13
# measure_latency.py reports the peak RSS of its process; when all models are timed in one process the value
# accumulates, so each model is measured here on its own (fewer timed calls; latency comes from run_latency.ps1).
param([string]$Dataset = "edge", [string]$Folder = "", [int]$N = 5000)
if ($Folder -eq "") { $Folder = $Dataset }
$Root = "D:\IIoT 원격 제어 NW IDS"
$Res  = Join-Path $Root "06_결과\$Folder"
docker build -t ids-latency .
foreach ($m in @("LightGBM", "Random_forest", "XGBoost", "cascade_pipeline")) {
  docker run --rm --cpus=1 --cpuset-cpus=2 --memory=6g --memory-swap=6g --network none `
    -v "${Res}:/work" ids-latency --models /work/models --dataset $Dataset --n $N --out /work --only $m
}
Write-Host "Results: $Res\latency_${Dataset}_<model>.csv"
