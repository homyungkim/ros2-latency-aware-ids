# Fully nested evaluation (selection repeated inside each outer training fold) plus two short checks. About 3 to 5 h, resumable per fold.
#   powershell -ExecutionPolicy Bypass -File .\run_nested.ps1
Set-Location $PSScriptRoot
$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$src = "/proj/08_연구실PC실험/ros2_testbed_v2"
$w = "$PSScriptRoot\results\checks"; $log = "$w\logs"
New-Item -ItemType Directory -Force $log, "$w\hybrid" | Out-Null
$datasets = "edge","rosids","rospace"
foreach ($d in $datasets) { docker rm -f "nested_$d" 2>$null | Out-Null }

Write-Host "[1/4] build $(Get-Date -Format HH:mm)"
docker build -q -t ids-nested:latest checks\nested
if ($LASTEXITCODE -ne 0) { throw "docker build failed (internet connection needed)" }
$opt = "--rm","-e","IDS_ROOT=/proj","-e","PYTHONDONTWRITEBYTECODE=1","-v","${root}:/proj:ro","-v","${w}:/w","-w","/w","ids-nested:latest"

Write-Host "[2/4] combination of cascade and rate threshold $(Get-Date -Format HH:mm)"
docker run @opt python "$src/ids/hybrid.py" --data "$src/results/train.parquet" --online "$src/data/online" --out /w/hybrid
if ($LASTEXITCODE -ne 0) { throw "hybrid.py failed" }

Write-Host "[3/4] short test and feature check $(Get-Date -Format HH:mm)"
docker run @opt python "$src/checks/nested_full.py" edge test
if ($LASTEXITCODE -ne 0) { throw "nested_full.py test failed" }
docker run @opt python "$src/checks/nested_features_only.py" rospace

Write-Host "[4/4] nested evaluation, three datasets in parallel $(Get-Date -Format HH:mm)"
$threads = @{ edge = 2; rosids = 2; rospace = 3 }
foreach ($d in $datasets) {
  $n = $threads[$d]
  docker run -d --name "nested_$d" -e IDS_ROOT=/proj -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONWARNINGS=ignore -e "NJ=$n" -e "OMP_NUM_THREADS=$n" -v "${root}:/proj:ro" -v "${w}:/w" -w /w ids-nested:latest python "$src/checks/nested_full.py" $d | Out-Null
}
do {
  Start-Sleep 60
  $run = @(docker ps --filter "name=nested_" --format "{{.Names}}")
  $done = foreach ($d in $datasets) { $f = "$w\nested_full_$d.csv"; $k = 0; if (Test-Path $f) { $k = @(Import-Csv $f).Count }; "$d $k/5" }
  foreach ($d in $datasets) { cmd /c "docker logs nested_$d > `"$log\nested_$d.txt`" 2>&1" }
  Write-Host "$(Get-Date -Format HH:mm)  finished folds: $($done -join ', ')"
} while ($run.Count -gt 0)
foreach ($d in $datasets) { docker rm "nested_$d" 2>$null | Out-Null }
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
$bad = foreach ($d in $datasets) { $f = "$w\nested_full_$d.csv"; if (-not (Test-Path $f) -or @(Import-Csv $f).Count -lt 5) { $d } }
if ($bad) { Write-Host "NOT FINISHED: $($bad -join ', '). Run the same command again." -ForegroundColor Red } else { Write-Host "Done. All folds finished." -ForegroundColor Green }
