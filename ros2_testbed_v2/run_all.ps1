# ROS 2 detection experiment. Open PowerShell in this folder:
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Phase test      (about 10 min + first build)
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Phase all       (about 5 h, resumable)
# Finished runs are skipped, so the same command continues after an interruption.
param([ValidateSet("test","smoke","collect","train","online","latency","checks","extra","all")][string]$Phase = "test")
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force data\train, data\online, data\test, data\smoke, results\smoke, results | Out-Null
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
$attacks = "udpflood","synflood","subflood","pubinject","discflood"

function Start-Cell([string]$Prof) {
  docker compose down 2>$null | Out-Null
  docker compose up -d sim teleop peer attacker ids
  Start-Sleep 40
  if ($Prof -ne "plain") { docker compose exec -d peer /opt/testbed/entrypoint.sh python3 /opt/testbed/peers.py $Prof 1 }
}
function Save-Meta($Dir, $Tag, $Cond, $Rep, $Prof, $Atk, $Level) {
  $j = @{ tag=$Tag; cond=$Cond; rep=$Rep; profile=$Prof; attack=$Atk; level=$Level } | ConvertTo-Json
  [IO.File]::WriteAllText("$PSScriptRoot\data\$Dir\${Tag}_meta.json", $j)
}
function Collect-Run($Dir, $Rep, $Prof, $Atk, $Level, [int]$Sec) {
  $tag = "r${Rep}_${Prof}_${Atk}_${Level}"
  if (Test-Path "data\$Dir\${tag}_meta.json") { return }
  Write-Host "=== collect $tag $(Get-Date -Format HH:mm:ss)"
  Start-Cell $Prof
  docker compose exec -d teleop /opt/testbed/entrypoint.sh python3 /opt/testbed/recorder.py --cond rec --run 0 --duration $Sec --warmup 1 --out /tmp
  docker compose exec -d ids timeout -s INT $Sec tcpdump -i eth0 -s 200 -B 65536 -Z root -w "/data/$Dir/${tag}.pcap"
  if ($Atk -ne "none") { Start-Sleep 20; docker compose exec -d attacker /opt/testbed/attack.sh $Atk $Level ($Sec - 25) "$Dir/$tag"; Start-Sleep ($Sec - 15) }
  else { Start-Sleep ($Sec + 5) }
  docker compose down 2>$null | Out-Null
  if ((Test-Path "data\$Dir\$tag.pcap") -and ($Atk -eq "none" -or (Test-Path "data\$Dir\${tag}_attack_start.txt"))) { Save-Meta $Dir $tag "train" $Rep $Prof $Atk $Level }
  else { Write-Host "FAILED $tag (will be repeated next time)" -ForegroundColor Red }
}
function Online-Run($Dir, $Cond, $Rep, $Atk, [int]$Sec, [string]$Model = "/results/ros2_cascade.joblib") {
  $tag = "${Cond}_${Atk}_o${Rep}"
  if (Test-Path "data\$Dir\${tag}_meta.json") { return }
  Write-Host "=== online $tag $(Get-Date -Format HH:mm:ss)"
  Start-Cell "monitor"
  if ($Cond -in "C1","C3") { docker compose exec -d ids python /app/ids_online.py --model $Model --tag $tag --seconds ($Sec + 25) --out "/data/$Dir" }
  if ($Atk -ne "none") { docker compose exec -d attacker bash -c "sleep 15; /opt/testbed/attack.sh $Atk mid $($Sec + 5) $Dir/$tag" }
  docker compose exec teleop /opt/testbed/entrypoint.sh python3 /opt/testbed/recorder.py --cond "$Cond-$Atk" --run $Rep --duration $Sec --warmup 20 --out "/data/$Dir"
  Start-Sleep 12
  docker compose down 2>$null | Out-Null
  $ok = Test-Path "data\$Dir\$Cond-${Atk}_run${Rep}_summary.json"
  if ($Cond -in "C1","C3") { $ok = $ok -and (Test-Path "data\$Dir\${tag}_ids.json") }
  if ($ok) { Save-Meta $Dir $tag $Cond $Rep "monitor" $Atk "mid" } else { Write-Host "FAILED $tag" -ForegroundColor Red }
}
function Train($Dir) {
  docker compose run --rm --no-deps train python build_dataset.py "/data/$Dir" "/results/${Dir}.parquet"
  docker compose run --rm --no-deps train python train_ros2.py --data "/results/${Dir}.parquet" --out /results
}

docker compose --profile train build
if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
Start-Transcript -Append "results\log_$Phase.txt" | Out-Null
if ($Phase -eq "test") {
  Collect-Run "test" 1 "monitor" "none" "none" 40
  Collect-Run "test" 1 "plain" "udpflood" "mid" 45
  Collect-Run "test" 1 "plain" "discflood" "mid" 45
  docker compose run --rm --no-deps train python build_dataset.py /data/test /results/test.parquet
  Get-ChildItem data\test | Format-Table Name, Length
}
if ($Phase -eq "smoke") {
  $ErrorActionPreference = "Continue"
  Collect-Run "test" 1 "plain" "synflood" "high" 45
  Collect-Run "test" 1 "plain" "subflood" "high" 45
  Collect-Run "test" 1 "supervisor" "pubinject" "mid" 45
  Collect-Run "test" 1 "latejoin" "none" "none" 45
  Get-ChildItem data\test\*_attack.log | ForEach-Object { if ($_.Length -gt 0) { Write-Host "--- $($_.Name)"; Get-Content $_ -Tail 5 } }
  docker compose run --rm --no-deps train python build_dataset.py /data/test /results/smoke/data.parquet
  docker compose run --rm --no-deps train python train_ros2.py --data /results/smoke/data.parquet --out /results/smoke --smoke
  Online-Run "smoke" "C1" 1 "none" 30 "/results/smoke/ros2_cascade.joblib"
  Online-Run "smoke" "C3" 1 "udpflood" 30 "/results/smoke/ros2_cascade.joblib"
  docker compose run --rm --no-deps train python analyze_online.py /data/smoke /results/smoke
  $m = (Resolve-Path "$PSScriptRoot\..\..\06_결과").Path
  docker run --rm --cpuset-cpus 0 --memory 6g -e LAT_N=2000 -v "${m}:/models:ro" -v "$PSScriptRoot\results\smoke:/results" ids-runtime-v2:latest python latency_e2e.py
}
if ($Phase -in "collect","all") {
  foreach ($r in 1..3) {
    foreach ($p in "plain","monitor","supervisor","latejoin") { Collect-Run "train" $r $p "none" "none" 90 }
    $i = $r
    foreach ($a in $attacks) { foreach ($l in "low","mid","high") {
      $p = @("plain","monitor","supervisor","latejoin")[$i % 4]; $i++
      Collect-Run "train" $r $p $a $l 90 } }
  }
}
if ($Phase -in "train","all") {
  if (Test-Path "results\ros2_cascade.joblib") { Remove-Item "results\ros2_cascade.joblib" }
  Train "train"
}
if ($Phase -in "online","all") {
  if (-not (Test-Path "results\ros2_cascade.joblib")) { throw "no trained model: run -Phase train first" }
  foreach ($k in 1..5) {
    Online-Run "online" "C0" $k "none" 120
    Online-Run "online" "C1" $k "none" 120
    Online-Run "online" "C2" $k "udpflood" 120
    foreach ($a in $attacks) { Online-Run "online" "C3" $k $a 120 }
  }
  docker compose run --rm --no-deps train python analyze_online.py /data/online /results
}
if ($Phase -in "latency","all") {
  docker compose down 2>$null | Out-Null
  $m = (Resolve-Path "$PSScriptRoot\..\..\06_결과").Path
  docker run --rm --cpuset-cpus 0 --memory 6g -v "${m}:/models:ro" -v "$PSScriptRoot\results:/results" ids-runtime-v2:latest python latency_e2e.py
  docker run --rm --cpuset-cpus 0 --memory 6g -v "$PSScriptRoot\results:/results" ids-runtime-v2:latest python latency_fair.py
}
if ($Phase -in "checks","extra","all") {
  # reproduces the size-matched, nested-tuning and time-blocked comparisons on the public datasets (about 2 h)
  New-Item -ItemType Directory -Force results\checks | Out-Null
  $root = (Resolve-Path "$PSScriptRoot\..\..").Path
  $src = "/proj/08_연구실PC실험/ros2_testbed_v2/checks"
  # extra (about 1 h): nested checks with saved results and the size-matched model for ROSPaCe
  $jobs = if ($Phase -eq "extra") { "nest.py edge","nest.py rosids","nest.py rospace","fair.py rospace 5" } else { "mkb.py","fair.py edge 5","fair.py rosids 5","nest.py edge","nest.py rosids","blk_full.py rosids","blk_full.py rospace","blk_cls.py rosids","blk_cls.py rospace" }
  foreach ($job in $jobs) {
    Write-Host "=== checks $job $(Get-Date -Format HH:mm:ss)"
    docker run --rm -e IDS_ROOT=/proj -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -v "${root}:/proj:ro" -v "$PSScriptRoot\results\checks:/w" -w /w ids-runtime-v2:latest sh -c "python '$src'/$job"
  }
}
Stop-Transcript | Out-Null
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
Write-Host "Done. Results are in .\results"
