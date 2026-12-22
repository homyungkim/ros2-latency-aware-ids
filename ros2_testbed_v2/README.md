# Native ROS 2 detection experiment (v2)

Records ROS 2 (DDS/RTPS) traffic from a simulated UR5e at 500 Hz, trains the detectors on it, and tests them on separate recordings and in online runs. All attack traffic stays on an isolated Docker network without external access; do not run the attack scripts on any other network. A Korean guide is in `README_ko.md`.

## Run (Windows, Docker Desktop, PowerShell)
```
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Phase test    # about 10 min plus the first build
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Phase all     # about 5 h
```
An interrupted run continues with the same command. The phases `checks` and `extra` (public datasets) need the datasets from their original sources, the folder layout read in `checks/base.py` (`IDS_ROOT`), and an adapted path in `run_all.ps1`. `latency` also needs the trained public-dataset models from release v1.1.

## Contents
| Path | Content |
|---|---|
| `data_features/ros2_windows.parquet` | 21,831 labelled windows (one remote peer, 0.5 s, 28 features) from 57 runs; columns `tag`, `rep`, `profile`, `attack`, `level` identify the run |
| `results/ros2_summary.csv`, `ros2_folds.csv`, `ros2_perclass.csv` | offline tests: P1 unseen repetition, P2 unseen intensity, P3 unseen attack type |
| `results/hybrid_*.csv` | exploratory combination of the cascade with a packet-rate threshold (`ids/hybrid.py`), added after the main results were known |
| `results/online_runs.csv`, `online_summary.csv` | 40 online runs: detection, delay, false alarms, processor load, control timing |
| `results/online/` | per-run logs: every window decision (`*_alerts.csv`), detector and control summaries, `/joint_states` intervals (`intervals/*.csv.gz`) |
| `results/latency_e2e.csv` | preprocessing plus inference per record, one core |
| `results/latency_fair.csv` | cost of the cascade and of its Stage 2 model alone |
| `results/checks/` | public datasets: size-matched single model, tuning repeated inside each fold, random versus 5 min time-blocked folds |
| `results/checks/nested_full_*.csv` | fully nested selection: ranking, choice of k and both tuning stages repeated inside each outer training fold (`checks/nested_full.py`, `run_nested.ps1`) |
| `checks/edge_artifacts.py` | direct check of value spellings in the public Edge-IIoTset file |
| `results/ros2_cascade.joblib` | trained cascade (load with `ids/cascade_def.py` on the path; open only joblib files you trust) |
| `nodes/`, `ids/`, `docker/`, `checks/` | testbed nodes, detector and evaluation code |

To repeat the offline tests without Docker: `python ids/train_ros2.py --data data_features/ros2_windows.parquet --out out`

The raw packet captures (about 4.4 GB) are not included. In the online runs `C0` is no attack without detector, `C1` detector only, `C2` attack only, `C3` both; attack starts are in `*_start.txt`.
