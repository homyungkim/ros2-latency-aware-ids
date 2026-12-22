# results

Table, figure, and section numbers below refer to the earlier version of the manuscript (release v1.1). Results of the native ROS 2 experiment are in `../ros2_testbed_v2/results/`.

Result files behind the tables and figures of the paper. `<ds>` is `edge` (Edge-IIoTset), `rosids` (ROSIDS23), or `rospace` (ROSPaCe).
All classification metrics use the leakage-controlled protocol: stratified 5-fold cross-validation repeated with 5 seeds (25 runs per model).
The Edge-IIoTset files come from protocol v13, in which the session identifiers `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, and `udp.stream` are removed before deduplication.

| File | Content | Paper |
|---|---|---|
| `<ds>_table_VIII.csv` | macro-F1, FAR, MCC, accuracy (mean and std over 25 runs) | Table VIII |
| `<ds>_E1_folds.csv`, `<ds>_E1_summary.csv` | per-fold and summary metrics of the tree models and the cascade | Table VIII |
| `<ds>_DL_folds.csv` | per-fold metrics of the deep learning baselines | Table VIII |
| `kuowu_edge.csv`, `kuowu_rosids.csv` | per-fold results (25 runs each) of the reimplemented Kuo & Wu two-stage ensemble (`notebooks/kuowu_baseline.ipynb`) | Table VIII |
| `<ds>_perclass.csv`, `<ds>_confusion.csv` | per-class F1 and confusion matrix of the cascade | Table IX |
| `<ds>_E2_leakage.csv` | leakage configurations L0–L3 | Table X |
| `<ds>_E3_ablation.csv` | ablation variants | Table XI |
| `latency_edge.csv`, `latency_rosids.csv` | batch-1 inference latency (p50/p99) in a container pinned to one CPU core (6 GiB limit; the 2 GiB budget is checked with the peak memory) | Table XII, Fig. 7 |
| `ram_throughput.csv` | peak RAM (Edge-IIoTset: each model in its own container, `latency/run_ram.ps1`), throughput (batch 64), and model size | Table XII |
| `expected_latency_summary.csv` | expected per-record cascade latency E[T] = t1 + r t2 | Section IV-C |
| `<ds>_E5_loao.csv` | leave-one-attack-out detection rates | Section VI-E |
| `testbed_C0_C3.json` | ROS 2 control-loop simulation, conditions C0–C3 | Table XIII, Fig. 8 |
| `testbed_summary.csv` | per-condition control metrics, IDS CPU, detection, false alarms, and Mann–Whitney p-values for the ROS 2 and ROS 1 testbeds | Tables XIII–XIV, Section VI-F |
| `ros1_testbed_summary.json` | ROS 1 (Noetic) testbed detection summary | Section VI-F |
| `<ds>_shap.csv` | mean absolute SHAP values of the Stage 1 detector | Fig. 9 |
| `<ds>_ksel.csv` | validation macro-F1 per candidate feature count k | Section IV-B |
| `<ds>_nemenyi.csv` | Nemenyi post hoc p-values (5 tree models, seeds as blocks) | Section VI-A |
| `stats_seed_blocks.csv` | Friedman tests with the five seeds as blocks (`scripts/stats_seed_blocks.py`) | Sections V-F, VI-A |
| `sensitivity/` | out-of-fold hard-negative selection and session-identifier checks (see `sensitivity/README.md`) | Section V-A, Limitations |
| `<ds>_tuning_trials_A_all_features.csv`, `<ds>_tuning_trials_B_kstar.csv` | Optuna trials of the two-stage hyperparameter search (seed 0) | Section V-B |

Cross-validation folds are not stored: they are regenerated deterministically from the fixed seeds in `notebooks/ids_experiments.ipynb`.
Trained models are distributed as a release asset (see the main README).
