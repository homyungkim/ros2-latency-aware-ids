# results

Result files behind the tables and figures of the paper. `<ds>` is `edge` (Edge-IIoTset), `rosids` (ROSIDS23), or `rospace` (ROSPaCe).
All classification metrics use the leakage-free protocol: stratified 5-fold cross-validation repeated with 5 seeds (25 runs per model).

| File | Content | Paper |
|---|---|---|
| `<ds>_table_VIII.csv` | macro-F1, FAR, MCC, accuracy (mean and std over 25 runs) | Table VIII |
| `<ds>_E1_folds.csv`, `<ds>_E1_summary.csv` | per-fold and summary metrics of the tree models and the cascade | Table VIII |
| `<ds>_DL_folds.csv` | per-fold metrics of the deep learning baselines | Table VIII |
| `kuowu_edge.csv`, `kuowu_rosids.csv` | per-fold results of the reproduced Kuo & Wu two-stage ensemble | Table VIII |
| `<ds>_perclass.csv`, `<ds>_confusion.csv` | per-class F1 and confusion matrix of the cascade | Table IX |
| `<ds>_E2_leakage.csv` | leakage configurations L0–L3 | Table X |
| `<ds>_E3_ablation.csv` | ablation variants | Table XI |
| `latency_edge.csv`, `latency_rosids.csv` | batch-1 inference latency (p50/p99) in the 1-core / 2 GB container | Table XII, Fig. 7 |
| `ram_throughput.csv` | peak RAM, throughput (batch 64), and model size | Table XII |
| `expected_latency_summary.csv` | expected per-record cascade latency E[T] = t1 + r t2 | Section IV-C |
| `<ds>_E5_loao.csv` | leave-one-attack-out detection rates | Section VI-E |
| `testbed_C0_C3.json` | ROS 2 control-loop simulation, conditions C0–C3 | Table XIII, Fig. 8 |
| `ros1_testbed_summary.json` | ROS 1 (Noetic) testbed detection summary | Section VI-F |
| `<ds>_shap.csv` | mean absolute SHAP values of the Stage 1 detector | Fig. 9 |
| `<ds>_ksel.csv` | validation macro-F1 per candidate feature count k | Section IV-B |
| `<ds>_nemenyi.csv` | Nemenyi post hoc p-values after the Friedman test | Section VI-A |
| `<ds>_tuning_trials_A_all_features.csv`, `<ds>_tuning_trials_B_kstar.csv` | Optuna trials of the two-stage hyperparameter search (seed 0) | Section V-B |

Cross-validation folds are not stored: they are regenerated deterministically from the fixed seeds in `notebooks/ids_experiments.ipynb`.
Trained models are distributed as a release asset (see the main README).
