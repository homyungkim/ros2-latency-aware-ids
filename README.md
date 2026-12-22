# Lightweight Cascaded Intrusion Detection for ROS 2-Controlled Robotic Arms

Code accompanying the paper

> H. M. Kim and J. Jang, "Lightweight Cascaded Intrusion Detection for ROS 2-Controlled Robotic Arms: Evaluation on Public Datasets and a Simulated 500 Hz Control Loop," manuscript, 2026.

Department of AI Software, Kyungwoon University, Gumi, South Korea.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | `ids_experiments.ipynb` — leakage-controlled evaluation (protocol v13), cascade IDS, baselines, ablation, LOAO, SHAP, model export (run on Kaggle); `v13_runs/` — the two parts in which the Edge-IIoTset results were produced (tree models on CPU, deep learning on GPU); `kuowu_baseline.ipynb` — reimplemented Kuo & Wu baseline; `sensitivity/` — out-of-fold hard negatives and session-identifier checks |
| `scripts/data_prep/` | `rospace_sample.py` — class-stratified sample of ROSPaCe_reduced |
| `scripts/figures/` | figure scripts for the manuscript |
| `latency/` | batch-1 latency measurement in a container pinned to one CPU core (lab workstation) |
| `ros2_testbed/` | ROS 2 Jazzy + Gazebo Harmonic UR5e testbed (Docker Compose) |
| `ros2_testbed_v2/` | native ROS 2 experiment: windowed traffic features, code, online run logs, trained cascade, and additional checks on the public datasets |
| `ros1_testbed/` | ROS 1 Noetic + Gazebo Classic testbed and detection-delay analysis |
| `results/` | per-fold and summary results behind every table and figure (see `results/README.md`) |
| `data/` | empty — datasets are **not** redistributed; see below |

## Datasets (download from the original sources)

| Dataset | Source |
|---|---|
| Edge-IIoTset | https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot |
| ROSIDS23 | https://zenodo.org/records/10014434 (`ROSIDS23.csv`) |
| ROSPaCe (reduced) | https://springernature.figshare.com/articles/dataset/ROSPaCe_reduced/25594860 |

## Reproducing the results

1. ROSPaCe: `python scripts/data_prep/rospace_sample.py <extracted_folder> 600000`
2. Upload the data to Kaggle, import `notebooks/ids_experiments.ipynb`, set `DATASET` (`edge` / `rosids` / `rospace`), and run with a GPU. The Edge-IIoTset results of the paper were produced with the equivalent two-part run in `notebooks/v13_runs/`, and the Kuo & Wu baseline with `notebooks/kuowu_baseline.ipynb`.
3. Copy the exported `results/models/` folder to the workstation and run the latency scripts in `latency/` (`run_latency.ps1` for latency, `run_ram.ps1` for the peak memory of each model in its own container).
4. ROS 2 / ROS 1 testbeds: see `ros2_testbed/README.md` and `ros1_testbed/README.md`.

Protocol (v13): identifiers removed — for Edge-IIoTset also the session identifiers `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, and `udp.stream` — deduplication before splitting, stratified 5-fold × 5 seeds, SMOTE and scaling fitted on training folds only, hyperparameters tuned on seed-0 training folds and then fixed.

## Trained models

The trained cascade, Stage 1 detector, LightGBM/XGBoost baselines, and the FP32/INT8 1D-CNN for all three datasets are attached to release
[v1.1](https://github.com/homyungkim/ros2-latency-aware-ids/releases/tag/v1.1) as `ros2-latency-aware-ids-models-v1.1.zip` (about 31 MB).
Release v1.0 holds the earlier Edge-IIoTset models of protocol v12 (session identifiers retained), which the paper no longer uses.
The random forest baselines are omitted because of their size (up to 0.46 GB); rerun the notebook to regenerate them.

## Requirements

Python 3.10+, see `requirements.txt`.

## Citation

See `CITATION.cff`. The citation will be updated with the DOI after publication.

## License

Code: MIT (see `LICENSE`). The datasets keep their original licenses.

## Acknowledgment

Supported by the ANCHOR program through the Gyeongbuk ANCHOR Center, funded by the Ministry of Education (MOE) and Gyeongsangbuk-do, Republic of Korea (2026-ANCHOR-15-102).
