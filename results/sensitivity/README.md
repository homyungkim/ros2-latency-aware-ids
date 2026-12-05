# Sensitivity analyses

| File | Content | Paper |
|---|---|---|
| `edge_sid_folds.csv`, `edge_sid_summary.csv`, `edge_sid_info.json` | Edge-IIoTset with the four session identifiers (`tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, `udp.stream`) removed before deduplication, run with the hyperparameters of protocol v12 (`notebooks/sensitivity/session_id_sensitivity.ipynb`). This check led to protocol v13, in which these fields are removed and the cascade is retuned; the paper reports v13. | Section V-A |
| `<ds>_E1_oof_folds.csv`, `<ds>_oof_paired.json` | Stage 2 hard negatives selected with in-sample versus out-of-fold Stage 1 scores, 5 seeds x 5 folds, same session (`notebooks/sensitivity/oof_sensitivity.ipynb`). ROSIDS23 and ROSPaCe are unchanged in v13. | Limitations |
| `edge_E1_oof_folds_v12.csv`, `edge_oof_paired_v12.json` | the same comparison for Edge-IIoTset under protocol v12 (superseded; the v13 comparison is the "OOF hard negatives" row of `../edge_E3_ablation.csv`) | — |
