# Paper analyses

Run entry points from the repository root as `python -m analysis.<module>`; `--help` describes each. Stored model runs remain in `climb/runs/`, `climb/rotmask/`, and `climb/r5runs/`; these are not scratch-code dependencies.

| Modules / artifacts | Paper evidence |
| --- | --- |
| `fig_spread` | Figure 1: spread target and two fixed-quantile validation examples |
| `fig_artefact`, `rot_masked`, `climb/rotmask/` | Center-artifact figure: pixel frequency and masked-label rotation comparison |
| `centre_bias_check`, `centre_bias_check.json` | Data-audit table: residual center bias at matched distance/fire density |
| `context_probe`, `context_probe.json`, `shift_probe` | Data-audit / Crop U-Net discussion: context-window gain and shift sensitivity |
| `crop25_read`, `crop25_read.json` | Appendix Crop U-Net versus full-tile U-Net, common validation windows |
| `cap_read`, `cap_read.json` | Training hyperparameter / negative-results tables: capacity and normalization sweep |
| `ft_read`, `ft_read.json`, `convert_mndws`, `mndws_overlap` | Negative-results table: leak-audited mNDWS pretraining and fine-tuning |
| `convert_ext`, `build_ext`, `ext_copies`, `r5_ext`, `climb/r5runs/` | Extra North American data: verbatim overlap audit and paired three-seed result |
| `dedup`, `tfrec` | Shared elevation-overlap index and TFRecord reader required by external-data analyses |
| `leak_gbm`, `leak_probe` | Reported fire-blind memorization diagnostic and same-location train/validation overlap |
| `decomp_stats` | Dataset persistence/new-spread decomposition used in the target definition |
| `sector_read`, `sector_read.json` | Negative-results table: crop-window sector-head AP and direction comparison |
| `stack_oof` | Negative-results table: stacking on region-day-blocked train out-of-fold predictions |

Native-64 training configurations used by these analyses are retained as descriptive `queues/train64_*.txt` files. Run them with `python -m scripts.run_train64_queue <queue> [workers]`. The final appendix queue is `queues/train64_final.txt`; it is not the headline R5 training queue. Historical all-pixel screening scores remain in `climb/results.tsv` because the paper hyperparameter table reads them.
