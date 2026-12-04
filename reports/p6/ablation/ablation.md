# Channel-group permutation ablation (val_confirm)

Five best-epoch seeds, probabilities averaged: R5 uses `ckpt.pt`/`best_model`, no flip TTA; cr25_A uses `model.pt`, hv TTA (not top-3 maps). 5 permutation reps, whole rasters swapped between tiles, scored against the unpermuted target. Correlated channels share credit: permuting one group leaves its information partly available through the others, so a small delta does not mean the model ignores that signal.

| group | channels | R5 ΔAP (sd) | R5 Δdir45 | R5 Δrecall20 | cr25_A ΔAP (sd) | cr25_A Δdir45 | cr25_A Δrecall20 |
|---|---|---|---|---|---|---|---|
| fire | [11] | -0.1315 (0.0017) | -0.045 | -0.155 | -0.1750 (0.0006) | -0.077 | -0.237 |
| terrain | [0] | -0.0136 (0.0064) | -0.012 | -0.011 | -0.0251 (0.0038) | -0.035 | -0.021 |
| vegetation | [2] | -0.0083 (0.0019) | +0.004 | -0.013 | -0.0234 (0.0043) | +0.002 | -0.015 |
| drought | [1, 9] | -0.0247 (0.0021) | -0.007 | -0.005 | -0.0365 (0.0032) | +0.001 | -0.011 |
| weather | [3, 4, 6, 7] | -0.0147 (0.0019) | -0.015 | +0.000 | -0.0302 (0.0055) | -0.011 | -0.010 |
| wind | [5, 8] | +0.0004 (0.0028) | -0.028 | -0.000 | -0.0152 (0.0020) | -0.002 | -0.011 |
| population | [10] | -0.0015 (0.0005) | -0.006 | -0.004 | -0.0051 (0.0001) | -0.010 | -0.005 |
| covariates | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] | -0.0795 (0.0073) | -0.009 | -0.026 | -0.0978 (0.0043) | -0.016 | -0.050 |

| model | frame | tiles | ref band AP | stored best-ensemble AP | dir within 45° | recall top 20% |
|---|---|---|---|---|---|---|
| R5 | F64 | 938 | 0.2536 | 0.2536 | 0.395 | 0.445 |
| cr25_A | W48 | 938 | 0.2520 | 0.2520 | 0.347 | 0.436 |
