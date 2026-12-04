# Conn 2x2 (val_confirm, variant centre, band AP)

Val labels: 25,662 of 102,594 positives set to -1 (spotting), 1022 tiles touched.
Band base rate: orig 0.0771 (20813/269828), conn 0.0727 (19525/268540). Compare AP only within one label set.

| row | oo | co | oc | cc | model on orig (co-oo) | model on conn (cc-oc) | label, orig model (oc-oo) | label, conn model (cc-co) |
|---|---|---|---|---|---|---|---|---|
| R3 | 0.1801 | 0.1790 | 0.1834 | 0.1818 | -0.0011 | -0.0015 | +0.0033 | +0.0029 |
| R4 | 0.2126 | 0.2118 | 0.2152 | 0.2142 | -0.0008 | -0.0010 | +0.0026 | +0.0024 |
| R5 | 0.2415 | 0.2395 | 0.2406 | 0.2406 | -0.0020 | +0.0000 | -0.0009 | +0.0011 |
| R5 ens | 0.2536 | 0.2533 | 0.2531 | 0.2550 | -0.0003 | +0.0019 | -0.0005 | +0.0016 |
| R5s | 0.2532 | 0.2562 | 0.2514 | 0.2575 | +0.0029 | +0.0061 | -0.0019 | +0.0013 |
| R5s ens | 0.2596 | 0.2629 | 0.2579 | 0.2645 | +0.0033 | +0.0066 | -0.0017 | +0.0016 |
| R6 | 0.2355 | 0.2324 | 0.2361 | 0.2335 | -0.0031 | -0.0026 | +0.0006 | +0.0010 |
| R6 ens | 0.2440 | 0.2414 | 0.2450 | 0.2429 | -0.0026 | -0.0021 | +0.0010 | +0.0015 |
| R7 | 0.2334 | 0.2352 | 0.2350 | 0.2389 | +0.0017 | +0.0039 | +0.0015 | +0.0037 |
| R7 ens | 0.2438 | 0.2441 | 0.2459 | 0.2484 | +0.0003 | +0.0024 | +0.0021 | +0.0043 |
| R7b | 0.2343 | 0.2296 | 0.2335 | 0.2302 | -0.0047 | -0.0033 | -0.0007 | +0.0006 |
| R7b ens | 0.2428 | 0.2383 | 0.2422 | 0.2394 | -0.0045 | -0.0029 | -0.0005 | +0.0010 |
| R11 | 0.2452 | 0.2361 | 0.2432 | 0.2365 | -0.0091 | -0.0068 | -0.0020 | +0.0004 |
| R11 ens | 0.2542 | 0.2474 | 0.2523 | 0.2483 | -0.0068 | -0.0040 | -0.0019 | +0.0009 |

| contrast | delta | 95% CI | p | seeds > 0 | reading |
|---|---|---|---|---|---|
| orig:centre:conn/R5-orig/R5 | -0.0020 | [-0.0098, +0.0046] | 0.577 | 1/5 | no effect |
| orig:centre:conn/R6-orig/R6 | -0.0031 | [-0.0078, +0.0006] | 0.096 | 2/5 | no effect |
| orig:centre:conn/R7-orig/R7 | +0.0017 | [-0.0119, +0.0111] | 0.788 | 2/5 | no effect |
| orig:centre:conn/R7b-orig/R7b | -0.0047 | [-0.0096, +0.0003] | 0.070 | 1/5 | no effect |
| orig:centre:conn/R11-orig/R11 | -0.0091 | [-0.0215, +0.0007] | 0.073 | 0/3 | no effect |
| orig:centre:conn/R5s-orig/R5s | +0.0029 | [-0.0104, +0.0163] | 0.723 | 2/2 | no effect |
| conn:centre:conn/R5-orig/R5 | +0.0000 | [-0.0077, +0.0063] | 0.984 | 2/5 | no effect |
| conn:centre:conn/R6-orig/R6 | -0.0026 | [-0.0074, +0.0011] | 0.149 | 2/5 | no effect |
| conn:centre:conn/R7-orig/R7 | +0.0039 | [-0.0078, +0.0124] | 0.485 | 3/5 | no effect |
| conn:centre:conn/R7b-orig/R7b | -0.0033 | [-0.0081, +0.0014] | 0.171 | 1/5 | no effect |
| conn:centre:conn/R11-orig/R11 | -0.0067 | [-0.0192, +0.0034] | 0.242 | 1/3 | no effect |
| conn:centre:conn/R5s-orig/R5s | +0.0061 | [-0.0080, +0.0211] | 0.427 | 2/2 | no effect |
| conn:centre:R6-R5 | -0.0071 | [-0.0219, +0.0015] | 0.113 | 1/5 | no effect |
| conn:centre:R7-R6 | +0.0054 | [-0.0093, +0.0166] | 0.480 | 4/5 | no effect |
| conn:centre:R7-R7b | +0.0087 | [-0.0033, +0.0174] | 0.170 | 4/5 | no effect |
| conn:centre:R5s-R5 | +0.0190 | [-0.0010, +0.0359] | 0.061 | 2/2 | no effect |
| conn:centre:R11-R5 | -0.0070 | [-0.0242, +0.0075] | 0.372 | 0/3 | no effect |

Rule: no effect when the 95% CI contains 0 or |delta| < 0.008; otherwise helps (delta > 0) or hurts (delta < 0).
R5 model effect: on original labels no effect, on conn labels no effect.
