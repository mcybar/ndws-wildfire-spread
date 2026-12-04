| split | tiles | prev fire px | next fire px | fire % known | uncertain % | growing | shrinking | crop45 lost % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 14979 | 503555 | 658270 | 1.0987 | 2.3485 | 8701 | 5586 | 13.7577 |
| val | 1877 | 73827 | 102594 | 1.3678 | 2.4428 | 1085 | 720 | 14.3644 |
| test | 1689 | 65135 | sealed | sealed | sealed | sealed | sealed | sealed |

Growth compares only pixels observed in both masks. Test labels remain sealed.
Crop loss counts original fire pixel centres after wind alignment, inside a centred 45-pixel square.
Centre-prior heat maps show fire fraction among observed pixels at each original-frame location.

Conversion frame: train: row0=north (flipped from HF mirror, D-015); val: row0=north (flipped from HF mirror, D-015); test: row0=north (flipped from HF mirror, D-015).
