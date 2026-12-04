# Gradient saliency (val_confirm)

Five best-epoch nets (R5 `ckpt.pt`/`best_model`, cr25_A `model.pt`), single un-flipped view. Saliency = |d objective / d q| times the physical-channel sd, objective = sum of logits over the target cells. R5 uses raw fire; cr25_A uses a straight-through fire threshold. Gradients see local input sensitivity only: the full-tile model also reads absolute position through zero padding (shift probe), which no input gradient shows.

| group | R5 | cr25_A |
|---|---|---|
| fire | 0.121 | 0.104 |
| terrain | 0.123 | 0.111 |
| vegetation | 0.114 | 0.103 |
| drought | 0.164 | 0.187 |
| weather | 0.261 | 0.283 |
| wind | 0.096 | 0.112 |
| population | 0.121 | 0.099 |

| channel | R5 | cr25_A |
|---|---|---|
| elevation | 0.123 | 0.111 |
| pdsi | 0.062 | 0.078 |
| NDVI | 0.114 | 0.103 |
| pr | 0.028 | 0.033 |
| sph | 0.091 | 0.077 |
| tmmn | 0.072 | 0.083 |
| tmmx | 0.071 | 0.090 |
| erc | 0.103 | 0.110 |
| population | 0.121 | 0.099 |
| u | 0.043 | 0.067 |
| v | 0.053 | 0.045 |
| PrevFireMask | 0.121 | 0.104 |
