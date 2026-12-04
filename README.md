# Where does a wildfire advance tomorrow?

CS230 Fall 2026 · Ming Yue Wu. We predict next-day spread of existing fires on
Next Day Wildfire Spread (NDWS; Huot et al., 2022). A five-seed U-Net improves on
the reproduced NDWS ConvAE; aligning tiles with daily wind does not beat placebo rotation.

## Results

NDWS **test** results, matching the paper benchmark table:

| Model | full64 | crop32 (five random draws) | Huot published |
|---|---:|---:|---:|
| Persistence (R1) | 0.1155 | 0.1379 | 0.115 |
| Logistic regression, 3×3 (R3) | 0.1919 | 0.2182 | 0.198 |
| NDWS ConvAE, reproduced (R4) | 0.2752 | 0.2990 | 0.284 |
| **U-Net, five seeds (R5)** | **0.3719** | **0.4364** | — |

This table uses **Keras-style interpolated PR-AUC with 200 thresholds**, matching
Huot et al.'s `tf.keras.metrics.AUC(curve='PR')`, not sklearn average precision.
The reproduction comparison in the paper is our ConvAE **full64 0.2752 versus
published 0.284**; our crop32 result is 0.2990. Band/spread metrics elsewhere use
**sklearn average precision**, pooling labeled pixels in the 5 km band and masking
the center 5×5. The two metrics and evaluation regions are not interchangeable.

## Install and data

Python **3.12**; tested on **macOS arm64 / Apple M-series MPS**. `src.utils.get_device`
selects CUDA → MPS → CPU (override with `NDWS_DEVICE`). CUDA enables mixed precision;
results need not be bit-identical across devices. Run commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.convert_data
python -m scripts.audit_stats
python -m scripts.audit_wind
python -m scripts.audit_leakage
```
`requirements-lock.txt` records the full reference environment, including transitive
dependencies and historical analysis tools; use `pip install -r requirements-lock.txt`
to reproduce that environment. For CUDA, install the matching PyTorch wheels first,
for example `pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130`,
then install `requirements.txt` (choose a wheel index supported by your CUDA driver).


The downloader pins `TheRootOf3/next-day-wildfire-spread` to
`aca7cf3a58ad52d81c1b91c202143eb180f7938c` (the local HF snapshot metadata's commit).
Conversion writes `data/ndws_{train,val,test}.npz`, validates counts
14,979 / 1,877 / 1,689, clips official channel ranges, handles invalid wind, and
flips the south-up mirror so row 0 is north. Leakage auditing creates the
fire groups and `data/splits/val_halves.json` used downstream.

## Re-score without training

After installation and data conversion above:

```sh
python -m scripts.download_weights
# Matrix weights: rebuild dev/test probability maps, without optimization.
for p in runs/*/s*/ckpt.pt; do
  python -m src.evaluate --run "${p%/ckpt.pt}" --root . --split val
  python -m src.evaluate --run "${p%/ckpt.pt}" --root . --split test
done
# Native-64 top-three checkpoints: validate dev maps, rebuild test maps.
python -m scripts.p6_infer --split val
python -m scripts.p6_infer --split test
python -m scripts.p6_final --split val
python -m scripts.p6_final --split test
python -m scripts.p6_report --out gen
```

The [weights-v1 release](https://github.com/mcybar/ndws-wildfire-spread/releases/tag/weights-v1)
contains about 932 MiB of compact weights plus baseline/native reference maps and split
metadata; see `python -m scripts.download_weights --help`. This avoids training,
not data download or inference. The final scorer also needs historical native dev
maps supplied with the release. **Measured validation-only replay** on the reference
macOS/MPS environment, using a fresh temporary download root: download and checksum
verification **162 s**; all 26 matrix checkpoints via `src.evaluate --split val`
**212 s**; ten top-three native members via `p6_infer --split val` **86 s**;
`p6_final --split val` (all three frames, 2,000 bootstrap draws) **312 s**;
`p6_report` **0.05 s**. That is **10.2 min** after download, **12.9 min** including it.
All regenerated validation `frames` and `contrasts` equal the committed JSON exactly;
a byte comparison of the complete JSON differs only in provenance metadata.
`p6_report --reports <temporary-root>/reports/p6 --out <temporary-root>/gen`
also reproduces the paper's `numbers.tex` byte-for-byte. Native-map checks passed
for all 1,877 validation tiles (maximum unquantized difference 0.000244).
These are measured validation timings, not a portable CPU/CUDA or test-split guarantee.

**Fast, data-free paper-number check:** `python -m scripts.p6_report --out gen`.
All 534 formatted entries come from committed artifacts: `reports/p6/`,
`reports/spread/`, audits, `analysis/*.json`, `climb/results.tsv`,
`reports/text_numbers.json`, and `reports/run_meta.json`. No weights, private HTML,
or external paper checkout is needed. The text-number snapshot records each
number's producer and evidence artifact; explicitly marked historical screening
summaries are archived rounded observations, not freshly rerun experiments.
`python -m scripts.refresh_text_numbers` recomputes available derived text values;
`python -m scripts.snapshot_run_meta` refreshes run/filter metadata when local runs exist.
Historical `git_sha` values refer to the **private development history**; the public
repository is a **squashed release**. Input hashes and code-blob records remain
historical provenance, not assertions that those revisions exist in public Git history.
New artifact commands use repository-relative paths. The inference manifest retains
`meta.original_manifest_sha256` for the historical authorization: path-only
metadata sanitation changed JSON bytes, not any model/map payload hashes. The
authorization retains its timestamp, scope and hashes; its obsolete writer-role
suffix was removed from both the decision record and scorer snapshot.

## Train and regenerate the full pipeline

For training from scratch, use a clean run directory, not downloaded inference-only
checkpoints (which intentionally omit optimizer/resume state).

The headline model is **R5**, `src.train` + `configs/R5.yaml`, seeds **0–4**,
best-epoch weights averaged across seeds. It is not the native-64 band-loss model.
`queues/final.txt` runs exactly R1–R3, R4 seed 0, and R5/R6/R7/R7b seeds 0–4.
The appendix queue adds the other reported matrix rows. The separate native-64
queue trains Crop U-Net and band-loss models, seeds 1–5, with top-three checkpoint
averaging and horizontal/vertical test-time augmentation.

```sh
bash scripts/run_matrix.sh queues/final.txt --workers 1
bash scripts/run_matrix.sh queues/appendix.txt --workers 1
python -m scripts.run_train64_queue queues/train64_final.txt 1
python -m scripts.spread_eval
python -m scripts.spread_contrasts
python -m scripts.p6_infer --split val
python -m scripts.p6_infer --split test
python -m scripts.p6_final --split val
python -m scripts.p6_final --split test
python -m scripts.p6_trainscore
python -m scripts.p6_bandhv_allpix
python -m scripts.filter_spotting
bash scripts/run_matrix.sh queues/conn.txt --workers 1 --output conn/runs --data-root conn
python -m scripts.p6_conn
python -m scripts.p6_strata --models R5,B_downwind_upslope
python -m scripts.p6_calib --models R5,cr25_A
python -m scripts.p6_ablate --models R5,cr25_A
python -m scripts.p6_saliency --models R5,cr25_A
python -m scripts.p6_qual --models R5,cr25_A
python -m scripts.snapshot_run_meta
python -m scripts.refresh_text_numbers
python -m scripts.p6_report --out gen
python -m scripts.make_figures --only-training --out-dir reports/figures
python -m analysis.fig_spread reports/figures/fig_spread.pdf
python -m analysis.fig_artefact reports/figures/fig_artefact.pdf
```

Figure scripts write inside the repo. The three PDFs under `reports/figures/` were
regenerated from local artifacts, not copied from the paper. `fig_artefact` additionally
uses center-masked runs from `python -m analysis.rot_masked`; they are exploratory
appendix runs, not needed to reproduce the headline. Other figure PDFs are in
`reports/p6/figs/`. To re-score the connected-label experiment from released weights
instead of its training queue, run `python -m scripts.filter_spotting`, then:

```sh
for p in conn/runs/*/s*/ckpt.pt; do
  python -m src.evaluate --run "${p%/ckpt.pt}" --root conn --split val
done
python -m scripts.p6_conn
```

The U-Net diagram is typeset directly in the paper.

Approximate **serial** M-series/MPS training times from saved `metrics.json` timing
fields: R4 8 min; R5 five seeds 123 min; R6/R7/R7b five seeds 110–114 min each;
final matrix about 8 h plus baselines. Ten native-64 final runs total about 2.5 h.
Appendix/connected-label queues add several hours. Audits/plots take seconds to
minutes; training-set scoring and permutation/saliency analyses can take tens of
minutes (estimates). Download/network time is additional. Use one worker to avoid
MPS contention; these timings are not promises for CPU/CUDA.

**Exploratory tables:** committed evidence is sufficient to rebuild their printed
numbers; redoing all external-data experiments additionally requires the external
datasets and historical probe runs. [analysis/README.md](analysis/README.md) maps
those producers and `queues/train64_*.txt` recipes, including capacity
(`python -m analysis.cap_read`), pretraining/fine-tuning, context, overlap, sector,
and out-of-fold stacking. This is distinct from retraining the paper's adopted model.

## Paper item → command → artifact

Labels are the stable LaTeX labels in the submitted `main.tex`; `p6_report` assembles
all numerical tables into `gen/numbers.tex` and provenance into `gen/numbers.json`.

| Paper item | Producer command(s), after prerequisites above | Evidence / output |
|---|---|---|
| Channels (`tab:data`) | `python -m scripts.audit_stats`; channel definitions in `src/constants.py` | `reports/audit/A6_stats.json`; static channel table in paper |
| Splits (`tab:splits`) | `python -m scripts.audit_leakage`; `python -m scripts.p6_report` | `reports/audit/A3_leakage.json`, `gen/numbers.tex` |
| Architecture (`tab:arch`, `fig:arch`) | `src/models.py:SmallUNet`; `python -m scripts.snapshot_run_meta` | `reports/run_meta.json` parameter count; layers/diagram typeset in paper |
| Benchmark (`tab:huot`) | `python -m scripts.p6_final --split val`; `python -m scripts.p6_final --split test`; `python -m scripts.p6_trainscore` | `reports/p6/final/{val,test,train}.json` |
| Hyperparameters (`tab:hp`) | `python -m scripts.refresh_text_numbers`; `python -m analysis.cap_read`; `python -m scripts.p6_report` | `climb/results.tsv`, `analysis/cap_read.json`, `reports/run_meta.json` |
| Architectures explored (`tab:archs`) | `python -m scripts.spread_eval`; `python -m scripts.p6_report` | `reports/spread/val_rows.json`, `analysis/cap_read.json` |
| Audits (`tab:audits`) | audit commands above; `python -m analysis.centre_bias_check`; `python -m analysis.context_probe` | `reports/audit/`, `analysis/{centre_bias_check,context_probe}.json` |
| Negative results (`tab:negative`) | `python -m scripts.spread_contrasts`; `python -m analysis.ft_read`; `python -m scripts.p6_report` | `reports/spread/contrasts.json`, `analysis/ft_read.json`, `reports/text_numbers.json` |
| Window results (`tab:w48`) | final scorers above | `reports/p6/final/{val,test}.json`, W48 frame |
| Smaller negatives (`tab:negative2`) | `python -m analysis.sector_read`; `python -m scripts.p6_report` | `analysis/sector_read.json`, archival `reports/text_numbers.json` |
| Exploratory analyses (`tab:extra`) | `python -m scripts.p6_conn`; calibration/ablation/saliency commands above | `reports/p6/{conn,calib,ablation,saliency}/` |
| Target variants (`tab:variants`) | `python -m scripts.p6_final --split val` | `reports/p6/final/val.json`, F64 variants |
| Every model (`tab:allrows`) | `python -m scripts.spread_eval`; final scorers; `python -m scripts.p6_report` | `reports/spread/val_rows.json`, `gen/numbers.tex` |
| Spread examples (`fig:spread`) | `python -m analysis.fig_spread reports/figures/fig_spread.pdf` | `reports/figures/fig_spread.pdf` |
| Training curves (`fig:training`) | `python -m scripts.make_figures --only-training --out-dir reports/figures` | `reports/figures/fig_training.pdf` |
| Qualitative predictions (`fig:qual`) | `python -m scripts.p6_qual --models R5,cr25_A` | `reports/p6/figs/fig_qual.pdf` |
| Center artifact (`fig:artefact`) | `python -m analysis.fig_artefact reports/figures/fig_artefact.pdf` | `reports/figures/fig_artefact.pdf` |
| Strata (`fig:strata`) | `python -m scripts.p6_strata --models R5,B_downwind_upslope` | `reports/p6/figs/fig_strata.pdf` |
| Calibration (`fig:reliability`) | `python -m scripts.p6_calib --models R5,cr25_A` | `reports/p6/figs/fig_reliability.pdf` |
| Ablation (`fig:ablation`) | `python -m scripts.p6_ablate --models R5,cr25_A` | `reports/p6/figs/fig_ablation.pdf` |
| Saliency (`fig:saliency`) | `python -m scripts.p6_saliency --models R5,cr25_A` | `reports/p6/figs/fig_saliency.pdf` |

## Protocol, layout, and credits

Test labels were sealed during model selection. `val_search` chooses models and
thresholds; `val_confirm` reports dev results, grouped by fire. Test scoring requires
the recorded `TEST-UNSEAL:` authorization and checks input manifests; see
[docs/DECISIONS.md](docs/DECISIONS.md). Re-scoring frozen models is not a new tuning pass.
The gate reads the repository root's `docs/DECISIONS.md`, before opening any test
labels; `data/` may be a symlink to external storage without moving the authorization.


`src/`: shared models/data/metrics, matrix trainer, native `train64` trainer;
`scripts/`: public pipeline; `analysis/`: paper probes; `configs/` and `queues/`:
training recipes; `reports/`: committed evidence (`matrix/` is the earlier study);
`evals/`: tests; `docs/`: recorded research choices. Large data, weights and prediction
maps stay gitignored. See `evals/README.md` for data-free/smoke test commands.

Own code: MIT, [LICENSE](LICENSE). Google Research NDWS constants and ConvAE port:
Apache-2.0; Keras's interpolated PR-AUC algorithm: Apache-2.0;
`segmentation_models_pytorch`: MIT. See [NOTICE](NOTICE) for upstream attribution.
NDWS/Kaggle and the HF mirror: **CC-BY-4.0**; mNDWS used only in the negative
pretraining study: **Apache-2.0**. Dataset licenses are separate from the code
license. Code was developed with OpenAI Codex and Anthropic Claude assistance,
under the author's direction with TA approval; the author is responsible for
scientific choices and reported results.
