# Evaluation tests

Run from the repository root after installing `requirements.txt`:

```sh
python -m pytest -q evals -m smoke
python -m pytest -q evals -m "not real_data"
python -m pytest -q evals --durations=20 -p no:cacheprovider
python -m pytest -q evals/test_e_warp.py -k roundtrip
```

## Markers

- `smoke`: data-free synthetic checks, intended to finish in under two minutes.
  Covers model forward shapes, sklearn metric references, Keras-style interpolated
  PR-AUC against an independent implementation, warp/rotation invariants, the
  fire-group validation splitter, and sealed-test gate refusal.
- `real_data`: integration checks consuming converted `data/ndws_*.npz`,
  `data/splits`, model artifacts in `runs/` or `climb/runs/`, or filtered
  labels and models under `conn/`. Missing local datasets/run artifacts skip;
  missing committed report artifacts still fail.
- `slow`: real-data integration checks, including short training runs, inference,
  bootstrap reruns and report comparisons. Use `-m "not slow"` to omit them.

CI runs `-m "not real_data"` on Ubuntu/Python 3.12, without downloaded datasets
or checkpoints. The full suite additionally checks saved predictions, ensemble
means, calibration, bootstrap intervals, final scoring and manifest hashes.
Subprocesses use CPU for consistent reference comparisons.

## Optional paper checks

The paper is not required for source-only tests. To enable its checks, set
`NDWS_PAPER` to a directory containing `main.tex`, its figures, and `gen/`.
These checks also require `latexmk`, a TeX installation and `pdftotext`.
Without `NDWS_PAPER`, `test_p6_report.py` skips explicitly.

```sh
NDWS_PAPER=/path/to/paper python -m pytest -q evals/test_p6_report.py
```

`NDWS_ROOT` can point artifact readers at another repository root. Test sandboxes
do not inherit it. The test-set authorization comes from `docs/DECISIONS.md`:
the gate must refuse without `TEST-UNSEAL:`, and the manifest's recorded input
hashes must match. Historical development commit IDs are not assertions about
the public repository's ancestry.

