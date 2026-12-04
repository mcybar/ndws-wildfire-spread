# Methods and evidence

- **D-007 — input cleaning:** clip to official channel ranges; invalid wind bearing or negative speed becomes a zero wind vector.
- **D-011 — raster overlap:** exact elevation hashes or shifted overlap of at least 50%, elevation MAE at most 1 m and overlap standard deviation at least 5 m identify shared terrain; exact hashes do not require the variance floor.
- **D-015 — north-up frame:** flip rows of every input and label at conversion because the mirror stores row 0 south-up; converted row 0 is north.
- **D-016 — blocked splits:** assign tiles to the first matching same-split elevation-hash-ordered leader within 16 px; split validation into seeded, group-blocked search and confirm halves. Report transitive overlap separately, not as bootstrap groups.
- **D-020 — base recipe:** freeze the base training recipe before the rotation comparison; compare five paired seeds and select epochs on validation search only.
- **D-029 — test scoring:** freeze the test row list P6-TEST-ROWS-v2 and validation-derived thresholds before opening test labels.
- **D-033 — checkpoint construction:** the native-64 appendix ensembles average probabilities of the top three search-selected epochs across five seeds; the headline R5 uses the best epoch across five seeds.
- **D-036 — freeze:** private development revision a60f9b4 froze scorer, metrics, row list, maps and reference hashes before test unsealing. That revision is historical provenance, not a revision in this public repository.

Bootstrap intervals use 2,000 fire-group resamples and 95% percentile bounds.
Freeze hashes: manifest `b9aa88ca125793feae00da3509ecf4ec1a4b82a7bee6178b0ed65b3c7133232a`; reference `b3d7d75738db0dea0742d6cff45e2d0b636b9729885737667a56342bbb283c5f`; historical scoring specification `9dcb99e4c19e8f592c9f1138f317964091b9328ac73bc1462b792d421d8b3cd1`.
The authorization retains the original date, scorer, row list and hashes; only its workflow-role suffix is omitted.

TEST-UNSEAL: 2026-11-22T12:26:51Z · P6 · scorer scripts/p6_final.py @ a60f9b4 · list P6-TEST-ROWS-v2 · contract sha256 9dcb99e4c19e8f592c9f1138f317964091b9328ac73bc1462b792d421d8b3cd1 · manifest sha256 b9aa88ca125793feae00da3509ecf4ec1a4b82a7bee6178b0ed65b3c7133232a · pre-authorised by user 2026-11-22

## D-038 — pre-fixed screening adoption rule

Source: the original development screening plan, section 4, stage 2
(“Adoption rule”), recorded before the three-seed comparison.
The metric is val_confirm centre-masked 5 km band AP, paired by seed
against `sp2_ctl`. Adopt on paired mean delta >= +0.008 with 3/3 seeds positive,
or paired mean delta >= +0.012 with at least 2/3 seeds positive.
These are thresholds on the paired **mean**, not on every seed's gain.

Grey zone: a paired mean in [0.004, 0.008) with at least 2/3 positive
adds seeds 4 and 5 for the arm and control. Adopt after that extension only
if the five-seed paired mean is at least 0.006 and at least 4/5 are positive.
Reject otherwise. Keep free checkpoint-averaging and hv-TTA settings only
when their paired delta is nonnegative; judge TTA on val_search.

Absolute single-model bar: 0.250 AP on the three-seed val_confirm mean.
This preserves the historical rounded bar written as 0.2415 + 0.008 = 0.250
(the unrounded sum is 0.2495). Report the `sp2_ctl` versus R5 harness
offset rather than correcting it away.
Operational guard: no drop > 0.01 in recall@top20% or sector top-1
on val_confirm in 2/3 seeds.
The stage-3 ensemble bar was 0.262 (historically rounded from 0.2536 + 0.008).

On 21 November, bandhv passed the AP rule and single-model bar but failed
the sector guard. The user explicitly overrode that guard to prioritize
the cell map and direction; summed-probability sector ranking tracked
sector size. This override was recorded in the original development
log's “Decision (Nov 21, user): adopt bandhv, overriding the sector guard”
entry. The five-seed ensemble replaced the initially reported three-seed
subset to avoid selecting seeds on val_confirm.

## D-039 — historical seed-noise scale

Seed noise: 0.007 AP, a rounded descriptive screening scale, not a
confidence interval or an adoption test. The original screening plan
section 0 reported R5 full-validation centre-masked band AP standard
deviation 0.0068 over seeds 0–4 (val_confirm standard deviation 0.0056).
The development final-analysis brief likewise stated about 0.006–0.007 AP.
These refer to different subsets and are not interchangeable estimates.

## D-040 — retained numeric evidence

`reports/text_evidence.json` contains small exact reader-output excerpts,
with original relative paths and producers. Its extension duplicate
counts are explicitly transcribed console counts from the original log;
the other excerpts are numeric fields from retained JSON outputs.
`python -m scripts.refresh_text_numbers` reads these excerpts, the
committed spread rows, run metadata, capacity/sector readers and screening
TSV to refresh derivable values. D-038/D-039 statements are checked by
literal `find` anchors, as with the screening text evidence.

In `reports/text_numbers.json`, `artifact: null` means an archival quotation,
not a result derivable from a distributed artifact. Each such record names
its exact original text source and the missing evidence. In particular,
the earlier extension cleaning log does not support the later 3,849 count;
the wind audit does not contain a mean cosine; and the centre-bias reader
does not contain perimeter counts. Historical screening envelopes and
contrasts with missing metric/control definitions are not relabelled as
calculations from the retained TSV.
