# TCGA-LUAD WSI image QC v1

This experiment performs a read-only quality pass directly on the 100 original
TCGA-LUAD whole-slide images. It does not edit WSIs, rerun CellViT/CONCH, or
recluster neighborhoods.

## Workflow

1. Select a deterministic 20-slide pilot spanning the available 20x/40x scan
   metadata, historical image-focus range, and tissue-area strata. Historical
   focus is used only for pilot coverage; it does not set QC cutoffs.
2. Build both a possible-tissue mask and a confident-tissue mask from a slide
   overview, then evaluate 500 µm tiles at approximately 5x equivalent (target
   2 µm/pixel) for sharpness and stain outliers. Sharpness/stain scores are
   considered only when confident tissue covers at least 20% of the high-res
   tile. Low-signal possible tissue is kept as unassessed, never auto-removed.
   Suspect regions are reviewed at approximately 20x equivalent from the raw
   WSI.
3. Lock thresholds after inspecting the pilot image examples and distributions,
   without access to clustering ARI or survival/RNA labels.
4. Run the locked pass on all 100 WSIs. In addition to the 500 µm macro grid,
   directly read a 113 µm raw-WSI crop around each of the 8,409 existing
   neighborhood centers. The latter is required because a coarse tile can
   dilute a small locally defocused field.

## Locked pilot thresholds

- Confident tissue coverage of at least 20% is required before sharpness or
  stain scores are interpreted.
- A focus review candidate has within-slide robust z-score `<= -2.5`.
- A color/stain review candidate has absolute H&E optical-density robust
  z-score `>= 4.5`.
- A very dark tile (`dark fraction >= 0.90`) is recorded as a possible
  fold/overstain/dense-morphology review candidate. Darkness alone never
  triggers automatic removal because dense tumor, lymphocytes, necrosis, and
  folds can look similar at low magnification.
- Automatic removal requires focus Laplacian variance `< 50` and a connected
  component of at least three 500 µm tiles at the WSI-macro level. The 20-slide
  pilot had no such component. At neighborhood level, automatic-exclusion
  candidates must have both 113 µm whole-crop Laplacian variance `< 50` and
  central 24 µm Laplacian variance `< 25`, with confident tissue coverage at
  least 20%. The rule was selected after direct H&E review of candidate and
  typical-focus examples. Less extreme fields (`whole < 100` and `center < 50`)
  are sent to manual review, along with robust-z focus/stain outliers.
- WSI status is `severe` for a read/metadata failure or automatic-removal area
  of at least 20% of confident tissue; it is `review` when technical-candidate
  area reaches 5% of confident tissue or low-signal possible-only area exceeds
  10% of the possible-tissue estimate. A WSI median focus score more than 3
  cohort robust deviations below the 100-slide median is also sent to review;
  this is a review trigger only because tumor architecture can affect texture.
  Possible scan banding is also reviewed when a row or column band peak exceeds
  robust z 8 and at least 5% of tissue rows/columns are extreme; this signal is
  not an automatic removal rule.

## Reproducibility

The runnable script is `run_wsi_qc.py`. Pass local `--source-root`,
`--diagnostic-root`, and `--out` paths at runtime; the diagnostic root is the
private output directory from the prior QC/fusion diagnosis experiment. The
source WSI path and all outputs are kept on the analysis server. Patient/slide identifiers, coordinates, masks,
region tables, and H&E crops are private and excluded from Git. The public
experiment report contains cohort-level aggregates only.

Macro-grid states are `background`, `retain`, `review`, `auto_exclude`, and
`low_signal_unassessed`. Neighborhood decisions combine the 113 µm center crop
and macro-grid status; a high-confidence local severe-blur state takes
precedence, and the clear, assessable 113 µm crop decides whether its center is
tissue when the coarser grid is blank or low-signal. A coarse-grid review flag
still propagates to the neighborhood. The `low_signal_unassessed` state covers
possible tissue for which the focus/stain
metrics are not reliable; it remains in the review queue. The quality score is
descriptive and is not itself a removal rule. Dark pixels alone do not flag
folds. Low cell density, necrosis, stroma, and tissue edges are not exclusion
criteria. Automatic-exclusion labels are a QC decision map only: this round
does not alter the old features, neighborhood table, or clustering labels.
