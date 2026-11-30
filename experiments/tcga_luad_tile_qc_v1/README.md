# TCGA-LUAD 256 μm tile-level WSI QC

This experiment reads the original 100 TCGA-LUAD whole-slide images and
creates a physically aligned 256 μm quality map. It does not modify source
WSIs and does not run cell detection, feature extraction, neighborhood
construction, or clustering.

## Workflow

1. Reuse the preselected representative 20-slide list from the previous WSI
   QC as a pilot; selection is based on scan magnification, focus range, and
   tissue-area strata, not clustering outcomes.
2. Screen 256 μm tiles from raw WSI at the nearest available level to 2 μm/px
   (about 5×). Physical tile dimensions use each slide's MPP metadata.
3. For possible blur candidates, read four 128 μm subtiles at the nearest
   available level to 0.5 μm/px (about 20×), with 32 deterministic random
   tissue subtiles per slide as the high-resolution sharpness reference.
4. Review raw H&E examples and pilot distributions, lock the conservative
   thresholds below, then run all 100 slides.

## Locked rules

- **Tissue mask:** RGB saturation is `max(R,G,B)-min(R,G,B)`. Pink or blue
  scanner background passed the first chroma-only mask, so the final mask
  requires both color and local structure. Possible tissue requires mean RGB
  below 253 and either saturation above 8 with 5×5 local luminance SD above 2,
  or saturation above 4, mean below 240, and local SD above 5. Confident tissue
  requires saturation above 12 and local SD above 3, or mean below 220 and
  local SD above 8. Faint structured tissue remains possible/reviewable.
- **Background:** possible-tissue coverage below 1.5% on the WSI overview.
- **Possible tissue:** tile stain/chroma signal with coverage at least 2%.
- **Assessable tissue:** high-confidence stain signal covers at least 20% of
  the 256 μm tile. Low-signal possible tissue is reviewable and is never
  automatically removed.
- **Blur review:** Laplacian variance below 100 at the screening level, or
  within-slide robust z-score at or below -2.5.
- **Automatic blur exclusion candidate:** screening Laplacian variance below
  50, at least three assessable 128 μm subtiles, and at least 75% of those
  subtiles have fine-scale focus robust z-score at or below -2.5 relative to
  the random reference subtiles from the same WSI.
- **Stain review:** absolute within-slide H/E optical-density robust z-score
  at or above 4.5.
- **Foreign-color review:** vivid green/cyan pixels exceed 1% of confident
  tissue pixels. This is a prompt for H&E review, not an exclusion by itself.
- **Possible clear bubble/lumen review:** large near-circular pale space is
  found. Alveoli, glands, and other real lumina are retained.
- **Possible fold/dense/overstained tissue review:** dark fraction is at least
  90%. Darkness alone never triggers exclusion.
- **Exposure review:** median tile brightness robust z-score is at least 4 in
  absolute value and confident tissue covers at least half of the tile.
- **Stripe review:** overview tissue-row/column profile has an absolute robust
  z-score above 8 and at least 5% of the profile exceeds absolute z=4. These
  tiles remain review candidates.

Only repeated severe blur confirmed at both scales can receive the exclude
label. Low cellularity, necrosis, stroma, tissue edges, dark stain, and
histological variation are not exclusion criteria. Tile-to-tile intensity
jumps were tested on the pilot but dropped because they flagged normal tissue
transitions; scanning-stripe review instead uses coherent WSI-wide row/column
signals, and only marks tiles that also contain possible tissue. The first
full-cohort pass produced blur candidates that included pink/blue scanner
background; visual review exposed the issue, so a color-plus-texture mask was
locked and the cohort was reprocessed. Final counts in the report use that
refined pass only.

## Outputs

- `private/tile_metrics_*.parquet` and `.csv.gz`: one row per 256 μm tile,
  with physical coordinates, tissue coverage, image metrics, decision, and
  overlapping review reasons.
- `private/fine_subtile_metrics_*.parquet`: high-resolution candidate and
  reference measurements.
- `private/masks/*.npz`: one label raster per WSI (0 background, 1 eligible,
  2 exclude candidate, 3 review).
- `private/overlays/*_qc.jpg`: whole-slide overview with the 256 μm QC mask.
- `private/tile_review_*_private.jpg`: paired raw H&E and marked crops for
  representative review categories.
- `public/`: cohort-only figures and aggregate JSON with no slide identifiers
  or tile coordinates.

The final Chinese report records the actual pilot and full-cohort results.
Private patient/slide-level data and H&E crops stay out of GitHub.

## Full-cohort refined run

- 100/100 WSIs opened successfully; MPP is 0.2265–0.5005 μm/px.
- 583,921 grid tiles: 277,789 background, 271,947 eligible, 34,185 review,
  and 0 automatic exclusions.
- Estimated high-confidence tissue area is 14,894.24 mm². Eligible tiles
  account for 97.28% of that area; review tiles account for 2.69%.
- WSI status: 90 normal, 10 review, 0 severe, using the operational limits
  recorded in the report.
- 109 low-focus candidates were read again at high resolution. None passed the
  automated exclusion rule because their fine-scale confident-tissue coverage
  was too low. A cluster of 77 candidates in one slide remains a priority for
  manual review.

All image and per-slide outputs are local under
`private/final/private/`. Earlier `private/full/` files are a superseded
chroma-only pass and are not the source of the reported counts.
