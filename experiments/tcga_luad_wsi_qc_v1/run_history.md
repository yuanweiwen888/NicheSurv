# Run history

- Pilot pass 1 (20 WSIs) was discarded before threshold selection. The high-
  resolution sample crops showed OpenSlide's out-of-bounds black padding at
  slide edges. The tissue mask counted black padding as tissue, biasing focus,
  stain, and tile-level tissue-fraction metrics.
- The reader now clips every tile to the WSI bounds and excludes zero-valued
  padding from the tissue mask. The 20-slide pilot is being rerun from the raw
  WSI files; only the corrected pass will inform QC thresholds or be reported.
- In the clipped pilot, some low-focus tiles were pale, low-saturation glass or
  slide-margin areas rather than assessable H&E tissue. The final reader now
  tracks possible tissue separately from confident tissue; focus/stain scoring
  requires confident coverage, while possible-only regions remain unassessed
  and retained for review.
- Corrected 20-slide pilot: 20/20 readable, file-size/dimension/MPP metadata
  matched the manifest. It produced 220 review tiles (1.48% of confident tissue
  area), no three-tile severe-blur component for automatic exclusion, and
  7.42% possible-only low-signal area. The locked full-cohort pass is underway.
- A direct 113 µm raw-WSI reread of the 1,414 pilot neighborhood centers found
  that the coarse 500 µm grid can miss localized defocus. In the old Niche 15,
  the direct crop's median whole-field Laplacian variance was 80.5 (q25 51.3)
  and median central-field variance was 24.1, while typical-focus examples had
  values in the tens of thousands. Within-slide robust-z alone missed many
  Niche 15 fields because several were blurred on the same slide.
- Candidate H&E sheets were then reviewed at neighborhood scale. A conservative
  two-scale rule (`whole < 50` and `center < 25`, with >=20% confident tissue)
  isolates visibly defocused crops; the less strict `whole < 100` and `center
  < 50` tier is kept for manual review. These cutoffs were locked before the
  full 8,409-neighborhood reread; ARI, RNA, and survival were not used.
- WSI-level pilot median sharpness ranged from 71.9 to 39,470.9 (median
  17,850.0). The extreme low median was checked against raw H&E and was visibly
  blurred. In the 100-slide summary, a WSI median more than 3 cohort robust
  deviations below the cohort median is therefore a manual-review trigger only;
  it cannot cause automatic removal.
- Pilot scan-banding diagnostics compared row/column robust peaks with the
  fraction of extreme tissue rows/columns. A candidate requires peak robust z
  >=8 and >=5% extreme rows or columns; examples with linear banding were kept
  for review only, since tissue architecture can also create high row/column
  variation.
- Full neighborhood reread found 47 strict blur candidates on 4 WSIs. Their
  existing cell-count median was 8, so they were rechecked at each slide's
  highest available native resolution (about 40x for 40x scans and 20x for
  20x scans). The sampled candidates across all 4 affected WSIs remained
  visibly defocused; normal-reference crops from the same cohort retained
  resolvable nuclei. Cell count was not used as a filter threshold.
- Of the strict candidates, 45 map to the previous E3 Niche 15 and 2 to Niche
  16. Among 194 previous Niche 15 neighborhoods, the direct-crop-only map
  currently has 45 strict exclusions, 80 review cases, and 69 retained cases;
  the final map also includes the 500 µm macro-grid findings.
