# Deforestation Detection: Rondônia, Sentinel-2 dNBR vs U-Net (2021 vs 2025)

The pipeline detects newly cleared forest from free Sentinel-2 L2A imagery (Microsoft Planetary Computer). It has two detectors: a spectral dNBR baseline, and a U-Net forest segmenter whose two-date difference gives change. Both are checked against INPE DETER alerts and shown on an interactive map.

## Headline result

**The U-Net does not beat the two-band dNBR baseline against the independent reference.** On the held-out geographic test blocks, scored on the change class against INPE DETER clear-cut polygons (2021-08 to 2025-09):

| method | IoU | F1 | precision | recall |
|---|---|---|---|---|
| **dNBR baseline** (spectral forest guard + histogram threshold) | **0.545** | **0.705** | 0.648 | 0.774 |
| U-Net change (forest at t0 and non-forest at t1) | 0.506 | 0.672 | 0.553 | 0.855 |
| hybrid: dNBR with the same threshold, U-Net t0-forest guard | 0.492 | 0.660 | 0.568 | 0.786 |

The U-Net finds a little more of the DETER area (higher recall). It pays for that with many more false positives, mostly scattered patches on pasture. Over the whole AOI the gap is wider: pixel IoU is 0.383 for the baseline and 0.304 for the U-Net. That whole-AOI figure includes the U-Net's training area, so the test-block table above is the fair comparison.

The U-Net does win by a wide margin on one reference: Esri label loss 2021→2023, IoU 0.671 against 0.170. That reference is the product the U-Net was trained to imitate, so the comparison is biased in its favour, and I do not count it as a win (see "Honesty notes").

Full table: [data/processed/comparison_table.md](data/processed/comparison_table.md). Interactive map: [maps/deforestation_map.html](maps/deforestation_map.html).

| | |
|---|---|
| AOI (chosen automatically by recon) | lon −62.5673…−62.3133, lat −9.5470…−9.2948 (UTM 20S grid 2794×2794 px, 10 m) |
| Dates | dry-season medians 2021-06-01…09-30 vs 2025-06-01…09-30 (plus 2023 for training and cross-checks) |
| Baseline flagged, 2021→2025 | **4,538.0 ha** (threshold dNBR < −0.168, taken from the AOI histogram) |
| U-Net flagged, 2021→2025 | 6,866.6 ha |
| DETER clear-cut, 2021-08→2025-09 | 2,898 ha in the AOI (130 clear-cut polygons, plus 5 vegetation-clearing and 19 degradation/burn-scar polygons) |
| DETER polygons ≥ 3 ha hit by at least one detected pixel | baseline 95%, U-Net 98% |

## Layout

```
config.py                AOI, dates, bands, thresholds, paths (edit this to re-point the pipeline)
src/indices.py           NDVI/NBR/dNBR                       pure, no network imports
src/harmonize.py         baseline-04.00 BOA offset, timestamp matching    pure
src/masking.py           SCL mask, median composite, same-instant mosaic  pure
src/landcover.py         legend parsing by class NAME, forest mask        pure
src/change.py            thresholds, forest-at-t0 guard, scores, window search  pure
src/overlay.py           EPSG:4326 reprojection, block-max downsampling   pure (local GDAL warp)
src/synthetic.py         synthetic scene with confounders                 pure
src/tiling.py            tiles + geographic split                         pure
src/grid.py              lon/lat AOI -> snapped UTM grid                  pure
src/stac_io.py           STAC search, SAS signing, stackstac reads (watchdog process pool)
src/ipv4_proxy.py        local CONNECT proxy forcing IPv4 (see "Network notes")
src/inpe.py              DETER / PRODES WFS -> rasterised reference
src/unet.py, infer.py    model, loss, sliding-window inference
scripts/01..11_*.py      one runnable script per phase; scripts/run_all.sh runs them all
tests/                   57 unit tests, all network-free
figures/                 every stage's PNG
maps/                    Folium map
```

## Setup and running

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt     # pinned; full freeze in requirements-lock.txt
.venv/bin/python -m pytest -q tests           # 57 tests, no network needed
scripts/run_all.sh                            # whole pipeline, all 11 phases
```

Built on Python 3.13, macOS arm64 (PyTorch MPS; falls back to CPU elsewhere). The repository holds code, figures and the map. `data/` (about 3 GB of composites, labels and caches) is not committed; `run_all.sh` regenerates it from the public sources.

- `run_all.sh` keeps the AOI already chosen by recon (in `config.py`), so a fresh run uses the same area as the results below. Set `RERUN_RECON=1` to redo the AOI search.
- If bulk downloads from Azure Blob stall, try `DEFOREST_FORCE_IPV4=1` (see "Network notes").
- Caches are keyed on their inputs: composites on the fetch path (`FETCH_VERSION`), INPE pulls on AOI and dates, U-Net predictions on checkpoint and composite.

## What each phase did on real data

| phase | status | key output |
|---|---|---|
| 1 smoke test | **ran on real data** | [01_smoke_truecolor.png](figures/01_smoke_truecolor.png): one 2025 acquisition, baseline 05.11, offset −1000 applied |
| 2 recon and AOI choice | **ran on real data** | [02_recon_truecolor_with_aoi.png](figures/02_recon_truecolor_with_aoi.png), [02_recon_dnbr_screen.png](figures/02_recon_dnbr_screen.png) |
| 3 composites | **ran on real data** | 6 acquisitions per window; median clear looks 6 / 5 / 6 (2021 / 2025 / 2023); **0.00%** of pixels have 0–1 clear looks (only 4 pixels have 1) |
| 4 labels | **ran on real data** | Esri forest: 38.9% (2021), 35.8% (2023); alignment asserted; [04_forest_labels.png](figures/04_forest_labels.png) |
| 5 baseline | **ran on real data** | [05_dnbr_histogram.png](figures/05_dnbr_histogram.png), [05_baseline_change.png](figures/05_baseline_change.png), [05_crosscheck_labels.png](figures/05_crosscheck_labels.png) |
| 6 synthetic harness | ran (synthetic by design) | [06_synthetic_harness.png](figures/06_synthetic_harness.png) |
| 7 tiling and split | **ran on real data** | train 37 / val 18 / test 24 / buffer 21 tiles; [07_geographic_split.png](figures/07_geographic_split.png) |
| 8 U-Net | **trained on real data (MPS)** | 40 epochs, about 8 s per epoch, 2.3 GB MPS memory; [08_unet_test_predictions.png](figures/08_unet_test_predictions.png) |
| 9 change comparison | **ran on real data** | table above; [09_change_comparison_test_region.png](figures/09_change_comparison_test_region.png), [09_false_positive_confusion.png](figures/09_false_positive_confusion.png) |
| 10 map and gallery | **ran on real data** | [maps/deforestation_map.html](maps/deforestation_map.html), [10_gallery_largest_clearings.png](figures/10_gallery_largest_clearings.png) |
| 11 INPE validation | **ran on real data, using DETER** | PRODES WFS was down for the whole run (backend database missing); [11_validation_inpe.png](figures/11_validation_inpe.png) |

### Phase 2: recon chose a different AOI from the default, and the scoring had to change

The default box scored poorly, below the median window. Recon moved the AOI about 25 km NE. A finding along the way: **the brief's score (dNBR < −0.25 AND NDVI_t0 ≥ 0.6) picked an agricultural mosaic.** In that window only 45% of flagged pixels were dark in SWIR at t0 (median B12 0.096, typical of green pasture or crops). The selection score therefore also requires B12_t0 ≤ an Otsu cut among green pixels (0.090). Under that score the chosen window scores 3,330 px (2,131 ha at 80 m) against 297 px for the default box. Under the brief's NDVI-only score it would have scored 4,233 px, against 4,961 for the mosaic and 990 for the default. Both scores are recorded in [data/processed/recon_report.json](data/processed/recon_report.json).

Recon ran at **80 m, not ~60 m**, because 80 m reads the COG's 8× overview. stackstac always reads full resolution, which made a 130 km box about 25× slower on this connection.

### Phase 5: threshold and cross-check

**Threshold.** The threshold comes from the shape of the AOI's own dNBR histogram over spectral t0-forest pixels. The stable population is modelled as symmetric about its mode (+0.018). The threshold is the point below which at least 90% of pixels are excess over the mirrored stable distribution: **−0.168**. Otsu, computed independently, gives −0.183.

I first used median − 5×robust σ (−0.335), but the heavy loss tail inflates σ. That cut fell in the middle of the loss shoulder and left the largest clearing as speckle. It is still reported as a conservative alternative, and there is a unit test showing the inflation.

**Forest-at-t0 guard.** The guard is NDVI ≥ 0.6 and B11 ≤ 0.185 (Otsu among green pixels), with no labels involved. Checked against Esri 2021 classes afterwards, it passes 79.0% of "trees", 0.2% of rangeland and 0.0% of crops.

**Cross-check with label deltas (2021→2023, same years as the labels).** The baseline flags 980 ha; Esri label loss is 4,366 ha (ratio 0.22). That's within an order of magnitude but 4–5× apart, so I looked into it:

- **Timing.** Esri's 2023 label covers the whole year, while the composite is June–September 2023. Only 15% of label-loss pixels show strong dNBR loss by September 2023, but 36% do by 2025.
- **Definition.** Esri "trees" is broader than closed canopy. Pixels Esri says lost trees were already brighter in SWIR1 in 2021 (median B11 0.186, against 0.146 for stable forest), and about half fail the closed-canopy guard. Their 2021→2023 dNBR is small (median −0.06): reclassification of degraded, secondary or edge vegetation rather than clear-cut.
- The baseline's own flags agree with the labels where it fires: precision 0.81 against label loss.

Neither estimate is "wrong". They measure different things.

### Phase 6: synthetic harness

The scene contains fishbone roads, a river and these confounders: selective logging, drying rangeland, cloud shadow with sky light, thin haze, regrowth, secondary regrowth re-cut, crop harvest, falling water, and feathered or partially cleared edges. The real detector runs on it. IoU with no guard is about 0.09–0.14; with the NDVI-only guard 0.09–0.15; with NDVI + SWIR1 0.67–0.80 (seeds 0–2). The remaining false positives are almost all **selective logging** plus mixed edge pixels. The test is far from trivially separable, as intended. Recall stays near 1.0 because the synthetic clearings are spectrally clean, so the harness says little about recall.

The SWIR1 guard was designed after seeing this harness fail. That is why it was then validated against real Esri classes (above) rather than trusted on synthetic evidence.

### Phases 7 and 8: split and U-Net

**Split.** 256 px tiles were grouped into 3×3-tile blocks, and blocks were assigned to train, val or test by a seeded permutation, not by hand. Train tiles touching a test tile become buffer; there are 0 train-window pixels in test tiles and 0 train tiles adjacent to test. The test blocks happen to contain the two large clearings, so test is change-heavy: 13.5% baseline change against 1.9% in train.

**U-Net.** 7.8 M parameters; BCE (pos_weight 1.68) + Dice; trained on 2021 and 2023 composites with year-matched Esri labels. It never sees 2025. Test-block forest IoU against Esri is 0.952 (2021) and 0.939 (2023). I treated that as suspicious and checked it: there is no leakage, and a trivial two-band rule already reaches 0.83–0.85 on the same pixels. Forest versus pasture is simply easy to separate in this dry-season landscape; change is the hard part.

## The seven silent-failure fixes, and the tests that pin them

| # | fix | test (in `tests/`) |
|---|---|---|
| 1 | BOA offset −1000 for baseline ≥ 04.00, keyed on `s2:processing_baseline` and matched to stack time steps by **timestamp** (1 s tolerance); refuses unmatched or conflicting time steps | `test_additive_offset_does_not_cancel_in_normalised_difference` (forest −0.26, water worse, bare soil +0.02), `test_reprocessed_old_scene_gets_offset`, `test_merged_same_instant_tiles_match_by_timestamp_not_position`, `test_unmatched_time_step_refuses`, `test_same_instant_conflicting_baselines_refuses` |
| 2 | stackstac `rescale=False` | `test_stackstac_called_with_rescale_false_and_nearest_scl` |
| 3 | SCL mask (0,1,3,8,9,10); 2 kept; nearest resampling for SCL and land cover | `test_scl_mask_values_and_dark_area_kept`, `test_interpolated_scl_is_rejected`, `test_landcover_asset_read_with_nearest` |
| 4 | forest class looked up by **name** from `file:values` / `classification:classes`; raises on malformed legends or codes absent from the legend | `test_forest_code_looked_up_by_name_*`, `test_raster_in_other_scheme_is_detected`, `test_hardcoded_code_gives_plausible_wrong_mask`, `test_malformed_legend_raises` |
| 5 | clearing requires forest at t0 | `test_cropland_harvest_not_flagged_but_clearing_is` (cropland, rangeland and water all drop dNBR like a clearing), `test_forest_guard_removes_rangeland_crop_and_water_fps` |
| 6 | Leaflet overlays reprojected to EPSG:4326 | `test_overlay_bounds_match_aoi`, `test_point_lands_at_true_location_only_after_reprojection` |
| 7 | mask downsampling by block-MAX | `test_small_clearing_survives_block_max_but_not_mean` |

Notes on #6 and #3:

- **#6.** The naive "stretch UTM into a lat/lon box" error is only about 5 m on the zone-20 central meridian (−63°). The default AOI sat exactly there, so a test placed on it passed even with the bug. The test now uses an off-meridian AOI, where the error exceeds 100 m. The real AOI is 0.5° east of the meridian.
- **#3.** Seen on real data: bilinear-resampled SCL produced codes 3 (cloud shadow) and 6 (water) that do not exist at those pixels.

More fixes found during the run:

- **Reprocessed duplicates.** ESA reprocessing leaves two products for one acquisition and tile, with the same timestamp. 14 of the 33 items over the AOI in 2023 were superseded duplicates. They're now deduped to the newest processing (`test_reprocessed_duplicates_deduped_to_newest`), and the composite cache was invalidated (`FETCH_VERSION` v2). The 2023 composite mixes baselines 05.09 and 05.10, each matched to its own offset.
- **Same-instant mosaic.** Adjacent tiles of one acquisition are merged before counting clear looks, so one acquisition is never counted twice.
- **Data-driven threshold.** `test_mad_threshold_is_data_dependent` and `test_mirror_excess_threshold_not_inflated_by_heavy_tail`.

## Honesty notes

- **The U-Net distils Esri, it isn't ground truth.** It is trained on Esri 10 m land cover, so it reproduces an existing product, including Esri's broad "trees" class. That is why it scores well against Esri label loss and worse against INPE. It's a reasonable engineering exercise, but it is not novel forest mapping.
- **No 2025 labels exist.** Esri `io-lulc-annual-v02` ends at 2023. The `t1` label is 2023 and every figure that uses it says "YEAR MISMATCH". The U-Net's 2025 forest map is a prediction with no matching label.
- **DETER is an imperfect reference.** It comes from 56–64 m sensors (WFI/AWFI) with a ~3 ha minimum mapping unit, so pixel IoU against it is capped. Many baseline "false positives" are small real clearings below its mapping unit. The gallery's third-largest clearing (273 ha, visibly cleared) has no DETER match. PRODES (annual, better suited) was unreachable for the entire run.
- **Unreliable pixels are reported, not hidden.** 0.00% of the AOI had 0–1 clear looks. Pixels with fewer than 2 clear looks are excluded from every score.
- **Stretched images aren't radiometrically comparable.** True-colour panels are stretched per image unless labelled "shared stretch". Change is never judged by eye; that's what dNBR is for.
- **Synthetic recall is optimistic.** Synthetic clearings are spectrally clean, so the harness says little about recall.
- **Selective logging is not separated from clear-cut.** It is the dominant synthetic false positive and probably accounts for the speckled loss in the NE forest block. DETER's degradation polygons cover only 3.7–5.4% of the methods' false positives.

## Deviations from the brief, and why

| brief | here | why |
|---|---|---|
| recon at ~60 m | 80 m | COG 8× overview; stackstac reads full resolution, about 25× slower on a slow link |
| recon score dNBR & NDVI | plus B12 darkness | NDVI-only picked an agricultural mosaic (45% of flags failed the SWIR test) |
| "least-cloudy ~12 scenes" (recon) / composites | 12 for recon; **6 per window** for composites | the link degraded mid-run (below); dry season gives near-all-clear looks, so 6 still gives a robust median |
| threshold from histogram | mirror-excess 90% (Otsu agrees within 0.015) | the MAD rule is inflated by the loss tail; both are reported |
| stackstac windowed reads | stackstac, one (item, asset, sub-window) per killable worker process | see below |
| PRODES/DETER | DETER only | PRODES WFS backend was down for the whole run |

The recon cache was built before the duplicate-item dedupe (fetch path v1). It was not rerun because recon is only a screen and the chosen window wins by about 11×.

## Network notes (why the fetch layer looks the way it does)

This run hit four problems that each stalled the pipeline for hours. All are handled in `src/stac_io.py`:

1. **Broken IPv6 route to Azure Blob.** Over IPv6 a 2 MB range read delivered 163 KB in 610 s; over IPv4 it took 4–21 s. GDAL's curl prefers IPv6 and has no IP-resolve option, so `src/ipv4_proxy.py` runs a local CONNECT proxy that dials IPv4 (TLS stays end to end), and `GDAL_HTTP_PROXY` points at it. It is **off by default**; enable it with `DEFOREST_FORCE_IPV4=1`. The results here were produced with it on.
2. **SAS token rate limit (HTTP 429), self-inflicted.** Re-signing per read hammered the token endpoint. Now there is one token per container, refreshed 15 minutes before expiry, and workers get pre-signed hrefs.
3. **Stalled transfers ignore GDAL's timeouts.** Reads now run in `pebble` worker processes that get killed on timeout. Each read is a 3×3 sub-window (about 1.5 MB for a 10 m band) cached to disk, so a kill loses little, with exponential backoff. Too many concurrent workers on a slow link caused a livelock: every read timed out and restarted from zero. 4 workers work.
4. **`requests` calls with no timeout** (pystac-client, planetary-computer). A default timeout is installed.

## Not done or not verified

- PRODES comparison: the service was unavailable; the code path exists (`src/inpe.py:fetch_prodes`) but **has never run successfully**.
- The before/after swipe (custom JS, CSS `clip-path` on the 2025 overlay) **was tested in headless Google Chrome**. The clip edge lands exactly on the slider position at 10/29/50/90%, after panning, after zooming, and after a real mouse drag of the slider, with no console errors. Visually, with the change layer hidden, 2021 forest shows left of the divide and the 2025 clearing right of it. Not tested in Safari or Firefox. The change-mask layers are drawn above the composites, so turn them off to see the swipe clearly.
- Only one AOI and one season pair; thresholds are not claimed to transfer.
- Interim caches (`data/interim`, about 2.7 GB of per-band reads) can be deleted; composites in `data/processed` are what downstream phases use.
- `COMPOSITE_MAX_ACQUISITIONS = 6` was set for a slow connection and is what produced these results. On a good connection, raising it (and bumping `FETCH_VERSION`) gives more clear looks per pixel but will change the numbers.

## Data sources and licences

- **Sentinel-2 L2A:** contains modified Copernicus Sentinel data (2021, 2023, 2025), accessed through the Microsoft Planetary Computer. Free and open under the Copernicus data licence.
- **Esri 10 m Annual Land Use / Land Cover (io-lulc-annual-v02):** © Esri, Impact Observatory and Microsoft, CC BY 4.0.
- **INPE DETER (TerraBrasilis):** Instituto Nacional de Pesquisas Espaciais, used here as a validation reference. See TerraBrasilis for its terms.
- **Basemaps in the interactive map:** Esri World Imagery and OpenStreetMap contributors (attributed in the map).

Code is released under the MIT licence (see `LICENSE`). The figures and map include imagery and derived data from the sources above and keep their licences.
