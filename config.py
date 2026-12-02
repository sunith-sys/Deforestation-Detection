"""Single source of truth for the pipeline. Re-point the whole thing by editing this file.

The AOI block between the BEGIN/END markers is rewritten automatically by
scripts/02_recon_select_aoi.py. Edit DEFAULT_AOI to move the search area.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------- region / grid
# Unverified starting guess (lon/lat: west, south, east, north). Recon searches around it.
DEFAULT_AOI = (-63.00, -10.00, -62.75, -9.75)

# BEGIN AUTO AOI
AOI = (-62.5673, -9.5470, -62.3133, -9.2948)
AOI_SOURCE = 'recon: score 3330 px (2131 ha) vs default 297 px (190 ha)'
# END AUTO AOI

WORK_EPSG = 32720          # UTM 20S, metres
RESOLUTION = 10            # metres

# ----------------------------------------------------------------- data sources
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
LULC_COLLECTION = "io-lulc-annual-v02"

# Dry season windows (inclusive)
DATE_WINDOWS = {
    "t0": ("2021-06-01", "2021-09-30"),
    "t1": ("2025-06-01", "2025-09-30"),
}
# Esri io-lulc-annual-v02 ends at 2023, so there is no label for 2025. An extra 2023 dry-season
# composite gives (a) a second year-matched training date and (b) a year-matched 2021->2023
# cross-check of the spectral baseline against label deltas.
EXTRA_WINDOWS = {
    "y2023": ("2023-06-01", "2023-09-30"),
}
LABEL_YEAR = {"t0": 2021, "y2023": 2023, "t1": 2025}   # t1 falls back to latest available year (reported)
MAX_SCENE_CLOUD = 60       # eo:cloud_cover pre-filter (%), per tile item
COMPOSITE_MAX_ACQUISITIONS = 6    # least-cloudy acquisitions per window; dry season gives near-all-clear looks, and 6 bounds download on a slow link

# Spectral bands used everywhere (order matters: model input order)
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
RGB = ["B04", "B03", "B02"]
SCL_ASSET = "SCL"
# SCL classes treated as invalid. 2 (dark area) is deliberately NOT masked: it fires
# over dense canopy and would punch holes in exactly the forest we care about.
SCL_MASK_VALUES = (0, 1, 3, 8, 9, 10)

# ----------------------------------------------------------------- recon
RECON_BOX_KM = 130
RECON_RESOLUTION = 80                # brief suggests ~60 m; 80 m reads the 8x COG overview (4x fewer bytes on a slow link)
RECON_MAX_ACQUISITIONS = 12
RECON_WINDOW_DEG = 0.25
RECON_STRIDE_PX = 12                 # at 80 m -> 960 m
RECON_DNBR_LOSS = -0.25
RECON_NDVI_FOREST = 0.6
RECON_SWIR_GUARD = True             # also require dark SWIR (B12) at t0; NDVI-only picked an agricultural mosaic

# ----------------------------------------------------------------- change detection
NDVI_FOREST_T0 = 0.6                 # spectral "was forest" guard for the baseline
FOREST_GUARD = "ndvi+swir1"          # 'ndvi' | 'ndvi+swir1' (NDVI plus Otsu-chosen B11 darkness)
THRESHOLD_METHOD = "mirror"          # 'mirror' (histogram-shape excess over mirrored stable mode) | 'mad'
THRESHOLD_EXCESS = 0.9               # mirror: >= 90% of pixels at/below the threshold are change, not noise
DNBR_MAD_K = 5.0                     # 'mad': threshold = median - k * 1.4826 * MAD (reported as conservative alternative)
DNBR_THRESHOLD_CLAMP = (-0.45, -0.12)  # sanity limits for the data-driven threshold
MIN_CLEARING_PX = 10                 # 0.1 ha minimum connected component
MIN_CLEAR_OBS = 2                    # pixels with fewer clear looks are flagged unreliable

# ----------------------------------------------------------------- labels
FOREST_CLASS_NAME = "trees"          # looked up by NAME in the STAC legend, never by code

# ----------------------------------------------------------------- ML
TILE = 256
TILE_STRIDE_TRAIN = 128
SPLIT_BLOCK_TILES = 3                # geographic blocks of 3x3 tiles
BATCH = 8
EPOCHS = 40
LR = 1e-3
SEED = 0

# ----------------------------------------------------------------- paths
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
MAPS = ROOT / "maps"
for _p in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, FIGURES, MAPS):
    _p.mkdir(parents=True, exist_ok=True)

# Route GDAL/requests traffic over IPv4 through a local CONNECT proxy. Off by default; turn on
# (DEFOREST_FORCE_IPV4=1) only if bulk reads from Azure Blob stall on a broken IPv6 route, as they
# did on the network this was first built on.
FORCE_IPV4 = os.environ.get("DEFOREST_FORCE_IPV4", "0") == "1"

# Bump this whenever the fetch/harmonise path changes: cached composites are keyed on it.
FETCH_VERSION = "v2"   # v2: dedupe reprocessed duplicate items, re-sign SAS tokens
