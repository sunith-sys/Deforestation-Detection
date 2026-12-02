"""Paths + loaders for pipeline products (no network)."""
import json

import numpy as np
import rasterio

import config
from src.grid import lonlat_to_grid


def all_windows():
    return {**config.DATE_WINDOWS, **config.EXTRA_WINDOWS}


def aoi_grid():
    return lonlat_to_grid(config.AOI, config.WORK_EPSG, config.RESOLUTION)


def composite_path(key):
    return config.DATA_PROCESSED / f"composite_{key}.tif"


def count_path(key):
    return config.DATA_PROCESSED / f"clearcount_{key}.tif"


def label_path(key):
    return config.DATA_PROCESSED / f"forest_label_{key}.tif"


def load(path):
    with rasterio.open(path) as src:
        return src.read(), src.transform, src.crs, json.loads(src.tags().get("meta", "{}"))


def load_composite(key):
    arr, t, crs, meta = load(composite_path(key))
    cnt = load(count_path(key))[0][0]
    return arr, cnt, t, crs, meta


def load_label(key):
    arr, t, crs, meta = load(label_path(key))
    forest = arr[0] == 1
    valid = arr[0] != 255
    return forest, valid, t, crs, meta


def assert_aligned(path_a, path_b):
    """Labels offset by one pixel train the model on a systematic lie: check shape, transform, CRS."""
    with rasterio.open(path_a) as a, rasterio.open(path_b) as b:
        if (a.height, a.width) != (b.height, b.width):
            raise AssertionError(f"shape mismatch {path_a.name} {(a.height, a.width)} vs {path_b.name} {(b.height, b.width)}")
        if not a.transform.almost_equals(b.transform, precision=1e-9):
            raise AssertionError(f"transform mismatch {a.transform} vs {b.transform}")
        if a.crs != b.crs:
            raise AssertionError(f"CRS mismatch {a.crs} vs {b.crs}")


def save_json(name, obj):
    p = config.DATA_PROCESSED / name
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    return p
