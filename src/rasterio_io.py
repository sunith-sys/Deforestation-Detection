"""GeoTIFF read/write with a cache key so stale composites are never reused."""
import json

import numpy as np
import rasterio


def write_tif(path, arr, grid, nodata=None, tags=None):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=arr.dtype,
                crs=grid.crs, transform=grid.transform, compress="deflate", tiled=True, nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)
        if tags:
            dst.update_tags(meta=json.dumps(tags))


def read_tif(path):
    with rasterio.open(path) as src:
        arr = src.read()
        tags = json.loads(src.tags().get("meta", "{}"))
        return arr, src.transform, src.crs, tags


def cache_valid(path, key: dict) -> bool:
    if not path.exists():
        return False
    try:
        with rasterio.open(path) as src:
            tags = json.loads(src.tags().get("meta", "{}"))
    except Exception:  # noqa: BLE001
        return False
    return tags.get("cache_key") == key
