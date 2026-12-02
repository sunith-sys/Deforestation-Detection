"""Web-map overlay preparation. Pure (rasterio.warp is local computation, no network).

Leaflet's ImageOverlay stretches an image into a lat/lon rectangle, so rasters
must be reprojected to EPSG:4326 first; drawing UTM pixels into lat/lon bounds
lands them hundreds of metres off while still looking plausible.
Mask overlays are downsampled with block-MAX: block-mean erases the isolated
small clearings that are the whole point.
"""
import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject


def block_reduce(arr, f, how="max"):
    arr = np.asarray(arr)
    H, W = arr.shape
    Hp, Wp = -(-H // f) * f, -(-W // f) * f
    fill = 0 if how == "max" else np.nan
    pad = np.full((Hp, Wp), fill, dtype=np.float32)
    pad[:H, :W] = arr
    b = pad.reshape(Hp // f, f, Wp // f, f)
    if how == "max":
        return np.nanmax(b, axis=(1, 3))
    if how == "mean":
        return np.nanmean(b, axis=(1, 3))
    raise ValueError(how)


def block_max_transform(transform, f):
    return transform * transform.scale(f, f)


def to_4326(arr, src_transform, src_crs, resampling=Resampling.nearest, nodata=np.nan):
    """Reproject a 2D (or (B,Y,X)) array to EPSG:4326.
    Returns (dst array, leaflet bounds [[south, west], [north, east]])."""
    arr = np.asarray(arr, np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    _, H, W = arr.shape
    minx = src_transform.c; maxy = src_transform.f
    maxx = minx + src_transform.a * W; miny = maxy + src_transform.e * H
    dst_t, dw, dh = calculate_default_transform(src_crs, "EPSG:4326", W, H, minx, miny, maxx, maxy)
    out = np.full((arr.shape[0], dh, dw), nodata, np.float32)
    for i in range(arr.shape[0]):
        reproject(arr[i], out[i], src_transform=src_transform, src_crs=src_crs, dst_transform=dst_t,
                  dst_crs="EPSG:4326", resampling=resampling, src_nodata=nodata, dst_nodata=nodata)
    west = dst_t.c; north = dst_t.f; east = west + dst_t.a * dw; south = north + dst_t.e * dh
    bounds = [[south, west], [north, east]]
    return (out[0] if single else out), bounds


def mask_rgba(mask, color=(255, 0, 0), alpha=200):
    m = np.nan_to_num(np.asarray(mask, np.float32)) > 0
    out = np.zeros(m.shape + (4,), np.uint8)
    out[m] = (*color, alpha)
    return out


def rgb_rgba(rgb01):
    """rgb01: (H, W, 3) in [0,1] with NaN for nodata."""
    valid = np.all(np.isfinite(rgb01), axis=-1)
    out = np.zeros(rgb01.shape[:2] + (4,), np.uint8)
    out[..., :3] = (np.nan_to_num(rgb01) * 255).clip(0, 255).astype(np.uint8)
    out[..., 3] = np.where(valid, 255, 0)
    return out
