"""SCL cloud masking and compositing. Pure numpy."""
import warnings

import numpy as np

DEFAULT_SCL_MASK = (0, 1, 3, 8, 9, 10)


def scl_valid(scl, mask_values=DEFAULT_SCL_MASK) -> np.ndarray:
    """True where the pixel is usable. SCL is categorical: never interpolate it."""
    scl = np.asarray(scl)
    if np.issubdtype(scl.dtype, np.floating):
        finite = np.isfinite(scl)
        if not np.all(np.equal(np.mod(scl[finite], 1), 0)):
            raise ValueError("SCL contains non-integer values: it was interpolated or rescaled")
        scl = np.where(finite, scl, 0)
    return ~np.isin(scl.astype(np.int64), np.asarray(mask_values))


def median_composite(refl, valid):
    """refl: (T, B, Y, X) float reflectance with NaN nodata; valid: (T, Y, X) bool.

    Returns composite (B, Y, X) and clear-observation count (Y, X).
    Median not mean: robust to the cloud/haze edges that SCL misses.
    """
    refl = np.asarray(refl, dtype=np.float32)
    good = valid[:, None] & np.all(np.isfinite(refl), axis=1, keepdims=True)
    masked = np.where(good, refl, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = np.nanmedian(masked, axis=0)
    count = good[:, 0].sum(axis=0).astype(np.uint16)
    return comp.astype(np.float32), count


def mosaic_same_instant(arr, times):
    """First-valid mosaic of time steps that share a timestamp (adjacent tiles of
    one acquisition). Prevents one acquisition being counted as two clear looks
    in tile overlap strips. arr: (T, ...) with NaN nodata. Returns (arr', times')."""
    times = np.asarray(times)
    uniq, inverse = np.unique(times, return_inverse=True)
    if len(uniq) == len(times):
        return arr, times
    out = np.full((len(uniq),) + arr.shape[1:], np.nan, dtype=arr.dtype)
    for i in range(len(times)):
        j = inverse[i]
        fill = np.isnan(out[j]) & ~np.isnan(arr[i])
        out[j][fill] = arr[i][fill]
    return out, uniq
