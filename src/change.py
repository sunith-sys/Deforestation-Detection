"""Change detection logic. Pure numpy/scipy, no network imports."""
import numpy as np
from scipy import ndimage


def mad_threshold(dnbr_values, k=5.0, clamp=(-0.45, -0.12)):
    """Data-driven loss threshold from the dNBR distribution of t0-forest pixels.

    Clearings are a minority of t0 forest, so the median/MAD describe the stable
    population; anything more than k robust sigmas below it is anomalous loss.
    Returns (threshold, info dict). The clamp is a sanity rail, and hitting it is reported.
    """
    v = np.asarray(dnbr_values, np.float32)
    v = v[np.isfinite(v)]
    if v.size < 100:
        raise ValueError("too few valid dNBR samples to choose a threshold")
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    sigma = 1.4826 * mad
    raw = med - k * sigma
    thr = float(np.clip(raw, clamp[0], clamp[1]))
    return thr, {"median": med, "mad": mad, "robust_sigma": sigma, "raw_threshold": raw,
                 "clamped": bool(thr != raw), "k": k}


def mirror_excess_threshold(dnbr_values, excess=0.9, rng=(-1.0, 1.0), bins=400, min_count=20, clamp=(-0.45, -0.08)):
    """Data-driven loss threshold from the histogram SHAPE of t0-forest dNBR.

    The stable population is modelled as symmetric about its mode: its right half, mirrored,
    predicts how many stable pixels sit at each negative dNBR. The threshold is the value
    closest to the mode below which every bin holds >= 1/(1-excess) times the mirrored
    stable count, i.e. >= `excess` of pixels there are change rather than noise.
    Unlike median - k*MAD, a heavy loss tail does not inflate the noise estimate.
    Returns (threshold, info)."""
    v = np.asarray(dnbr_values, np.float32)
    v = v[np.isfinite(v)]
    if v.size < 1000:
        raise ValueError("too few valid dNBR samples to choose a threshold")
    hist, e = np.histogram(v, bins=bins, range=rng)
    c = (e[:-1] + e[1:]) / 2
    mode = float(c[np.argmax(hist)])
    mir = hist[np.clip(np.searchsorted(e, 2 * mode - c) - 1, 0, len(hist) - 1)]
    ratio = 1.0 / (1.0 - excess)
    thr = None
    for x in c[c < mode][::-1]:
        sel = (c <= x) & (hist > min_count)
        if sel.any() and np.all(hist[sel] >= ratio * np.maximum(mir[sel], 1)):
            thr = float(x)
            break
    if thr is None:
        thr = clamp[0]
    t = float(np.clip(thr, clamp[0], clamp[1]))
    return t, {"method": f"mirror-excess {excess:.0%}", "mode": mode, "raw_threshold": thr, "clamped": t != thr}


def otsu_threshold(values, bins=256, rng=(-1.0, 0.5)):
    v = np.asarray(values, np.float32)
    v = v[np.isfinite(v)]
    hist, edges = np.histogram(v, bins=bins, range=rng)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def remove_small(mask, min_px):
    if min_px <= 1:
        return mask.astype(bool)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def detect_clearing(dnbr, forest_t0, threshold, valid=None, min_px=1):
    """New clearing = strong NBR loss AND forest at t0.

    The forest-at-t0 guard is not optional: harvested cropland, drying rangeland
    and falling water drop dNBR as steeply as a clearing does.
    `forest_t0` is a boolean mask (spectral NDVI test, or a label/model mask).
    """
    dnbr = np.asarray(dnbr, np.float32)
    forest_t0 = np.asarray(forest_t0, bool)
    if forest_t0.shape != dnbr.shape:
        raise ValueError("forest_t0 mask must match dNBR shape")
    m = np.isfinite(dnbr) & (dnbr < threshold) & forest_t0
    if valid is not None:
        m &= np.asarray(valid, bool)
    return remove_small(m, min_px)


def spectral_forest(ndvi_t0, ndvi_min=0.6, swir1_t0=None, swir1_max=None):
    """Spectral 'was forest at t0'. NDVI alone admits green pasture, crops and
    secondary regrowth; closed canopy is additionally dark in SWIR1 (B11)."""
    m = np.isfinite(ndvi_t0) & (np.asarray(ndvi_t0) >= ndvi_min)
    if swir1_t0 is not None and swir1_max is not None:
        m &= np.isfinite(swir1_t0) & (np.asarray(swir1_t0) <= swir1_max)
    return m


def swir1_forest_threshold(swir1, ndvi, ndvi_min=0.6, rng=(0.05, 0.35)):
    """Label-free B11 cut: Otsu on B11 among green (NDVI >= ndvi_min) pixels,
    separating dark closed canopy from brighter green non-forest."""
    v = np.asarray(swir1)[np.isfinite(ndvi) & (np.asarray(ndvi) >= ndvi_min) & np.isfinite(swir1)]
    if v.size < 100:
        raise ValueError("too few green pixels for the SWIR1 forest threshold")
    return otsu_threshold(v, bins=300, rng=rng)


def baseline_detector(r0, r1, band_names, valid=None, k=5.0, clamp=(-0.45, -0.12), ndvi_min=0.6,
                      min_px=10, threshold=None, guard="ndvi+swir1", forest0=None, method="mirror", excess=0.9):
    """The dNBR baseline used on BOTH real and synthetic data.
    r0, r1: (B, Y, X) reflectance. Threshold chosen from the dNBR distribution of
    t0-forest pixels in THIS scene unless given explicitly.
    guard: 'ndvi' | 'ndvi+swir1' (label-free) | 'mask' (use the given forest0, e.g. labels)."""
    from src.indices import dnbr as _dnbr, nbr as _nbr, ndvi as _ndvi
    b = {n: i for i, n in enumerate(band_names)}
    ndvi0 = _ndvi(r0[b["B08"]], r0[b["B04"]])
    ndvi1 = _ndvi(r1[b["B08"]], r1[b["B04"]])
    nbr0 = _nbr(r0[b["B08"]], r0[b["B12"]])
    nbr1 = _nbr(r1[b["B08"]], r1[b["B12"]])
    d = _dnbr(nbr0, nbr1)
    swir_thr = None
    if guard == "ndvi":
        forest0 = spectral_forest(ndvi0, ndvi_min)
    elif guard == "ndvi+swir1":
        swir_thr = swir1_forest_threshold(r0[b["B11"]], ndvi0, ndvi_min)
        forest0 = spectral_forest(ndvi0, ndvi_min, r0[b["B11"]], swir_thr)
    elif guard == "mask":
        if forest0 is None:
            raise ValueError("guard='mask' needs forest0")
        forest0 = np.asarray(forest0, bool)
    else:
        raise ValueError(guard)
    ok = np.isfinite(d) if valid is None else (np.isfinite(d) & valid)
    info = {}
    if threshold is None:
        if method == "mirror":
            threshold, info = mirror_excess_threshold(d[forest0 & ok], excess=excess)
            info["mad_alternative"] = mad_threshold(d[forest0 & ok], k=k, clamp=clamp)[0]
        else:
            threshold, info = mad_threshold(d[forest0 & ok], k=k, clamp=clamp)
    info["guard"] = guard
    info["swir1_max"] = swir_thr
    mask = detect_clearing(d, forest0, threshold, valid=ok, min_px=min_px)
    return {"mask": mask, "dnbr": d, "dndvi": ndvi1 - ndvi0, "ndvi0": ndvi0, "ndvi1": ndvi1,
            "forest0": forest0, "threshold": float(threshold), "threshold_info": info}


def model_change(forest_t0, forest_t1, valid=None, min_px=1):
    m = np.asarray(forest_t0, bool) & ~np.asarray(forest_t1, bool)
    if valid is not None:
        m &= valid
    return remove_small(m, min_px)


def binary_scores(pred, ref, valid=None):
    pred = np.asarray(pred, bool); ref = np.asarray(ref, bool)
    if valid is not None:
        pred = pred[valid]; ref = ref[valid]
    tp = int(np.sum(pred & ref)); fp = int(np.sum(pred & ~ref)); fn = int(np.sum(~pred & ref))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "iou": iou}


def window_scores(flag, win_px, stride):
    """Count of flagged pixels in every win_px x win_px window at `stride`.
    Returns (scores 2D, row starts, col starts). Uses an integral image."""
    f = np.asarray(flag, np.int64)
    ii = np.zeros((f.shape[0] + 1, f.shape[1] + 1), np.int64)
    ii[1:, 1:] = f.cumsum(0).cumsum(1)
    rows = np.arange(0, f.shape[0] - win_px + 1, stride)
    cols = np.arange(0, f.shape[1] - win_px + 1, stride)
    if rows.size == 0 or cols.size == 0:
        raise ValueError("window larger than raster")
    r0, c0 = np.meshgrid(rows, cols, indexing="ij")
    s = ii[r0 + win_px, c0 + win_px] - ii[r0, c0 + win_px] - ii[r0 + win_px, c0] + ii[r0, c0]
    return s, rows, cols


def window_count(flag, r0, c0, h, w):
    r0 = max(0, r0); c0 = max(0, c0)
    return int(np.asarray(flag)[r0:r0 + h, c0:c0 + w].sum())
