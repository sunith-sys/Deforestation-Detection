"""Change-detection guard, thresholding, overlay georeferencing and downsampling."""
import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.change import (binary_scores, detect_clearing, mad_threshold, remove_small,  # noqa: E402
                        spectral_forest, window_scores)
from src.grid import lonlat_to_grid  # noqa: E402
from src.indices import dnbr, nbr, ndvi  # noqa: E402
from src.overlay import block_reduce, to_4326  # noqa: E402


# ---------------------------------------------------------------- silent failure #5
def test_cropland_harvest_not_flagged_but_clearing_is():
    # pixel 0: forest -> bare (clearing). pixel 1: cropland harvest. pixel 2: drying rangeland.
    # pixel 3: water level falls exposing mud.
    nir0 = np.array([0.32, 0.30, 0.22, 0.03]); red0 = np.array([0.03, 0.10, 0.08, 0.02]); sw0 = np.array([0.06, 0.12, 0.16, 0.01])
    nir1 = np.array([0.22, 0.20, 0.20, 0.20]); sw1 = np.array([0.26, 0.28, 0.27, 0.22])
    d = dnbr(nbr(nir0, sw0), nbr(nir1, sw1))
    assert np.all(d < -0.25), "all four drop dNBR as steeply as a clearing"
    forest_t0 = spectral_forest(ndvi(nir0, red0), 0.6)
    flagged = detect_clearing(d, forest_t0, threshold=-0.25)
    assert flagged.tolist() == [True, False, False, False]
    unguarded = np.isfinite(d) & (d < -0.25)
    assert unguarded.sum() == 4, "without the forest-at-t0 guard all four would be 'deforestation'"


def test_guard_mask_shape_mismatch_raises():
    with pytest.raises(ValueError):
        detect_clearing(np.zeros((2, 2)), np.zeros((3, 3), bool), -0.2)


def test_mad_threshold_is_data_dependent():
    rng = np.random.default_rng(0)
    stable_a = rng.normal(0.0, 0.03, 100_000)
    stable_b = rng.normal(-0.05, 0.06, 100_000)   # noisier, drier season
    ta, _ = mad_threshold(np.concatenate([stable_a, np.full(2000, -0.6)]), k=5, clamp=(-0.9, -0.05))
    tb, _ = mad_threshold(np.concatenate([stable_b, np.full(2000, -0.6)]), k=5, clamp=(-0.9, -0.05))
    assert ta == pytest.approx(-0.15, abs=0.01)
    assert tb == pytest.approx(-0.35, abs=0.015)


def test_mad_threshold_reports_clamp():
    t, info = mad_threshold(np.random.default_rng(1).normal(0, 0.2, 10000), k=5, clamp=(-0.45, -0.12))
    assert t == -0.45 and info["clamped"]


def test_remove_small_keeps_threshold_size():
    m = np.zeros((20, 20), bool); m[1:4, 1:4] = True; m[10, 10] = True
    out = remove_small(m, 9)
    assert out[2, 2] and not out[10, 10]


def test_binary_scores_known_answer():
    p = np.array([1, 1, 0, 0, 1], bool); r = np.array([1, 0, 1, 0, 1], bool)
    s = binary_scores(p, r)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["iou"] == pytest.approx(0.5) and s["f1"] == pytest.approx(2 / 3)


def test_window_scores_integral_image():
    f = np.zeros((10, 10), bool); f[6:9, 6:9] = True
    s, rows, cols = window_scores(f, 4, 1)
    i, j = np.unravel_index(np.argmax(s), s.shape)
    assert s.max() == 9 and rows[i] in (5, 6) and cols[j] in (5, 6)


# ---------------------------------------------------------------- silent failure #6 (overlay georeferencing)
def _utm_grid(aoi=(-63.0, -10.0, -62.75, -9.75)):
    return lonlat_to_grid(aoi, 32720, 10)


# Off the zone-20 central meridian (-63) UTM grid north rotates away from true north.
# On the meridian the naive-stretch error is only metres, which is exactly why the bug hides.
OFF_MERIDIAN = (-60.75, -10.0, -60.5, -9.75)


def test_overlay_bounds_match_aoi():
    g = _utm_grid()
    arr = np.ones(g.shape, np.float32)
    out, b = to_4326(arr[::10, ::10], g.transform @ g.transform.scale(10, 10), g.crs)
    (s, w), (n, e) = b
    assert w == pytest.approx(-63.0, abs=0.002) and e == pytest.approx(-62.75, abs=0.002)
    assert s == pytest.approx(-10.0, abs=0.002) and n == pytest.approx(-9.75, abs=0.002)


def _naive_and_reprojected_error(aoi):
    g = _utm_grid(aoi)
    f = 5
    H, W = g.shape[0] // f, g.shape[1] // f
    t = g.transform @ g.transform.scale(f, f)
    arr = np.zeros((H, W), np.float32)
    r, c = int(H * 0.9), int(W * 0.1)   # near the SW corner where UTM grid skew is largest
    arr[r, c] = 1
    x, y = t @ (c + 0.5, r + 0.5)
    lon_true, lat_true = Transformer.from_crs(32720, 4326, always_xy=True).transform(x, y)

    out, b = to_4326(arr, t, g.crs)
    (s, w), (n, e) = b
    rr, cc = np.argwhere(np.nan_to_num(out) > 0)[0]
    lon_ok = w + (cc + 0.5) * (e - w) / out.shape[1]; lat_ok = n - (rr + 0.5) * (n - s) / out.shape[0]
    err_ok = np.hypot((lon_ok - lon_true) * 109_600, (lat_ok - lat_true) * 110_600)
    lon_bad = w + (c + 0.5) * (e - w) / W; lat_bad = n - (r + 0.5) * (n - s) / H
    err_bad = np.hypot((lon_bad - lon_true) * 109_600, (lat_bad - lat_true) * 110_600)
    return err_ok, err_bad, f


def test_point_lands_at_true_location_only_after_reprojection():
    """A single bright pixel must land at its true lat/lon. Stretching the UTM image
    into the lat/lon bounds (no reprojection) misplaces it by ~100+ m off-meridian."""
    err_ok, err_bad, f = _naive_and_reprojected_error(OFF_MERIDIAN)
    assert err_ok < 2 * f * 10
    assert err_bad > 100, f"naive stretch error only {err_bad:.0f} m"
    assert err_bad > 3 * err_ok


def test_reprojection_accurate_on_meridian_too():
    err_ok, err_bad, f = _naive_and_reprojected_error((-63.0, -10.0, -62.75, -9.75))
    assert err_ok < 2 * f * 10
    # on the central meridian the naive error is small - the bug only shows elsewhere
    assert err_bad < 50


# ---------------------------------------------------------------- silent failure #7 (downsampling)
def test_small_clearing_survives_block_max_but_not_mean():
    m = np.zeros((1000, 1000), np.float32)
    m[503:506, 211:214] = 1          # 3x3 px = 0.09 ha clearing
    mx = block_reduce(m, 16, "max")
    mn = block_reduce(m, 16, "mean")
    assert mx.sum() >= 1
    assert (mn >= 0.5).sum() == 0, "block-mean + threshold erases the clearing"


def test_mirror_excess_threshold_not_inflated_by_heavy_tail():
    from src.change import mirror_excess_threshold
    rng = np.random.default_rng(2)
    stable = rng.normal(0.0, 0.03, 300_000)
    loss = rng.uniform(-0.8, -0.1, 60_000)          # heavy, broad loss shoulder (20% of pixels)
    v = np.concatenate([stable, loss])
    t_mirror, _ = mirror_excess_threshold(v, excess=0.9)
    t_mad, info = mad_threshold(v, k=5, clamp=(-0.9, -0.01))
    # stable noise ends ~ -0.1 (3.3 sigma); the MAD rule, inflated by the tail, cuts far deeper
    assert -0.15 < t_mirror < -0.07
    assert t_mad < t_mirror - 0.05
    # and the chosen threshold admits very little stable noise
    assert (stable < t_mirror).mean() < 0.005


# ---------------------------------------------------------------- cache keys (stale-cache bugs)
def test_inpe_cache_name_changes_with_aoi():
    from src.inpe import reference_cache_name
    a = reference_cache_name((-62.5673, -9.547, -62.3133, -9.2948), "2021-08-01", "2025-09-30", [2022, 2023])
    b = reference_cache_name((-63.0, -10.0, -62.75, -9.75), "2021-08-01", "2025-09-30", [2022, 2023])
    c = reference_cache_name((-62.5673, -9.547, -62.3133, -9.2948), "2021-08-01", "2025-09-30", [2023, 2022])
    assert a != b, "same dates, different AOI must not share a cache file"
    assert a == c


def test_prob_cache_key_changes_when_composite_is_rebuilt(tmp_path):
    import os

    from src.infer import prob_cache_key
    ck = tmp_path / "unet_best.pt"; comp = tmp_path / "composite_t1.tif"
    ck.write_bytes(b"model"); comp.write_bytes(b"composite v1")
    k1 = prob_cache_key(ck, comp)
    comp.write_bytes(b"composite v2!")          # rebuilt composite, checkpoint untouched
    st = comp.stat(); os.utime(comp, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert prob_cache_key(ck, comp) != k1
