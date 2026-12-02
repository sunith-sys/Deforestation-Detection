"""Synthetic Rondonia-like scene with deliberate confounders. Pure numpy/scipy.

Truth = new clearing of PRIMARY forest between t0 and t1 (mixed pixels count if
cleared fraction >= 0.5). Every other change is a confounder with its own id,
so false positives can be attributed.
"""
import numpy as np
from scipy import ndimage

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
# Representative dry-season surface reflectance endmembers (B02,B03,B04,B08,B11,B12)
EM = {
    "forest":      np.array([0.020, 0.040, 0.025, 0.290, 0.140, 0.055]),
    "bare":        np.array([0.080, 0.110, 0.150, 0.230, 0.330, 0.270]),
    "pasture_grn": np.array([0.040, 0.070, 0.050, 0.310, 0.220, 0.110]),
    "pasture_dry": np.array([0.070, 0.100, 0.125, 0.240, 0.310, 0.230]),
    "crop_grn":    np.array([0.030, 0.070, 0.035, 0.400, 0.210, 0.090]),
    "crop_harv":   np.array([0.075, 0.105, 0.140, 0.220, 0.320, 0.260]),
    "regrowth":    np.array([0.030, 0.060, 0.040, 0.330, 0.190, 0.085]),
    "water":       np.array([0.040, 0.050, 0.030, 0.020, 0.010, 0.006]),
    "mud":         np.array([0.070, 0.090, 0.110, 0.160, 0.210, 0.170]),
    "burn":        np.array([0.030, 0.035, 0.040, 0.110, 0.180, 0.170]),
}
CONF = {0: "none", 1: "new_clearing(truth)", 2: "selective_logging", 3: "drying_rangeland", 4: "cloud_shadow",
        5: "regrowth", 6: "secondary_regrowth_recut", 7: "crop_harvest", 8: "falling_water", 9: "clearing_edge(mixed)",
        10: "haze"}


def _paint(img, mask, em, frac=None):
    if frac is None:
        img[:, mask] = em[:, None]
    else:
        f = frac[mask]
        img[:, mask] = img[:, mask] * (1 - f) + em[:, None] * f


def make_scene(n=768, seed=0, noise=0.006):
    rng = np.random.default_rng(seed)
    F = EM["forest"][:, None, None]
    t0 = np.repeat(F, n, 1).repeat(n, 2).astype(np.float32).copy()
    yy, xx = np.mgrid[:n, :n]
    # canopy texture
    tex = ndimage.gaussian_filter(rng.normal(0, 1, (n, n)), 2)
    t0 *= (1 + 0.06 * tex / tex.std())[None]

    land = np.full((n, n), "forest", dtype=object)
    conf = np.zeros((n, n), np.uint8)

    # ---- river (meander) with water at t0
    cx = n * 0.75 + 40 * np.sin(yy / 55.0) + 15 * np.sin(yy / 13.0)
    river = np.abs(xx - cx) < 5
    river_bank = (np.abs(xx - cx) >= 5) & (np.abs(xx - cx) < 8)
    t0[:, river] = EM["water"][:, None]; land[river] = "water"

    # ---- fishbone: main road (row) + feeder roads every 96 px, lots along feeders
    road_row = n // 2
    lots = np.zeros((n, n), bool)
    for fx in range(48, int(n * 0.62), 96):
        L = rng.integers(n // 4, n // 2 - 20)
        lots |= (np.abs(xx - fx) < 30) & (np.abs(yy - road_row) < L)
    lots |= np.abs(yy - road_row) < 25
    lots &= ~river & ~river_bank

    # split existing lots among pasture (green / dry), crop, regrowth
    lab, nlab = ndimage.label(lots)
    blocks = (yy // 48) * 100 + (xx // 40)
    kind = rng.choice(["pasture_dry", "pasture_grn", "crop_grn", "regrowth", "pasture_dry"], size=blocks.max() + 1,
                      p=[0.40, 0.15, 0.12, 0.13, 0.20])
    lotkind = np.where(lots, kind[blocks], "forest")
    for k in ["pasture_dry", "pasture_grn", "crop_grn", "regrowth"]:
        m = lotkind == k
        t0[:, m] = EM[k][:, None]; land[m] = k

    t1 = t0.copy()
    truth_frac = np.zeros((n, n), np.float32)

    # ---- (1) new clearings: rectangles extending lots into forest, some tiny ones
    forest = land == "forest"
    for _ in range(14):
        h, w = rng.integers(12, 60), rng.integers(12, 60)
        r, c = rng.integers(10, n - 70), rng.integers(10, int(n * 0.66))
        box = np.zeros((n, n), np.float32); box[r:r + h, c:c + w] = 1
        # feathered edge: 1-2 px mixed boundary
        box = ndimage.gaussian_filter(box, 1.0)
        truth_frac = np.maximum(truth_frac, np.where(forest, box, 0))
    for _ in range(10):   # small clearings, 4-6 px across (0.16-0.36 ha)
        s = rng.integers(4, 7); r, c = rng.integers(10, n - 10), rng.integers(10, int(n * 0.66))
        box = np.zeros((n, n), np.float32); box[r:r + s, c:c + s] = 1
        box = ndimage.gaussian_filter(box, 0.6)
        truth_frac = np.maximum(truth_frac, np.where(forest, box, 0))
    # cleared surfaces are heterogeneous: bare, burnt, or felled slash with residual green
    lab_c, _ = ndimage.label(truth_frac > 0.02)
    per = rng.uniform(0.45, 1.0, lab_c.max() + 1)          # completeness of canopy removal per clearing
    kind_c = rng.integers(0, 2, lab_c.max() + 1)
    for v, k in ((0, "bare"), (1, "burn")):
        m = (truth_frac > 0.02) & (kind_c[lab_c] == v)
        _paint(t1, m, EM[k], (truth_frac * per[lab_c]).astype(np.float32))
    truth = truth_frac >= 0.5
    conf[truth] = 1
    conf[(truth_frac > 0.02) & ~truth] = 9

    free = forest & (truth_frac < 0.02)

    def blob(cy, cx_, r, shape=(n, n)):
        return (yy - cy) ** 2 + (xx - cx_) ** 2 < r ** 2

    # ---- (2) selective logging: canopy gaps (15-35% open) + skid trails, inside forest
    for _ in range(6):
        cy, cxx = rng.integers(40, n - 40), rng.integers(40, int(n * 0.66))
        area = blob(cy, cxx, rng.integers(20, 40)) & free
        gaps = area & (ndimage.gaussian_filter(rng.random((n, n)), 1.2) > 0.52)
        frac = np.where(gaps, rng.uniform(0.25, 0.6, (n, n)), 0).astype(np.float32)
        _paint(t1, gaps, EM["bare"], frac)
        conf[gaps & (conf == 0)] = 2
        free &= ~area

    # ---- (3) drying rangeland: green pasture -> dry
    m = land == "pasture_grn"
    t1[:, m] = EM["pasture_dry"][:, None]; conf[m & (conf == 0)] = 3

    # ---- (5) regrowth: dry pasture blocks recovering
    pd = land == "pasture_dry"
    rg = pd & (kind[blocks] == "pasture_dry") & (rng.random(blocks.max() + 1)[blocks] < 0.25)
    _paint(t1, rg, EM["regrowth"], np.full((n, n), 0.8, np.float32)); conf[rg & (conf == 0)] = 5

    # ---- (6) secondary regrowth re-cut (not primary forest)
    rc = (land == "regrowth") & (rng.random(blocks.max() + 1)[blocks] < 0.6)
    t1[:, rc] = EM["bare"][:, None]; conf[rc & (conf == 0)] = 6

    # ---- (7) crop harvest
    ch = land == "crop_grn"
    t1[:, ch] = EM["crop_harv"][:, None]; conf[ch & (conf == 0)] = 7

    # ---- (8) falling water: river narrows, exposing mud
    mud = river & (np.abs(xx - cx) >= 2.5)
    t1[:, mud] = EM["mud"][:, None]; conf[mud & (conf == 0)] = 8

    # ---- (4) residual cloud shadow at t1 over forest (SCL missed it), with diffuse sky light
    sky = np.array([0.012, 0.009, 0.006, 0.004, 0.002, 0.001])[:, None]
    for _ in range(3):
        cy, cxx = rng.integers(60, n - 60), rng.integers(60, n - 60)
        sh = ndimage.gaussian_filter(blob(cy, cxx, rng.integers(25, 45)).astype(np.float32), 3)
        shm = sh > 0.05
        k = (1 - 0.7 * sh[shm])
        t1[:, shm] = t1[:, shm] * k[None] + sky * sh[shm][None]
        conf[shm & (conf == 0)] = 4

    # ---- (10) residual thin haze at t1 (additive, blue-heavy) - SCL misses most haze edges
    cy, cxx = rng.integers(100, n - 100), rng.integers(100, n - 100)
    hz = ndimage.gaussian_filter(blob(cy, cxx, 70).astype(np.float32), 12)
    haze_em = np.array([0.06, 0.05, 0.045, 0.04, 0.02, 0.01])[:, None, None]
    t1 += haze_em * hz[None]
    conf[(hz > 0.15) & (conf == 0)] = 10

    # sensor noise
    t0 += rng.normal(0, noise, t0.shape).astype(np.float32)
    t1 += rng.normal(0, noise, t1.shape).astype(np.float32)
    t0 = np.clip(t0, 0.001, 1).astype(np.float32); t1 = np.clip(t1, 0.001, 1).astype(np.float32)
    return {"t0": t0, "t1": t1, "truth": truth, "confounder": conf, "truth_frac": truth_frac,
            "land_t0": land, "bands": BANDS}


def attribute(pred, scene):
    """Breakdown of false positives / false negatives by confounder id."""
    conf = scene["confounder"]; truth = scene["truth"]
    fp = pred & ~truth; fn = ~pred & truth
    out = {"fp_by_confounder": {}, "fn_by_cause": {}}
    for k, name in CONF.items():
        c = int((fp & (conf == k)).sum())
        if c:
            out["fp_by_confounder"][name] = c
    edge = truth & (scene["truth_frac"] < 0.9)
    out["fn_by_cause"] = {"mixed_edge_pixels": int((fn & edge).sum()), "interior": int((fn & ~edge).sum())}
    # also: how many pixels of each confounder exist and how many flagged
    out["confounder_flag_rate"] = {CONF[k]: f"{int((pred & (conf == k)).sum())}/{int((conf == k).sum())}"
                                   for k in CONF if (conf == k).any()}
    return out
