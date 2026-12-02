"""Phase 2: wide recon and automatic AOI selection from data.

Coarse (60 m) composites over a ~130 km box centred on the default AOI for both
windows -> dNBR -> slide a 0.25 deg window -> score = #pixels with
dNBR < -0.25 AND NDVI_t0 >= 0.6 -> best window becomes the AOI in config.py.
"""
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import config  # noqa: E402
from src import stac_io, viz  # noqa: E402
from src.change import window_count, window_scores  # noqa: E402
from src.grid import grid_from_utm_bounds, lonlat_to_grid, utm_bounds_to_lonlat  # noqa: E402
from src.indices import dnbr, nbr, ndvi  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
RB = ["B02", "B03", "B04", "B08", "B12"]


def recon_grid():
    from pyproj import Transformer
    w, s, e, n = config.DEFAULT_AOI
    cx, cy = Transformer.from_crs(4326, config.WORK_EPSG, always_xy=True).transform((w + e) / 2, (s + n) / 2)
    h = config.RECON_BOX_KM * 1000 / 2
    return grid_from_utm_bounds((cx - h, cy - h, cx + h, cy + h), config.WORK_EPSG, config.RECON_RESOLUTION)


def fetch(grid, key):
    cache = config.DATA_INTERIM / f"recon_{key}_{config.FETCH_VERSION}.npz"
    ck = json.dumps({"bounds": grid.bounds, "res": grid.resolution, "win": config.DATE_WINDOWS[key],
                     "n": config.RECON_MAX_ACQUISITIONS, "fv": config.FETCH_VERSION})
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == ck:
            print(f"[{key}] recon cache hit")
            return z["refl"], z["count"], json.loads(str(z["meta"]))
    bbox = utm_bounds_to_lonlat(grid.bounds, grid.epsg)
    items = stac_io.search_s2(bbox, config.DATE_WINDOWS[key])
    sel = stac_io.least_cloudy_acquisitions(items, config.RECON_MAX_ACQUISITIONS)
    print(f"[{key}] {len(items)} items -> {len(sel)} items in {config.RECON_MAX_ACQUISITIONS} least-cloudy acquisitions")
    refl, cnt, meta = stac_io.coarse_composite(sel, grid, bands=RB)
    np.savez_compressed(cache, refl=refl, count=cnt, meta=json.dumps(meta), key=ck)
    return refl, cnt, meta


def write_aoi_to_config(aoi, source):
    p = config.ROOT / "config.py"
    txt = p.read_text()
    block = (f"# BEGIN AUTO AOI\nAOI = ({aoi[0]:.4f}, {aoi[1]:.4f}, {aoi[2]:.4f}, {aoi[3]:.4f})\n"
             f"AOI_SOURCE = {source!r}\n# END AUTO AOI")
    new = re.sub(r"# BEGIN AUTO AOI.*?# END AUTO AOI", block, txt, flags=re.S)
    if new == txt and block not in txt:
        raise RuntimeError("AOI markers not found in config.py")
    p.write_text(new)


def main():
    grid = recon_grid()
    print("recon grid", grid.bounds, grid.shape, "lon/lat", np.round(utm_bounds_to_lonlat(grid.bounds, grid.epsg), 3))
    r0, c0_, m0 = fetch(grid, "t0")
    r1, c1_, m1 = fetch(grid, "t1")
    print("t0 meta", m0); print("t1 meta", m1)
    b = {k: i for i, k in enumerate(RB)}
    ndvi0 = ndvi(r0[b["B08"]], r0[b["B04"]])
    d = dnbr(nbr(r0[b["B08"]], r0[b["B12"]]), nbr(r1[b["B08"]], r1[b["B12"]]))
    flag_ndvi = (d < config.RECON_DNBR_LOSS) & (ndvi0 >= config.RECON_NDVI_FOREST) & np.isfinite(d)
    # NDVI alone admits green pasture/crops (see synthetic harness). Closed canopy is also dark in
    # SWIR; recon has no B11, so use B12 with a label-free Otsu cut among green pixels.
    from src.change import swir1_forest_threshold
    swir_thr = swir1_forest_threshold(r0[b["B12"]], ndvi0, config.RECON_NDVI_FOREST, rng=(0.0, 0.3))
    flag = flag_ndvi & (r0[b["B12"]] <= swir_thr) if config.RECON_SWIR_GUARD else flag_ndvi
    s_ndvi, _, _ = window_scores(flag_ndvi, int(round(config.RECON_WINDOW_DEG * 111_320 / config.RECON_RESOLUTION)), config.RECON_STRIDE_PX)

    win = int(round(config.RECON_WINDOW_DEG * 111_320 / config.RECON_RESOLUTION))
    scores, rows, cols = window_scores(flag, win, config.RECON_STRIDE_PX)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    best = int(scores[i, j]); br, bc = int(rows[i]), int(cols[j])

    # default box on the recon grid
    dg = lonlat_to_grid(config.DEFAULT_AOI, grid.epsg, grid.resolution)
    dr = int((grid.bounds[3] - dg.bounds[3]) / grid.resolution); dc = int((dg.bounds[0] - grid.bounds[0]) / grid.resolution)
    dscore = window_count(flag, dr, dc, dg.shape[0], dg.shape[1])

    px_ha = (config.RECON_RESOLUTION ** 2) / 1e4
    res = grid.resolution
    best_utm = (grid.bounds[0] + bc * res, grid.bounds[3] - (br + win) * res, grid.bounds[0] + (bc + win) * res, grid.bounds[3] - br * res)
    best_ll = utm_bounds_to_lonlat(best_utm, grid.epsg)
    valid_frac = float(np.isfinite(d[br:br + win, bc:bc + win]).mean())
    report = {
        "best_window_lonlat": best_ll, "best_score_px": best, "best_score_ha": best * px_ha,
        "default_score_px": dscore, "default_score_ha": dscore * px_ha,
        "best_window_valid_fraction": valid_frac, "window_px": win,
        "selection_score": "dNBR<-0.25 & NDVI_t0>=0.6" + (f" & B12_t0<={swir_thr:.3f} (Otsu)" if config.RECON_SWIR_GUARD else ""),
        "brief_ndvi_only_score_of_selected_px": window_count(flag_ndvi, br, bc, win, win),
        "brief_ndvi_only_best_px": int(s_ndvi.max()),
        "brief_ndvi_only_default_px": window_count(flag_ndvi, dr, dc, dg.shape[0], dg.shape[1]),
        "median_window_score_px": float(np.median(scores)),
        "clear_obs_median_t0": float(np.median(c0_)), "clear_obs_median_t1": float(np.median(c1_)),
    }
    print(json.dumps(report, indent=1))
    (config.DATA_PROCESSED / "recon_report.json").write_text(json.dumps(report, indent=1))

    # ----- figures
    ext = viz.extent_km(grid.transform, grid.shape)

    def box(ax, r, c, h, w, color, label):
        x = ext[0] + c * res / 1000; y = ext[3] - (r + h) * res / 1000
        ax.add_patch(Rectangle((x, y), w * res / 1000, h * res / 1000, fill=False, ec=color, lw=2, label=label))

    fig, axs = viz.plt.subplots(1, 2, figsize=(16, 8))
    for ax, r, key, m in ((axs[0], r0, "t0", m0), (axs[1], r1, "t1", m1)):
        ax.imshow(viz.stretch(r[[b["B04"], b["B03"], b["B02"]]]), extent=ext)
        box(ax, br, bc, win, win, "yellow", f"selected AOI (score {best} px)")
        box(ax, dr, dc, dg.shape[0], dg.shape[1], "cyan", f"default box (score {dscore} px)")
        w0, w1 = config.DATE_WINDOWS[key]
        ax.set_title(f"Recon true colour {w0}..{w1}, {config.RECON_RESOLUTION} m median of {m['n_acquisitions']} acquisitions\n"
                     f"(independent 2-98% stretch per panel - NOT comparable radiometrically)", fontsize=9)
        ax.legend(loc="lower left", fontsize=8); ax.set_xlabel("UTM 20S easting (km)")
    viz.save(fig, config.FIGURES / "02_recon_truecolor_with_aoi.png")

    fig, axs = viz.plt.subplots(1, 3, figsize=(21, 7))
    im = axs[0].imshow(d, cmap="RdBu", vmin=-0.6, vmax=0.6, extent=ext); fig.colorbar(im, ax=axs[0], shrink=0.7)
    axs[0].set_title(f"dNBR (NBR t1 - NBR t0), {config.RECON_RESOLUTION} m\n{config.DATE_WINDOWS['t0']} -> {config.DATE_WINDOWS['t1']}", fontsize=9)
    axs[1].imshow(flag, cmap="Reds", extent=ext, interpolation="nearest")
    axs[1].set_title(f"Screen: dNBR < {config.RECON_DNBR_LOSS} AND NDVI_t0 >= {config.RECON_NDVI_FOREST} AND B12_t0 <= {swir_thr:.3f}\n"
                     f"{int(flag.sum())} px = {flag.sum() * px_ha:.0f} ha in whole recon box", fontsize=9)
    sext = [ext[0] + cols[0] * res / 1000, ext[0] + (cols[-1] + win) * res / 1000, ext[2], ext[3]]
    im = axs[2].imshow(scores * px_ha, cmap="magma", extent=[ext[0] + (win / 2) * res / 1000, ext[0] + (cols[-1] + win / 2) * res / 1000,
                                                          ext[3] - (rows[-1] + win / 2) * res / 1000, ext[3] - (win / 2) * res / 1000])
    fig.colorbar(im, ax=axs[2], shrink=0.7, label="flagged ha in window")
    axs[2].set_title("Window score (centre of 0.25 deg window)", fontsize=9)
    del sext
    for ax in axs[:2]:
        box(ax, br, bc, win, win, "lime", "selected"); box(ax, dr, dc, dg.shape[0], dg.shape[1], "cyan", "default")
        ax.legend(loc="lower left", fontsize=8)
    viz.save(fig, config.FIGURES / "02_recon_dnbr_screen.png")

    if best < 0.001 * win * win:
        print(f"!! Best window score {best} px is near zero: the search area shows no detectable clearing. "
              "Move DEFAULT_AOI in config.py. NOT writing AOI.")
        sys.exit(2)
    write_aoi_to_config(best_ll, f"recon: score {best} px ({best * px_ha:.0f} ha) vs default {dscore} px ({dscore * px_ha:.0f} ha)")
    print("AOI written to config.py:", np.round(best_ll, 4))


if __name__ == "__main__":
    main()
