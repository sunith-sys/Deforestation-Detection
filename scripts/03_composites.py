"""Phase 3: cloud-masked 10 m median composites over the selected AOI + clear-observation counts."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from src import stac_io, viz  # noqa: E402
from src.grid import utm_bounds_to_lonlat  # noqa: E402
from src.products import aoi_grid, all_windows, composite_path, count_path, save_json  # noqa: E402
from src.rasterio_io import cache_valid, write_tif  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main(keys=None):
    grid = aoi_grid()
    print(f"AOI {config.AOI} ({config.AOI_SOURCE}) -> grid {grid.bounds} shape {grid.shape}")
    report = {}
    for key, win in all_windows().items():
        if keys and key not in keys:
            continue
        ck = {"fv": config.FETCH_VERSION, "bounds": list(grid.bounds), "win": list(win), "bands": config.BANDS,
              "scl": list(config.SCL_MASK_VALUES), "nacq": config.COMPOSITE_MAX_ACQUISITIONS, "cloud": config.MAX_SCENE_CLOUD}
        if cache_valid(composite_path(key), ck) and count_path(key).exists():
            print(f"[{key}] cache valid, skipping fetch")
            from src.products import load_composite
            refl, cnt, _, _, meta = load_composite(key)
        else:
            bbox = utm_bounds_to_lonlat(grid.bounds, grid.epsg)
            items = stac_io.search_s2(bbox, win)
            sel = stac_io.least_cloudy_acquisitions(items, config.COMPOSITE_MAX_ACQUISITIONS)
            print(f"[{key}] {win}: {len(items)} items, using {len(sel)} items "
                  f"({len(stac_io.group_acquisitions(sel))} acquisitions)")
            import hashlib
            import json as _json
            # per-(scene, asset) read cache keyed on grid + fetch version only, so changing the
            # acquisition cap reuses reads already on disk
            rk = {"fv": config.FETCH_VERSION, "bounds": list(grid.bounds), "res": grid.resolution}
            rd = config.DATA_INTERIM / ("reads_" + hashlib.md5(_json.dumps(rk, sort_keys=True).encode()).hexdigest()[:10])
            rd.mkdir(exist_ok=True)
            refl, cnt, meta = stac_io.composite(sel, grid, bands=config.BANDS, resume_dir=rd)
            meta["cache_key"] = ck
            meta["window"] = list(win)
            write_tif(composite_path(key), refl, grid, nodata=np.nan, tags=meta)
            write_tif(count_path(key), cnt, grid, tags={"cache_key": ck})
        n = cnt.size
        hist = {str(k): int((cnt == k).sum()) for k in range(0, 6)}
        hist["6+"] = int((cnt >= 6).sum())
        r = {"window": win, "baselines": meta.get("baselines"), "offsets": meta.get("offsets_applied"),
             "n_acquisitions": meta.get("n_acquisitions"), "dates": meta.get("dates"),
             "clear_obs_hist": hist, "frac_0_or_1_clear": float((cnt <= 1).sum() / n),
             "median_clear_obs": float(np.median(cnt)), "nan_frac": float(np.isnan(refl[0]).mean())}
        report[key] = r
        print(f"[{key}] baselines {r['baselines']} offsets {r['offsets']} | clear obs median {r['median_clear_obs']} | "
              f"pixels with 0-1 clear looks: {100 * r['frac_0_or_1_clear']:.2f}% | hist {hist}")

        b = {nm: i for i, nm in enumerate(config.BANDS)}
        ext = viz.extent_km(grid.transform, grid.shape)
        fig, axs = viz.plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1.15, 1]})
        axs[0].imshow(viz.stretch(refl[[b["B04"], b["B03"], b["B02"]]]), extent=ext)
        axs[0].set_title(f"{key}: 10 m cloud-masked MEDIAN composite, true colour\n{win[0]} .. {win[1]}, "
                         f"{meta.get('n_acquisitions')} acquisitions, baselines {meta.get('baselines')}\n"
                         f"(per-image 2-98% stretch: not radiometrically comparable across dates)", fontsize=9)
        vmax = int(meta.get("n_acquisitions") or cnt.max())
        im = axs[1].imshow(cnt, cmap="viridis", extent=ext, vmin=0, vmax=vmax, interpolation="nearest")
        fig.colorbar(im, ax=axs[1], shrink=0.7, label=f"clear observations (of {vmax} acquisitions)")
        axs[1].set_title(f"Clear-observation count per pixel\n0-1 looks (median effectively fabricated): "
                         f"{100 * r['frac_0_or_1_clear']:.2f}% of AOI", fontsize=9)
        for ax in axs:
            ax.set_xlabel("UTM 20S easting (km)")
        viz.save(fig, config.FIGURES / f"03_composite_{key}.png")
    save_json("composites_report.json", report)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
