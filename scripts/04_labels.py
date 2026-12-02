"""Phase 4: Esri 10 m annual land cover -> binary forest mask on the EXACT composite grid."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from src import stac_io, viz  # noqa: E402
from src.grid import utm_bounds_to_lonlat  # noqa: E402
from src.landcover import class_codes, forest_mask, parse_legend  # noqa: E402
from src.products import aoi_grid, all_windows, assert_aligned, composite_path, label_path, save_json  # noqa: E402
from src.rasterio_io import write_tif  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main(only=None):
    grid = aoi_grid()
    bbox = utm_bounds_to_lonlat(grid.bounds, grid.epsg)
    years = stac_io.lulc_available_years(bbox)
    print("Esri io-lulc-annual-v02 years available over AOI:", years)
    import json as _json
    rp = config.DATA_PROCESSED / "labels_report.json"
    report = _json.loads(rp.read_text()) if rp.exists() else {}
    report["available_years"] = years
    classes_by_key = {}
    for key in all_windows():
        if only and key not in only:
            continue
        want = config.LABEL_YEAR[key]
        year = want if want in years else max(y for y in years if y <= want)
        mismatch = year != want
        items = stac_io.search_lulc(bbox, year)
        if not items:
            raise RuntimeError(f"no LULC items for {year}")
        legends = [parse_legend(it.assets["data"].extra_fields) for it in items]
        if any(lg != legends[0] for lg in legends):
            raise RuntimeError("LULC items over the AOI disagree on the legend")
        legend = legends[0]
        fcode = class_codes(legend, config.FOREST_CLASS_NAME)
        cls = stac_io.read_lulc(items, grid)
        forest, valid = forest_mask(cls, legend, config.FOREST_CLASS_NAME)
        out = np.where(valid, forest.astype(np.uint8), 255).astype(np.uint8)
        meta = {"year": year, "requested_year": want, "year_mismatch": mismatch, "forest_codes": fcode,
                "legend": legend, "items": [i.id for i in items]}
        write_tif(label_path(key), out, grid, nodata=255, tags=meta)
        assert_aligned(label_path(key), composite_path(key))   # shape, transform, CRS - raises on any mismatch
        pct = float(forest[valid].mean() * 100)
        names = {c: n for n, cs in legend.items() for c in cs}
        comp = {names.get(int(c), str(c)): round(float((cls == c).mean() * 100), 2) for c in np.unique(cls)}
        report[key] = {"year": year, "requested": want, "year_mismatch": mismatch, "forest_code_from_legend": fcode,
                       "forest_pct": pct, "class_pct": comp, "aligned_with_composite": True}
        classes_by_key[key] = (cls, names)
        print(f"[{key}] label year {year}{' (REQUESTED ' + str(want) + ' - NOT AVAILABLE, using latest)' if mismatch else ''}: "
              f"forest code {fcode} by name, forest {pct:.1f}% | classes {comp} | alignment OK")
        np.save(config.DATA_INTERIM / f"lulc_classes_{key}.npy", cls)

    save_json("labels_report.json", report)
    if not all(label_path(k).exists() for k in all_windows()):
        print("not all label years fetched yet; skipping combined figure")
        return
    for k in all_windows():
        classes_by_key.setdefault(k, None)
    ext = viz.extent_km(grid.transform, grid.shape)
    keys = list(all_windows())
    fig, axs = viz.plt.subplots(1, len(keys) + 1, figsize=(7 * (len(keys) + 1), 7))
    from src.products import load_label
    for ax, key in zip(axs, keys):
        f, v, *_ = load_label(key)
        img = np.where(v, f.astype(float), np.nan)
        ax.imshow(img, cmap="Greens", vmin=-0.2, vmax=1, extent=ext, interpolation="nearest")
        r = report[key]
        ax.set_title(f"Esri forest ('{config.FOREST_CLASS_NAME}', code {r['forest_code_from_legend']} from legend)\n"
                     f"label year {r['year']} for window {key}{' [YEAR MISMATCH]' if r['year_mismatch'] else ''}: "
                     f"{r['forest_pct']:.1f}% forest", fontsize=9)
    f0, v0, *_ = load_label("t0"); f2, v2, *_ = load_label("y2023")
    delta = np.zeros(f0.shape + (3,)); delta[f0 & f2] = (0.2, 0.5, 0.2); delta[f0 & ~f2 & v2] = (1, 0, 0); delta[~f0 & f2 & v0] = (0, 0.6, 1)
    delta[~f0 & ~f2] = (0.9, 0.9, 0.85)
    axs[-1].imshow(delta, extent=ext, interpolation="nearest")
    loss_ha = float((f0 & ~f2 & v0 & v2).sum() * config.RESOLUTION ** 2 / 1e4)
    gain_ha = float((~f0 & f2 & v0 & v2).sum() * config.RESOLUTION ** 2 / 1e4)
    axs[-1].set_title(f"Esri label delta 2021 -> 2023: red = forest lost ({loss_ha:.0f} ha), blue = gained ({gain_ha:.0f} ha)", fontsize=9)
    report["label_delta_2021_2023"] = {"loss_ha": loss_ha, "gain_ha": gain_ha}
    viz.save(fig, config.FIGURES / "04_forest_labels.png")
    save_json("labels_report.json", report)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
