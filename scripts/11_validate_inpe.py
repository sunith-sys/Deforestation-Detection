"""Phase 11: validate baseline and U-Net change against INPE PRODES (preferred) or DETER over the WHOLE AOI.
(Phase 9 scores the held-out test blocks only; this is the wider sanity check.)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from scipy import ndimage  # noqa: E402

import config  # noqa: E402
from src import inpe, viz  # noqa: E402
from src.change import binary_scores  # noqa: E402
from src.grid import utm_bounds_to_lonlat  # noqa: E402
from src.products import aoi_grid, load_composite, save_json  # noqa: E402

PX_HA = config.RESOLUTION ** 2 / 1e4


def main():
    grid = aoi_grid()
    bbox = utm_bounds_to_lonlat(grid.bounds, grid.epsg)
    # retry PRODES fresh (it was down earlier); fall back to the cached DETER pull
    prodes = None
    try:
        feats = inpe.fetch_prodes(bbox, [2022, 2023, 2024, 2025])
        prodes = {"clearcut": inpe.rasterize_features(feats, grid) > 0, "source": "PRODES yearly_deforestation 2022-2025",
                  "n": len(feats), "by_year": {}}
        for y in (2022, 2023, 2024, 2025):
            fy = [f for f in feats if int(f["properties"].get("year", 0)) == y]
            prodes["by_year"][y] = float((inpe.rasterize_features(fy, grid) > 0).sum() * PX_HA)
        print("PRODES available:", len(feats), "polygons;", prodes["by_year"])
    except Exception as e:  # noqa: BLE001
        print("PRODES still unavailable:", str(e)[:200])
    ref = inpe.reference(grid, bbox, "2021-08-01", "2025-09-30", [2022, 2023, 2024, 2025])
    refs = {}
    if prodes:
        refs["PRODES"] = prodes["clearcut"]
    refs[ref["source"].split()[0]] = ref["clearcut"]
    print("reference used:", ref["source"], ref["classes"])

    _, c0, *_ = load_composite("t0"); _, c1, *_ = load_composite("t1")
    valid = (c0 >= config.MIN_CLEAR_OBS) & (c1 >= config.MIN_CLEAR_OBS)
    with rasterio.open(config.DATA_PROCESSED / "baseline_change_t0_t1.tif") as src:
        base = src.read(1).astype(bool)
    unet = np.load(config.DATA_INTERIM / "unet_change_t0_t1.npy")
    methods = {"dNBR baseline": base, "U-Net change": unet}
    rep = {"reference_sources": list(refs), "deter_classes": ref["classes"]}
    for rn, R in refs.items():
        rep[rn] = {"ref_ha": float((R & valid).sum() * PX_HA)}
        for mn, M in methods.items():
            s = binary_scores(M, R, valid)
            # object-level: fraction of reference polygons (connected components) hit by >= 1 detected pixel
            lab, nlab = ndimage.label(R)
            hit = np.unique(lab[M & (lab > 0)])
            big = np.bincount(lab.ravel())[1:] * PX_HA
            obj_recall = len(hit) / max(nlab, 1)
            obj_recall_3ha = float(np.isin(np.arange(1, nlab + 1)[big >= 3], hit).mean()) if (big >= 3).any() else None
            labm, nm = ndimage.label(M)
            mhit = np.unique(labm[R & (labm > 0)])
            obj_prec = len(mhit) / max(nm, 1)
            rep[rn][mn] = {**s, "flagged_ha": float((M & valid).sum() * PX_HA), "object_recall": obj_recall,
                           "object_recall_ref_ge_3ha": obj_recall_3ha, "object_precision": obj_prec,
                           "n_ref_objects": int(nlab), "n_detected_objects": int(nm)}
            print(f"{rn:7s} {mn:14s}: pixel IoU {s['iou']:.3f} P {s['precision']:.3f} R {s['recall']:.3f} | "
                  f"objects: recall {obj_recall:.2f} (ref>=3ha: {obj_recall_3ha}), precision {obj_prec:.2f} | "
                  f"flagged {rep[rn][mn]['flagged_ha']:.0f} ha vs ref {rep[rn]['ref_ha']:.0f} ha")
    if prodes:
        rep["PRODES_by_year_ha"] = prodes["by_year"]

    r0, *_ = load_composite("t0"); r1, *_ = load_composite("t1")
    b = {n: i for i, n in enumerate(config.BANDS)}
    ext = viz.extent_km(grid.transform, grid.shape)
    R = list(refs.values())[0]; rn = list(refs)[0]
    fig, axs = viz.plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
    for ax, (mn, M) in zip(axs, methods.items()):
        ax.imshow(viz.stretch(r1[[b["B04"], b["B03"], b["B02"]]]), extent=ext, alpha=0.55)
        o = np.zeros(M.shape + (4,))
        o[M & R] = (0, 0.8, 0, 1); o[M & ~R] = (1, 0, 0.6, 1); o[~M & R] = (0, 0.4, 1, 1)
        ax.imshow(o, extent=ext, interpolation="nearest")
        s = rep[rn][mn]
        ax.set_title(f"{mn} 2021->2025 vs {ref['source'] if rn != 'PRODES' else prodes['source']}\n"
                     f"green both, magenta method only, blue reference only | whole-AOI pixel IoU {s['iou']:.3f}, "
                     f"object recall {s['object_recall']:.2f}", fontsize=9)
    viz.save(fig, config.FIGURES / "11_validation_inpe.png")
    save_json("inpe_validation_report.json", rep)


if __name__ == "__main__":
    main()
