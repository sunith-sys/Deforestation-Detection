"""Phase 9: change from the U-Net (two segmentations) vs the dNBR baseline, on the held-out
GEOGRAPHIC test blocks only, scored on the CHANGE class (accuracy is meaningless here).

References (both imperfect, reported separately):
  R1  Esri label loss 2021->2023 (year-matched; but the U-Net was distilled from Esri, so R1 favours it)
  R2  INPE PRODES (or DETER fallback) clear-cut polygons, 2021->2025 (independent of both methods)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import rasterio  # noqa: E402

import config  # noqa: E402
from src import inpe, viz  # noqa: E402
from src.change import baseline_detector, binary_scores, model_change  # noqa: E402
from src.grid import utm_bounds_to_lonlat  # noqa: E402
from src.infer import device, load_model, normalise, predict_scene, prob_cache_path  # noqa: E402
from src.products import aoi_grid, load_composite, load_label, save_json  # noqa: E402
from src.rasterio_io import write_tif  # noqa: E402
from src.tiling import split_pixel_mask  # noqa: E402

PX_HA = config.RESOLUTION ** 2 / 1e4


def probs(model, mean, std, key):
    cache = prob_cache_path(key)
    if cache.exists():
        return np.load(cache)
    r, *_ = load_composite(key)
    x, _ = normalise(r, mean, std)
    p = predict_scene(model, x, dev=device())
    np.save(cache, p)
    return p


def legend_names(key):
    with rasterio.open(config.DATA_PROCESSED / f"forest_label_{key}.tif") as src:
        lg = json.loads(src.tags()["meta"])["legend"]
    return {c: n for n, cs in lg.items() for c in cs}


def class_breakdown(mask, cls, names):
    if not mask.any():
        return {}
    v, c = np.unique(cls[mask], return_counts=True)
    return {names.get(int(a), str(a)): round(100 * float(b) / mask.sum(), 1) for a, b in zip(v, c)}


def main():
    grid = aoi_grid()
    split = np.load(config.DATA_PROCESSED / "split_tiles.npy")
    test = split_pixel_mask(split, config.TILE, grid.shape, "test")
    model, mean, std, ck = load_model()
    p = {k: probs(model, mean, std, k) for k in ("t0", "y2023", "t1")}
    cnt = {k: load_composite(k)[1] for k in p}
    valid = {k: cnt[k] >= config.MIN_CLEAR_OBS for k in p}
    F = {k: p[k] > 0.5 for k in p}

    r0, *_ = load_composite("t0"); r1, *_ = load_composite("t1"); r23, *_ = load_composite("y2023")
    L0, V0, *_ = load_label("t0"); L2, V2, *_ = load_label("y2023")
    names23 = legend_names("y2023"); names21 = legend_names("t0")
    cls23 = np.load(config.DATA_INTERIM / "lulc_classes_y2023.npy"); cls21 = np.load(config.DATA_INTERIM / "lulc_classes_t0.npy")

    def methods(rA, rB, kA, kB):
        v = valid[kA] & valid[kB]
        out = {}
        b = baseline_detector(rA, rB, config.BANDS, valid=v, k=config.DNBR_MAD_K, clamp=config.DNBR_THRESHOLD_CLAMP,
                              ndvi_min=config.NDVI_FOREST_T0, min_px=config.MIN_CLEARING_PX, guard=config.FOREST_GUARD, method=config.THRESHOLD_METHOD, excess=config.THRESHOLD_EXCESS)
        out["dNBR baseline (spectral guard)"] = b["mask"]
        out["U-Net change (forest t0 & non-forest t1)"] = model_change(F[kA], F[kB], v, config.MIN_CLEARING_PX)
        bh = baseline_detector(rA, rB, config.BANDS, valid=v, k=config.DNBR_MAD_K, clamp=config.DNBR_THRESHOLD_CLAMP,
                               min_px=config.MIN_CLEARING_PX, guard="mask", forest0=F[kA], threshold=b["threshold"])
        out["hybrid: dNBR (same threshold) + U-Net t0-forest guard"] = bh["mask"]
        return out, v, b

    rows = []
    report = {"model_epoch": ck["epoch"], "model_val_iou": ck["val_iou"]}

    # ---- R1: 2021 -> 2023 vs Esri label loss
    m23, v23, _ = methods(r0, r23, "t0", "y2023")
    ev = test & v23 & V0 & V2
    ref1 = L0 & ~L2
    report["R1_ref_ha_test"] = float((ref1 & ev).sum() * PX_HA)
    for name, m in m23.items():
        s = binary_scores(m, ref1, ev)
        rows.append({"period": "2021->2023", "reference": "Esri label loss (R1)", "method": name, **s,
                     "flagged_ha_test": float((m & ev).sum() * PX_HA), "ref_ha_test": report["R1_ref_ha_test"]})
        report.setdefault("R1_fp_by_esri2023_class", {})[name] = class_breakdown(m & ~ref1 & ev, cls23, names23)
        report.setdefault("R1_fp_by_esri2021_class", {})[name] = class_breakdown(m & ~ref1 & ev, cls21, names21)

    # ---- R2: 2021 -> 2025 vs INPE
    m25, v25, b25 = methods(r0, r1, "t0", "t1")
    bbox = utm_bounds_to_lonlat(grid.bounds, grid.epsg)
    try:
        ref = inpe.reference(grid, bbox, "2021-08-01", "2025-09-30", [2022, 2023, 2024, 2025])
        ref2, degr = ref["clearcut"], ref["degradation"]
        report["R2_source"] = ref["source"]; report["R2_classes"] = ref["classes"]
        np.save(config.DATA_INTERIM / "inpe_clearcut.npy", ref2); np.save(config.DATA_INTERIM / "inpe_degradation.npy", degr)
    except Exception as e:  # noqa: BLE001
        print("!! INPE reference unavailable:", e)
        ref2 = None
        report["R2_source"] = f"unavailable: {e}"
    ev2 = test & v25
    if ref2 is not None:
        report["R2_ref_ha_test"] = float((ref2 & ev2).sum() * PX_HA)
        for name, m in m25.items():
            s = binary_scores(m, ref2, ev2)
            rows.append({"period": "2021->2025", "reference": f"INPE ({report['R2_source'].split()[0]}) (R2)", "method": name, **s,
                         "flagged_ha_test": float((m & ev2).sum() * PX_HA), "ref_ha_test": report["R2_ref_ha_test"]})
            fp = m & ~ref2 & ev2
            report.setdefault("R2_fp_by_esri2023_class", {})[name] = class_breakdown(fp, cls23, names23)
            report.setdefault("R2_fp_in_inpe_degradation_pct", {})[name] = round(100 * float((fp & degr).sum()) / max(fp.sum(), 1), 1)
    for name, m in m25.items():
        report.setdefault("full_aoi_flagged_ha_2021_2025", {})[name] = float(m.sum() * PX_HA)
        write_tif(config.DATA_PROCESSED / f"change_{name.split()[0].replace('-', '').replace(':', '').lower()}_t0_t1.tif",
                  m.astype(np.uint8), grid)
    np.save(config.DATA_INTERIM / "unet_change_t0_t1.npy", m25["U-Net change (forest t0 & non-forest t1)"])

    # ---- table
    hdr = "| period | reference | method | IoU | F1 | precision | recall | flagged ha | ref ha |\n|---|---|---|---|---|---|---|---|---|\n"
    lines = [f"| {r['period']} | {r['reference']} | {r['method']} | {r['iou']:.3f} | {r['f1']:.3f} | {r['precision']:.3f} | "
             f"{r['recall']:.3f} | {r['flagged_ha_test']:.1f} | {r['ref_ha_test']:.1f} |" for r in rows]
    table = hdr + "\n".join(lines)
    (config.DATA_PROCESSED / "comparison_table.md").write_text(
        "Change-class scores on held-out GEOGRAPHIC test blocks only.\n\n" + table + "\n")
    print(table)
    report["rows"] = rows
    print(json.dumps({k: v for k, v in report.items() if "fp" in k.lower()}, indent=1))
    save_json("change_compare_report.json", report)

    # ---- figures: confusion with mimics + test-region panel
    fig, axs = viz.plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
    for ax, key, title in ((axs[0], "R1_fp_by_esri2023_class", "R1 (2021->2023): false positives by Esri 2023 class"),
                           (axs[1], "R2_fp_by_esri2023_class", "R2 (2021->2025): false positives by Esri 2023 class")):
        d = report.get(key, {})
        cl = sorted({c for v in d.values() for c in v})
        w = 0.8 / max(len(d), 1)
        for i, (meth, br) in enumerate(d.items()):
            ax.bar(np.arange(len(cl)) + i * w, [br.get(c, 0) for c in cl], w, label=meth)
        ax.set_xticks(np.arange(len(cl)) + 0.4 - w / 2); ax.set_xticklabels(cl, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("% of method's FP pixels"); ax.set_title(title, fontsize=10); ax.legend(fontsize=7)
    viz.save(fig, config.FIGURES / "09_false_positive_confusion.png")

    ys, xs = np.where(test)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    b = {n: i for i, n in enumerate(config.BANDS)}
    fig, axs = viz.plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
    rgb = viz.shared_stretch([r0[[b["B04"], b["B03"], b["B02"]], y0:y1, x0:x1], r1[[b["B04"], b["B03"], b["B02"]], y0:y1, x0:x1]])
    axs[0, 0].imshow(rgb[0]); axs[0, 0].set_title("2021 composite (shared stretch with 2025)", fontsize=9)
    axs[0, 1].imshow(rgb[1]); axs[0, 1].set_title("2025 composite", fontsize=9)
    axs[0, 2].imshow(np.where(test[y0:y1, x0:x1], 0.9, 0.4), cmap="gray", vmin=0, vmax=1)
    if ref2 is not None:
        o = np.zeros((y1 - y0, x1 - x0, 4)); o[ref2[y0:y1, x0:x1]] = (1, 0.5, 0, 1); axs[0, 2].imshow(o, interpolation="nearest")
    axs[0, 2].set_title(f"R2 reference: {report['R2_source'][:60]} (orange); test blocks light", fontsize=9)
    for ax, (name, m) in zip(axs[1], m25.items()):
        o = np.zeros((y1 - y0, x1 - x0, 3)) + np.where(test[y0:y1, x0:x1], 0.92, 0.6)[..., None]
        mm = m[y0:y1, x0:x1]
        if ref2 is not None:
            rr = ref2[y0:y1, x0:x1]
            o[mm & rr] = (0, 0.7, 0); o[mm & ~rr] = (1, 0, 0.6); o[~mm & rr] = (0, 0.3, 1)
            r = [x for x in rows if x["method"] == name and x["period"] == "2021->2025"][0]
            ax.set_title(f"{name}\nvs INPE: green TP, magenta FP, blue FN | test IoU {r['iou']:.3f}", fontsize=9)
        else:
            o[mm] = (1, 0, 0.6); ax.set_title(name, fontsize=9)
        ax.imshow(o, interpolation="nearest")
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Phase 9: 2021 -> 2025 change, bounding box of geographic TEST blocks (dark = not test, not scored)")
    viz.save(fig, config.FIGURES / "09_change_comparison_test_region.png")


if __name__ == "__main__":
    main()
