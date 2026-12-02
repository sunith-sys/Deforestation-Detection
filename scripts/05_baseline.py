"""Phase 5: dNBR/dNDVI baseline with a histogram-derived threshold, cross-checked against label deltas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from src import viz  # noqa: E402
from src.change import baseline_detector, binary_scores, otsu_threshold  # noqa: E402
from src.products import aoi_grid, assert_aligned, composite_path, label_path, load_composite, load_label, save_json  # noqa: E402
from src.rasterio_io import write_tif  # noqa: E402

PX_HA = config.RESOLUTION ** 2 / 1e4


def run_pair(k0, k1):
    r0, c0, *_ = load_composite(k0)
    r1, c1, *_ = load_composite(k1)
    valid = (c0 >= config.MIN_CLEAR_OBS) & (c1 >= config.MIN_CLEAR_OBS)
    res = baseline_detector(r0, r1, config.BANDS, valid=valid, k=config.DNBR_MAD_K, clamp=config.DNBR_THRESHOLD_CLAMP,
                            ndvi_min=config.NDVI_FOREST_T0, min_px=config.MIN_CLEARING_PX, guard=config.FOREST_GUARD, method=config.THRESHOLD_METHOD, excess=config.THRESHOLD_EXCESS)
    res["valid"] = valid
    return r0, r1, res


def main():
    grid = aoi_grid()
    for k in ("t1", "y2023"):
        assert_aligned(composite_path("t0"), composite_path(k))
    report = {}
    b = {n: i for i, n in enumerate(config.BANDS)}

    # ---------------- primary: t0 -> t1 (2021 -> 2025)
    r0, r1, res = run_pair("t0", "t1")
    ti = res["threshold_info"]
    f0 = res["forest0"] & res["valid"]
    otsu = otsu_threshold(res["dnbr"][f0], rng=(-1, 0.5))
    ha = float(res["mask"].sum() * PX_HA)
    report["t0_t1"] = {"threshold": res["threshold"], "threshold_info": ti, "otsu_reference": otsu,
                       "flagged_ha": ha, "valid_frac": float(res["valid"].mean()),
                       "t0_forest_spectral_ha": float(f0.sum() * PX_HA)}
    print(f"2021->2025: threshold {res['threshold']:.3f} ({ti.get('method', 'mad')}, mode {ti.get('mode', float('nan')):.3f}, "
          f"MAD k={config.DNBR_MAD_K} alternative {ti.get('mad_alternative', float('nan')):.3f}, "
          f"clamped={ti['clamped']}; Otsu ref {otsu:.3f}; SWIR1 guard <= {ti['swir1_max']:.3f}) -> flagged {ha:.1f} ha")
    write_tif(config.DATA_PROCESSED / "baseline_change_t0_t1.tif", res["mask"].astype(np.uint8), grid, tags=report["t0_t1"])
    write_tif(config.DATA_PROCESSED / "dnbr_t0_t1.tif", res["dnbr"], grid, nodata=np.nan)
    np.save(config.DATA_INTERIM / "baseline_forest0_t0.npy", res["forest0"])

    # ---------------- guard validation against Esri 2021 classes (does NOT feed the detector)
    cls = np.load(config.DATA_INTERIM / "lulc_classes_t0.npy")
    import json
    import rasterio
    with rasterio.open(label_path("t0")) as src:
        legend = json.loads(src.tags()["meta"])["legend"]
    names = {c: n for n, cs in legend.items() for c in cs}
    gv = {}
    for c in np.unique(cls):
        m = (cls == c) & res["valid"]
        if m.sum() > 1000:
            gv[names.get(int(c), str(c))] = round(float(res["forest0"][m].mean() * 100), 1)
    report["spectral_guard_pass_rate_by_esri2021_class_pct"] = gv
    print("spectral forest guard pass-rate by Esri 2021 class (%):", gv)

    # ---------------- cross-check: 2021 -> 2023, same years as the labels
    _, _, res23 = run_pair("t0", "y2023")
    L0, V0, *_ = load_label("t0"); L2, V2, *_ = load_label("y2023")
    lv = V0 & V2 & res23["valid"]
    label_loss = L0 & ~L2 & lv
    base23 = res23["mask"] & lv
    s = binary_scores(base23, label_loss)
    # persistence-filtered label loss (1-px label flicker is a known artefact of annual products)
    from src.change import remove_small
    label_loss_f = remove_small(label_loss, config.MIN_CLEARING_PX)
    s_f = binary_scores(base23, label_loss_f)
    report["cross_check_2021_2023"] = {
        "baseline_threshold": res23["threshold"], "baseline_flagged_ha": float(base23.sum() * PX_HA),
        "esri_label_loss_ha": float(label_loss.sum() * PX_HA),
        "esri_label_loss_ha_min_cluster": float(label_loss_f.sum() * PX_HA),
        "ratio_baseline_over_label": float(base23.sum() / max(label_loss.sum(), 1)),
        "pixel_agreement_vs_label_loss": s, "pixel_agreement_vs_label_loss_min_cluster": s_f,
    }
    cc = report["cross_check_2021_2023"]
    print(f"2021->2023 cross-check: baseline {cc['baseline_flagged_ha']:.1f} ha vs Esri label loss {cc['esri_label_loss_ha']:.1f} ha "
          f"({cc['esri_label_loss_ha_min_cluster']:.1f} ha in clusters >= {config.MIN_CLEARING_PX} px); ratio {cc['ratio_baseline_over_label']:.2f}; "
          f"pixel IoU {s['iou']:.3f} (P {s['precision']:.2f} R {s['recall']:.2f}); vs clustered: IoU {s_f['iou']:.3f}")
    ratio = cc["ratio_baseline_over_label"]
    if ratio > 10 or ratio < 0.1:
        print("!! ORDER-OF-MAGNITUDE DISAGREEMENT between baseline and label deltas - investigate before trusting either")
    alt = baseline_detector(load_composite("t0")[0], load_composite("y2023")[0], config.BANDS, valid=res23["valid"],
                            k=config.DNBR_MAD_K, clamp=config.DNBR_THRESHOLD_CLAMP, ndvi_min=config.NDVI_FOREST_T0,
                            min_px=config.MIN_CLEARING_PX, guard=config.FOREST_GUARD, method="mad")
    sa = binary_scores(alt["mask"] & lv, label_loss)
    report["cross_check_2021_2023"]["mad_alternative"] = {"threshold": alt["threshold"], "flagged_ha": float((alt["mask"] & lv).sum() * PX_HA), **sa}
    print(f"  (MAD alternative threshold {alt['threshold']:.3f}: {report['cross_check_2021_2023']['mad_alternative']['flagged_ha']:.1f} ha, IoU {sa['iou']:.3f} P {sa['precision']:.2f} R {sa['recall']:.2f})")
    write_tif(config.DATA_PROCESSED / "baseline_change_t0_y2023.tif", res23["mask"].astype(np.uint8), grid, tags=cc)

    # where do they disagree? label-loss pixels the baseline misses, by baseline dNBR
    miss = label_loss & ~base23
    report["cross_check_2021_2023"]["label_loss_missed_by_baseline_dnbr_median"] = float(np.nanmedian(res23["dnbr"][miss])) if miss.any() else None
    report["cross_check_2021_2023"]["label_loss_missed_spectral_forest0_frac"] = float(res23["forest0"][miss].mean()) if miss.any() else None
    fpos = base23 & ~label_loss
    report["cross_check_2021_2023"]["baseline_not_in_label_loss_esri2023_class_pct"] = {
        names.get(int(c), str(c)): round(float((np.load(config.DATA_INTERIM / "lulc_classes_y2023.npy")[fpos] == c).mean() * 100), 1)
        for c in np.unique(np.load(config.DATA_INTERIM / "lulc_classes_y2023.npy")[fpos])} if fpos.any() else {}
    print("  baseline-only pixels by Esri 2023 class (%):", report["cross_check_2021_2023"]["baseline_not_in_label_loss_esri2023_class_pct"])
    print("  label-loss pixels missed by baseline: median dNBR", report["cross_check_2021_2023"]["label_loss_missed_by_baseline_dnbr_median"],
          "| frac passing spectral forest guard", report["cross_check_2021_2023"]["label_loss_missed_spectral_forest0_frac"])

    # ---------------- figures
    ext = viz.extent_km(grid.transform, grid.shape)
    w0, w1 = config.DATE_WINDOWS["t0"], config.DATE_WINDOWS["t1"]
    fig, ax = viz.plt.subplots(figsize=(10, 5.5))
    v = res["dnbr"][f0]; v = v[np.isfinite(v)]
    ax.hist(v, bins=300, range=(-1, 0.5), color="#4c72b0", log=True)
    ax.axvline(res["threshold"], color="r", lw=2, label=f"chosen threshold {res['threshold']:.3f} ({ti.get('method')}: >=90% of pixels below are change, vs mirrored stable mode)")
    ax.axvline(ti.get("mad_alternative", np.nan), color="purple", ls="-.", label=f"median - {config.DNBR_MAD_K} robust sigma (conservative alt.) {ti.get('mad_alternative', np.nan):.3f}")
    ax.axvline(otsu, color="orange", ls="--", label=f"Otsu (reference only) {otsu:.3f}")
    ax.axvline(ti.get("mode", np.nan), color="k", ls=":", label=f"stable mode {ti.get('mode', np.nan):.3f}")
    ax.set_xlabel("dNBR = NBR(t1) - NBR(t0)"); ax.set_ylabel("pixels (log)")
    ax.set_title(f"dNBR histogram over spectral t0-forest pixels in AOI, {w0[0]}..{w0[1]} -> {w1[0]}..{w1[1]}\n"
                 f"{len(v):,} px; {int((v < res['threshold']).sum()):,} below threshold (before forest-guard/min-size filtering)", fontsize=9)
    ax.legend(fontsize=8)
    viz.save(fig, config.FIGURES / "05_dnbr_histogram.png")

    fig, axs = viz.plt.subplots(2, 2, figsize=(16, 16))
    im = axs[0, 0].imshow(res["dnbr"], cmap="RdBu", vmin=-0.6, vmax=0.6, extent=ext); fig.colorbar(im, ax=axs[0, 0], shrink=0.7)
    axs[0, 0].set_title("dNBR 2021 -> 2025 (10 m)", fontsize=10)
    im = axs[0, 1].imshow(res["dndvi"], cmap="RdBu", vmin=-0.5, vmax=0.5, extent=ext); fig.colorbar(im, ax=axs[0, 1], shrink=0.7)
    axs[0, 1].set_title("dNDVI 2021 -> 2025", fontsize=10)
    axs[1, 0].imshow(np.where(res["valid"], res["forest0"], np.nan), cmap="Greens", vmin=-0.3, vmax=1, extent=ext, interpolation="nearest")
    axs[1, 0].set_title(f"Spectral t0-forest guard (NDVI>={config.NDVI_FOREST_T0} & B11<={ti['swir1_max']:.3f}); white = no / invalid", fontsize=10)
    rgb1 = viz.stretch(r1[[b["B04"], b["B03"], b["B02"]]])
    axs[1, 1].imshow(rgb1, extent=ext)
    ov = np.zeros(res["mask"].shape + (4,)); ov[res["mask"]] = (1, 0, 0.6, 1)
    axs[1, 1].imshow(ov, extent=ext, interpolation="nearest")
    axs[1, 1].set_title(f"Baseline change mask (magenta) on 2025 true colour\n{ha:.1f} ha flagged, threshold {res['threshold']:.3f}", fontsize=10)
    viz.save(fig, config.FIGURES / "05_baseline_change.png")

    fig, axs = viz.plt.subplots(1, 2, figsize=(16, 8))
    ov = np.zeros(lv.shape + (3,)) + 0.92
    ov[base23 & label_loss] = (0, 0.7, 0); ov[base23 & ~label_loss] = (1, 0, 0.6); ov[~base23 & label_loss] = (0, 0.3, 1)
    axs[0].imshow(ov, extent=ext, interpolation="nearest")
    axs[0].set_title(f"2021->2023 cross-check: green both, magenta baseline only, blue Esri label loss only\n"
                     f"baseline {cc['baseline_flagged_ha']:.0f} ha vs label {cc['esri_label_loss_ha']:.0f} ha, pixel IoU {s['iou']:.2f}", fontsize=9)
    axs[1].bar(["baseline dNBR\n2021->2023", "Esri label loss\n2021->2023", f"Esri loss\nclusters>={config.MIN_CLEARING_PX}px", "baseline dNBR\n2021->2025"],
               [cc["baseline_flagged_ha"], cc["esri_label_loss_ha"], cc["esri_label_loss_ha_min_cluster"], ha], color=["#c44e52", "#4c72b0", "#8172b2", "#dd8452"])
    axs[1].set_ylabel("hectares"); axs[1].set_title("Two independent, imperfect loss estimates", fontsize=10)
    viz.save(fig, config.FIGURES / "05_crosscheck_labels.png")
    save_json("baseline_report.json", report)


if __name__ == "__main__":
    main()
