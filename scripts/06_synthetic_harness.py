"""Phase 6: run the REAL baseline detector over a synthetic scene with confounders."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import config  # noqa: E402
from src import viz  # noqa: E402
from src.change import baseline_detector, binary_scores  # noqa: E402
from src.synthetic import CONF, attribute, make_scene  # noqa: E402


def run(seed=0, guard=config.FOREST_GUARD, method=config.THRESHOLD_METHOD, excess=config.THRESHOLD_EXCESS):
    sc = make_scene(seed=seed)
    res = baseline_detector(sc["t0"], sc["t1"], sc["bands"], k=config.DNBR_MAD_K, clamp=config.DNBR_THRESHOLD_CLAMP,
                            ndvi_min=config.NDVI_FOREST_T0, min_px=config.MIN_CLEARING_PX, guard=guard, method=method, excess=excess)
    return sc, res, binary_scores(res["mask"], sc["truth"]), attribute(res["mask"], sc)


def main():
    out = {}
    for seed in (0, 1, 2):
        row = {}
        for guard in ("none", "ndvi", "ndvi+swir1"):
            if guard == "none":
                sc, res, _, _ = run(seed, "ndvi")
                m = np.isfinite(res["dnbr"]) & (res["dnbr"] < res["threshold"])
                s, a = binary_scores(m, sc["truth"]), attribute(m, sc)
            else:
                sc, res, s, a = run(seed, guard)
            row[guard] = {"threshold": res["threshold"], "swir1_max": res["threshold_info"].get("swir1_max"),
                          "scores": s, "attribution": a}
            print(f"seed {seed} guard={guard:11s} thr={res['threshold']:.3f} P={s['precision']:.3f} "
                  f"R={s['recall']:.3f} IoU={s['iou']:.3f}  FP: {a['fp_by_confounder']}  FN: {a['fn_by_cause']}")
            if seed == 0 and guard == config.FOREST_GUARD:
                s0 = (sc, res, s, a)
        out[f"seed{seed}"] = row
    ious = [v[config.FOREST_GUARD]["scores"]["iou"] for v in out.values()]
    if min(ious) > 0.95:
        print("!! IoU > 0.95 on every seed: the synthetic test is too easy - make it harder")
    (config.DATA_PROCESSED / "synthetic_report.json").write_text(json.dumps(out, indent=1, default=float))

    sc, res, s, a = s0
    fig, axs = viz.plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
    both = viz.shared_stretch([sc["t0"][[2, 1, 0]], sc["t1"][[2, 1, 0]]])
    axs[0, 0].imshow(both[0]); axs[0, 0].set_title("Synthetic t0 true colour (shared stretch)")
    axs[0, 1].imshow(both[1]); axs[0, 1].set_title("Synthetic t1 true colour (shared stretch)")
    cmap = ListedColormap(["#ffffff", "#d62728", "#8c564b", "#bcbd22", "#7f7f7f", "#2ca02c", "#9467bd", "#ff7f0e",
                           "#1f77b4", "#e377c2", "#17becf"])
    axs[0, 2].imshow(sc["confounder"], cmap=cmap, vmin=-0.5, vmax=10.5, interpolation="nearest")
    axs[0, 2].set_title("Confounder map (truth = red)")
    from matplotlib.patches import Patch
    axs[0, 2].legend(handles=[Patch(color=cmap(k), label=v) for k, v in CONF.items() if k], fontsize=7, loc="lower left")
    im = axs[1, 0].imshow(res["dnbr"], cmap="RdBu", vmin=-0.7, vmax=0.7); fig.colorbar(im, ax=axs[1, 0], shrink=0.7)
    axs[1, 0].set_title(f"dNBR, data-driven threshold {res['threshold']:.3f}")
    ov = np.zeros(sc["truth"].shape + (3,))
    ov[sc["truth"] & res["mask"]] = (0, 0.8, 0); ov[~sc["truth"] & res["mask"]] = (1, 0, 0); ov[sc["truth"] & ~res["mask"]] = (0, 0.3, 1)
    axs[1, 1].imshow(ov, interpolation="nearest")
    axs[1, 1].set_title(f"Detector vs truth: green TP, red FP, blue FN\nP={s['precision']:.2f} R={s['recall']:.2f} IoU={s['iou']:.2f}")
    fps = a["fp_by_confounder"]
    axs[1, 2].barh(list(fps.keys()) or ["none"], list(fps.values()) or [0], color="#d62728")
    axs[1, 2].set_title("False-positive pixels by confounder (seed 0)")
    for ax in axs.flat[:5]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Phase 6 synthetic confounder harness - real baseline detector (forest-at-t0 guard + MAD dNBR threshold)")
    viz.save(fig, config.FIGURES / "06_synthetic_harness.png")


if __name__ == "__main__":
    main()
