"""Phase 7: tile the AOI and split train/val/test by GEOGRAPHY (contiguous blocks + buffer)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import config  # noqa: E402
from src import viz  # noqa: E402
from src.products import aoi_grid, load_composite, load_label, save_json  # noqa: E402
from src.tiling import SPLITS, geographic_split, split_pixel_mask, tile_grid, train_windows  # noqa: E402


def main():
    grid = aoi_grid()
    T = config.TILE
    ny, nx = tile_grid(grid.shape, T)
    split = geographic_split(ny, nx, block=config.SPLIT_BLOCK_TILES, seed=config.SEED)
    np.save(config.DATA_PROCESSED / "split_tiles.npy", split)
    H, W = ny * T, nx * T

    L0, V0, *_ = load_label("t0"); L2, V2, *_ = load_label("y2023")
    base = np.load(config.DATA_INTERIM / "baseline_forest0_t0.npy")  # just for shape check
    assert base.shape == L0.shape
    import rasterio
    with rasterio.open(config.DATA_PROCESSED / "baseline_change_t0_t1.tif") as src:
        bchg = src.read(1).astype(bool)
    rep = {"tile": T, "tiles_y": ny, "tiles_x": nx, "covered_px": [H, W], "aoi_px": list(grid.shape)}
    for name in ("train", "val", "test", "buffer"):
        m = split_pixel_mask(split, T, grid.shape, name)
        v = m & V0
        lv = m & V0 & V2
        rep[name] = {
            "tiles": int((split == SPLITS[name]).sum()),
            "forest_frac_2021": float(L0[v].mean()) if v.any() else None,
            "forest_frac_2023": float(L2[m & V2].mean()) if (m & V2).any() else None,
            "label_loss_frac_2021_2023": float((L0 & ~L2)[lv].mean()) if lv.any() else None,
            "baseline_change_frac_2021_2025": float(bchg[m].mean()) if m.any() else None,
        }
    rep["train_windows_stride"] = config.TILE_STRIDE_TRAIN
    rep["train_windows_per_date"] = len(train_windows(split, T, config.TILE_STRIDE_TRAIN, "train"))
    rep["val_windows_per_date"] = len(train_windows(split, T, T, "val"))
    for k in ("train", "val", "test", "buffer"):
        r = rep[k]
        print(f"{k:6s}: {r['tiles']:3d} tiles | forest 2021 {r['forest_frac_2021'] or 0:.3f} | "
              f"label-loss 21->23 {100 * (r['label_loss_frac_2021_2023'] or 0):.3f}% | baseline change 21->25 {100 * (r['baseline_change_frac_2021_2025'] or 0):.3f}%")
    print("train windows per date (stride", config.TILE_STRIDE_TRAIN, "):", rep["train_windows_per_date"])
    save_json("split_report.json", rep)

    r0, *_ = load_composite("t0")
    b = {n: i for i, n in enumerate(config.BANDS)}
    ext = viz.extent_km(grid.transform, grid.shape)
    fig, ax = viz.plt.subplots(figsize=(10, 10))
    ax.imshow(viz.stretch(r0[[b["B04"], b["B03"], b["B02"]]]), extent=ext)
    colors = {0: (0.2, 0.6, 1, 0.35), 1: (1, 0.8, 0, 0.45), 2: (1, 0.1, 0.1, 0.45), 3: (0.5, 0.5, 0.5, 0.6)}
    ov = np.zeros(grid.shape + (4,))
    for k, c in colors.items():
        ov[split_pixel_mask(split, T, grid.shape, [n for n, v in SPLITS.items() if v == k][0])] = c
    ax.imshow(ov, extent=ext, interpolation="nearest")
    ax.legend(handles=[Patch(color=colors[v], label=f"{n} ({int((split == v).sum())} tiles)") for n, v in SPLITS.items()],
              loc="lower left")
    ax.set_title(f"Geographic split: {config.SPLIT_BLOCK_TILES}x{config.SPLIT_BLOCK_TILES}-tile blocks of {T}px, "
                 f"1-tile train buffer around test\nover 2021 composite true colour", fontsize=10)
    viz.save(fig, config.FIGURES / "07_geographic_split.png")


if __name__ == "__main__":
    main()
