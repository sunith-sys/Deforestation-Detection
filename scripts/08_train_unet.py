"""Phase 8: train a U-Net forest/non-forest segmenter on MPS.

Trained on Esri labels -> this DISTILLS an existing product; it is not ground truth.
Training dates: 2021 (labels 2021) and 2023 (labels 2023). The 2025 composite is
never seen in training (no 2025 labels exist).

  python scripts/08_train_unet.py --profile   # one epoch, timing + memory, then exit
  python scripts/08_train_unet.py             # full run
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# deliberately NOT enabling PYTORCH_ENABLE_MPS_FALLBACK: an unsupported op should fail loudly,
# not silently run on CPU and tank throughput.
os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
from src import viz  # noqa: E402
from src.change import binary_scores  # noqa: E402
from src.infer import device, normalise, norm_stats, predict_scene, prob_cache_path  # noqa: E402
from src.products import load_composite, load_label  # noqa: E402
from src.tiling import split_pixel_mask, train_windows  # noqa: E402
from src.unet import UNet, masked_bce_dice  # noqa: E402

TRAIN_KEYS = ["t0", "y2023"]


def build():
    split = np.load(config.DATA_PROCESSED / "split_tiles.npy")
    data = {}
    for k in TRAIN_KEYS:
        r, cnt, *_ = load_composite(k)
        f, v, *_ = load_label(k)
        data[k] = (r, cnt, f, v)
    trmask = split_pixel_mask(split, config.TILE, data["t0"][0].shape[1:], "train")
    mean, std = norm_stats([d[0] for d in data.values()], [trmask & d[3] for d in data.values()])
    prepared = {}
    for k, (r, cnt, f, v) in data.items():
        x, finite = normalise(r, mean, std)
        m = (v & finite & (cnt >= config.MIN_CLEAR_OBS)).astype(np.float32)
        prepared[k] = (x, f.astype(np.float32), m)
    return split, prepared, mean, std


class Tiles(torch.utils.data.Dataset):
    def __init__(self, prepared, windows, T, augment):
        self.items = [(k, y, x) for k in prepared for (y, x) in windows]
        self.p, self.T, self.aug = prepared, T, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        k, y, x = self.items[i]
        X, Y, M = self.p[k]
        T = self.T
        a, b, c = X[:, y:y + T, x:x + T], Y[None, y:y + T, x:x + T], M[None, y:y + T, x:x + T]
        if self.aug:
            r = np.random.randint(4)
            a, b, c = (np.rot90(t, r, axes=(1, 2)) for t in (a, b, c))
            if np.random.rand() < 0.5:
                a, b, c = (t[:, :, ::-1] for t in (a, b, c))
        return torch.from_numpy(a.copy()), torch.from_numpy(b.copy()), torch.from_numpy(c.copy())


def evaluate(model, loader, dev):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for X, Y, M in loader:
            X, Y, M = X.to(dev), Y.to(dev), M.to(dev)
            p = (model(X) > 0).float()
            tp += float((p * Y * M).sum()); fp += float((p * (1 - Y) * M).sum()); fn += float(((1 - p) * Y * M).sum())
    iou = tp / max(tp + fp + fn, 1); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return iou, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--base", type=int, default=32)
    args = ap.parse_args()
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)
    dev = device()
    print("device:", dev)
    split, prepared, mean, std = build()
    T = config.TILE
    tw = train_windows(split, T, config.TILE_STRIDE_TRAIN, "train")
    vw = train_windows(split, T, T, "val")
    tr = Tiles(prepared, tw, T, augment=True)
    va = Tiles(prepared, vw, T, augment=False)
    pos = np.concatenate([prepared[k][1][prepared[k][2] > 0] for k in prepared])
    forest_frac = float(pos.mean())
    pos_weight = (1 - forest_frac) / max(forest_frac, 1e-3)
    print(f"train samples {len(tr)} (windows {len(tw)} x {len(prepared)} dates), val samples {len(va)}; "
          f"forest fraction {forest_frac:.3f} -> pos_weight {pos_weight:.2f}")
    dl = torch.utils.data.DataLoader(tr, batch_size=config.BATCH, shuffle=True, num_workers=0, drop_last=True)
    vl = torch.utils.data.DataLoader(va, batch_size=config.BATCH, shuffle=False, num_workers=0)

    model = UNet(cin=len(config.BANDS), base=args.base).to(dev)
    print("params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    epochs = 1 if args.profile else args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.LR, total_steps=epochs * len(dl))
    log_path = config.DATA_PROCESSED / "train_log.csv"
    best = -1
    with open(log_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epoch", "train_loss", "val_iou", "val_f1", "sec", "mps_alloc_gb"])
        for ep in range(1, epochs + 1):
            model.train(); t0 = time.time(); tot = 0; n = 0; tdata = 0; tl = time.time()
            for X, Y, M in dl:
                tdata += time.time() - tl
                X, Y, M = X.to(dev), Y.to(dev), M.to(dev)
                loss = masked_bce_dice(model(X), Y, M, pos_weight=pos_weight)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += float(loss.detach()); n += 1; tl = time.time()
            if dev.type == "mps":
                torch.mps.synchronize()
            ttrain = time.time() - t0
            iou, f1 = evaluate(model, vl, dev)
            sec = time.time() - t0
            alloc = torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else 0
            w.writerow([ep, tot / n, iou, f1, sec, alloc]); fh.flush()
            print(f"epoch {ep:3d} loss {tot / n:.4f} val IoU(forest) {iou:.4f} F1 {f1:.4f} | {sec:.1f}s "
                  f"(train {ttrain:.1f}s, data-loading {tdata:.1f}s, {n / ttrain:.2f} it/s) | MPS driver mem {alloc:.2f} GB")
            ck = {"state": model.state_dict(), "mean": mean.tolist(), "std": std.tolist(), "base": args.base,
                  "epoch": ep, "val_iou": iou, "val_f1": f1, "train_keys": TRAIN_KEYS}
            torch.save(ck, config.DATA_PROCESSED / "unet_last.pt")
            if iou > best:
                best = iou
                torch.save(ck, config.DATA_PROCESSED / "unet_best.pt")
    if args.profile:
        print("profile done; projected full run:", f"{sec * args.epochs / 60:.1f} min for {args.epochs} epochs")
        return

    # ---- curves
    rows = list(csv.DictReader(open(log_path)))
    fig, ax = viz.plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot([float(r["train_loss"]) for r in rows]); ax[0].set_title("train loss (BCE+Dice)"); ax[0].set_xlabel("epoch")
    ax[1].plot([float(r["val_iou"]) for r in rows], label="val IoU"); ax[1].plot([float(r["val_f1"]) for r in rows], label="val F1")
    ax[1].legend(); ax[1].set_title("geographic validation blocks, forest class"); ax[1].set_xlabel("epoch")
    viz.save(fig, config.FIGURES / "08_training_curves.png")

    # ---- test-tile predictions vs labels (best checkpoint)
    ck = torch.load(config.DATA_PROCESSED / "unet_best.pt", weights_only=False)
    model.load_state_dict(ck["state"]); model.eval()
    tests = np.argwhere(split == 2)
    report = {"best_epoch": ck["epoch"], "best_val_iou": ck["val_iou"]}
    for k in TRAIN_KEYS:
        X, Y, M = prepared[k]
        prob = predict_scene(model, X, dev=dev)
        np.save(prob_cache_path(k), prob)
        tm = split_pixel_mask(split, T, Y.shape, "test") & (M > 0)
        s = binary_scores(prob > 0.5, Y > 0.5, tm)
        report[f"test_forest_{k}"] = s
        print(f"TEST blocks, forest seg vs Esri {k}: IoU {s['iou']:.4f} F1 {s['f1']:.4f} P {s['precision']:.3f} R {s['recall']:.3f}")
    rng = np.random.default_rng(1)
    pick = tests[rng.choice(len(tests), size=min(6, len(tests)), replace=False)]
    r0, *_ = load_composite("t0")
    b = {n: i for i, n in enumerate(config.BANDS)}
    prob0 = np.load(prob_cache_path("t0"))
    X, Y, M = prepared["t0"]
    fig, axs = viz.plt.subplots(len(pick), 4, figsize=(14, 3.6 * len(pick)))
    for row, (i, j) in zip(np.atleast_2d(axs), pick):
        ys, xs = slice(i * T, (i + 1) * T), slice(j * T, (j + 1) * T)
        row[0].imshow(viz.stretch(r0[[b["B04"], b["B03"], b["B02"]], ys, xs])); row[0].set_title(f"2021 true colour, test tile ({i},{j})", fontsize=8)
        row[1].imshow(np.where(M[ys, xs] > 0, Y[ys, xs], np.nan), cmap="Greens", vmin=-0.2, vmax=1, interpolation="nearest"); row[1].set_title("Esri 2021 forest label", fontsize=8)
        row[2].imshow(prob0[ys, xs], cmap="Greens", vmin=0, vmax=1); row[2].set_title("U-Net forest probability", fontsize=8)
        e = np.zeros((T, T, 3)) + 0.9
        p, y = prob0[ys, xs] > 0.5, Y[ys, xs] > 0.5
        e[p & y] = (0.1, 0.5, 0.1); e[p & ~y] = (1, 0, 0); e[~p & y] = (0, 0.3, 1); e[M[ys, xs] == 0] = (0, 0, 0)
        s = binary_scores(p, y, M[ys, xs] > 0)
        row[3].imshow(e, interpolation="nearest"); row[3].set_title(f"agree green, FP red, FN blue (IoU {s['iou']:.2f})", fontsize=8)
        for a in row:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("U-Net predictions vs Esri labels on held-out GEOGRAPHIC test tiles (2021 dry-season composite)", y=1.0)
    viz.save(fig, config.FIGURES / "08_unet_test_predictions.png")
    from src.products import save_json
    save_json("unet_report.json", report)


if __name__ == "__main__":
    main()
