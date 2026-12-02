"""Figure helpers (matplotlib, Agg backend)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def stretch(rgb, lo=2, hi=98, valid=None):
    """Per-image percentile stretch for DISPLAY ONLY. Two separately stretched
    images are not radiometrically comparable - never eyeball change between them."""
    rgb = np.asarray(rgb, np.float32)
    out = np.zeros_like(rgb)
    for c in range(rgb.shape[0]):
        band = rgb[c]
        v = band[np.isfinite(band)] if valid is None else band[valid & np.isfinite(band)]
        if v.size == 0:
            continue
        a, b = np.percentile(v, [lo, hi])
        out[c] = np.clip((band - a) / max(b - a, 1e-6), 0, 1)
    out[~np.isfinite(rgb)] = 0
    return np.moveaxis(out, 0, -1)


def shared_stretch(rgbs, lo=2, hi=98):
    """One stretch applied to several images (fairer for side-by-side crops)."""
    allv = np.concatenate([r[np.isfinite(r)].reshape(-1) for r in rgbs]) if rgbs else np.array([0])
    stacked = np.concatenate([np.asarray(r).reshape(3, -1) for r in rgbs], axis=1)
    lims = [np.nanpercentile(stacked[c], [lo, hi]) for c in range(3)]
    outs = []
    for r in rgbs:
        o = np.stack([np.clip((r[c] - lims[c][0]) / max(lims[c][1] - lims[c][0], 1e-6), 0, 1) for c in range(3)], -1)
        o[~np.isfinite(o)] = 0
        outs.append(o)
    del allv
    return outs


def extent_km(transform, shape):
    minx = transform.c; maxy = transform.f
    maxx = minx + transform.a * shape[1]; miny = maxy + transform.e * shape[0]
    return [minx / 1000, maxx / 1000, miny / 1000, maxy / 1000]


def save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")
