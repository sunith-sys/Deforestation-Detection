"""Tiling and GEOGRAPHIC train/val/test split. Pure numpy.

Adjacent patches are spatially autocorrelated, so a random tile split leaks.
Tiles are grouped into contiguous blocks of `block` x `block` tiles; whole
blocks are assigned to a split, and train tiles touching a test tile are
dropped as a buffer.
"""
import numpy as np

SPLITS = {"train": 0, "val": 1, "test": 2, "buffer": 3}


def tile_grid(shape, tile):
    ny, nx = shape[0] // tile, shape[1] // tile
    return ny, nx


def geographic_split(ny, nx, block=3, frac_test=0.2, frac_val=0.15, seed=0, buffer=True):
    """Returns (ny, nx) int array of split ids per tile (see SPLITS)."""
    by, bx = -(-ny // block), -(-nx // block)
    nb = by * bx
    rng = np.random.default_rng(seed)
    order = rng.permutation(nb)
    tiles_per_block = np.array([min(block, ny - (b // bx) * block) * min(block, nx - (b % bx) * block) for b in range(nb)])
    total = tiles_per_block.sum()
    assign = np.zeros(nb, int)
    acc = 0
    for b in order:
        if acc < frac_test * total:
            assign[b] = SPLITS["test"]
        elif acc < (frac_test + frac_val) * total:
            assign[b] = SPLITS["val"]
        else:
            assign[b] = SPLITS["train"]
        acc += tiles_per_block[b]
    iy, ix = np.mgrid[:ny, :nx]
    split = assign[(iy // block) * bx + (ix // block)]
    if buffer:
        test = split == SPLITS["test"]
        near = np.zeros_like(test)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(np.roll(np.pad(test, 1), dy, 0), dx, 1)[1:-1, 1:-1]
        split = np.where((split == SPLITS["train"]) & near, SPLITS["buffer"], split)
    return split


def split_pixel_mask(split, tile, shape, which):
    m = np.zeros(shape, bool)
    for (i, j), s in np.ndenumerate(split):
        if s == SPLITS[which]:
            m[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] = True
    return m


def train_windows(split, tile, stride, which="train"):
    """Overlapping windows (stride < tile) fully inside tiles of split `which`."""
    allowed = split == SPLITS[which]
    ny, nx = split.shape
    out = []
    for y in range(0, ny * tile - tile + 1, stride):
        for x in range(0, nx * tile - tile + 1, stride):
            ty0, ty1 = y // tile, (y + tile - 1) // tile
            tx0, tx1 = x // tile, (x + tile - 1) // tile
            if allowed[ty0:ty1 + 1, tx0:tx1 + 1].all():
                out.append((y, x))
    return out
