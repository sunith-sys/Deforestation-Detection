"""Geographic split and synthetic-harness tests."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.change import baseline_detector, binary_scores  # noqa: E402
from src.synthetic import attribute, make_scene  # noqa: E402
from src.tiling import SPLITS, geographic_split, train_windows  # noqa: E402


def test_no_train_tile_touches_test_tile():
    s = geographic_split(11, 11, block=3, seed=0)
    test = s == SPLITS["test"]
    train = s == SPLITS["train"]
    assert test.any() and train.any() and (s == SPLITS["val"]).any()
    for i, j in np.argwhere(train):
        nb = test[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
        assert not nb.any(), f"train tile {(i, j)} touches a test tile"


def test_split_is_blockwise_not_random():
    s = geographic_split(12, 12, block=3, seed=0, buffer=False)
    for bi in range(4):
        for bj in range(4):
            blk = s[bi * 3:(bi + 1) * 3, bj * 3:(bj + 1) * 3]
            assert len(np.unique(blk)) == 1


def test_overlapping_train_windows_stay_inside_train():
    s = geographic_split(8, 8, block=2, seed=1)
    for y, x in train_windows(s, 64, 32, "train"):
        ty, tx = y // 64, x // 64
        assert (s[ty:(y + 63) // 64 + 1, tx:(x + 63) // 64 + 1] == SPLITS["train"]).all()


def test_synthetic_scene_is_not_trivially_separable():
    sc = make_scene(n=512, seed=3)
    r = baseline_detector(sc["t0"], sc["t1"], sc["bands"], guard="ndvi+swir1", min_px=10)
    s = binary_scores(r["mask"], sc["truth"])
    assert s["iou"] < 0.95, "IoU ~1 means the confounders are not doing their job"
    assert s["recall"] > 0.8


def test_forest_guard_removes_rangeland_crop_and_water_fps():
    sc = make_scene(n=512, seed=4)
    ng = baseline_detector(sc["t0"], sc["t1"], sc["bands"], guard="ndvi", min_px=10, threshold=-0.25)
    unguarded = np.isfinite(ng["dnbr"]) & (ng["dnbr"] < -0.25)
    a_un = attribute(unguarded, sc)["fp_by_confounder"]
    g = baseline_detector(sc["t0"], sc["t1"], sc["bands"], guard="ndvi+swir1", min_px=10, threshold=-0.25)
    a_g = attribute(g["mask"], sc)["fp_by_confounder"]
    assert a_un.get("falling_water", 0) > 0 and a_g.get("falling_water", 0) == 0
    assert a_un.get("crop_harvest", 0) > 0 and a_g.get("crop_harvest", 0) < 0.05 * a_un["crop_harvest"]
    assert a_g.get("drying_rangeland", 0) < 0.05 * a_un.get("drying_rangeland", 1)


def test_subwindow_pieces_tile_the_grid_exactly():
    from src.grid import Grid
    from src.stac_io import _pieces
    g = Grid(32720, (547480.0, 8944590.0, 575420.0, 8972530.0), 10.0)
    cover = np.zeros(g.shape, int)
    for _, ys, xs, sg in _pieces(g, 3):
        cover[ys, xs] += 1
        assert sg.shape == (ys.stop - ys.start, xs.stop - xs.start)
        # sub-grid origin must be on the parent pixel lattice
        assert (sg.bounds[0] - g.bounds[0]) % 10 == 0 and (g.bounds[3] - sg.bounds[3]) % 10 == 0
    assert (cover == 1).all()
