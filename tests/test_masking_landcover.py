"""SCL masking, compositing, stackstac flags, and land-cover legend handling."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.landcover import LegendError, class_codes, forest_mask, parse_legend  # noqa: E402
from src.masking import median_composite, mosaic_same_instant, scl_valid  # noqa: E402

ESRI_RAW = {"file:values": [{"values": [0], "summary": "No Data"}, {"values": [1], "summary": "Water"},
                            {"values": [2], "summary": "Trees"}, {"values": [4], "summary": "Flooded vegetation"},
                            {"values": [5], "summary": "Crops"}, {"values": [7], "summary": "Built area"},
                            {"values": [8], "summary": "Bare ground"}, {"values": [9], "summary": "Snow/ice"},
                            {"values": [10], "summary": "Clouds"}, {"values": [11], "summary": "Rangeland"}]}
ESRI_REMAP = {"classification:classes": [{"value": i + 1, "description": n} for i, n in enumerate(
    ["Water", "Trees", "Flooded vegetation", "Crops", "Built area", "Bare ground", "Snow/ice", "Clouds", "Rangeland"])]}


# ---------------------------------------------------------------- SCL (silent failure #3)
def test_scl_mask_values_and_dark_area_kept():
    scl = np.arange(12)
    v = scl_valid(scl, config.SCL_MASK_VALUES)
    assert v.tolist() == [False, False, True, False, True, True, True, True, False, False, False, True]
    assert v[2], "SCL 2 (dark area) must NOT be masked: it fires over dense canopy"


def test_config_scl_values():
    assert tuple(config.SCL_MASK_VALUES) == (0, 1, 3, 8, 9, 10)


def test_interpolated_scl_is_rejected():
    """Bilinear-resampled or rescaled SCL produces fractional class codes - meaningless."""
    with pytest.raises(ValueError):
        scl_valid(np.array([4.0, 6.5, 8.0]))
    # and why it matters: bilinear between cloud (9) and vegetation (4) gives 6.5 ('unclassified')
    # or 5/6/7 - all of which would be treated as VALID by an isin() test
    bilinear = (np.array([4.0]) + np.array([9.0])) / 2
    assert not np.isin(bilinear, [0, 1, 3, 8, 9, 10]).any()


def test_median_composite_and_clear_count():
    refl = np.array([[[[0.1]]], [[[0.9]]], [[[0.12]]], [[[0.11]]]], np.float32)  # (T=4,B=1,1,1)
    valid = np.array([[[True]], [[False]], [[True]], [[True]]])
    comp, cnt = median_composite(refl, valid)
    assert comp[0, 0, 0] == pytest.approx(0.11)
    assert cnt[0, 0] == 3


def test_median_beats_mean_on_unmasked_haze():
    vals = np.array([0.05, 0.05, 0.06, 0.40], np.float32).reshape(4, 1, 1, 1)  # one haze edge SCL missed
    comp, _ = median_composite(vals, np.ones((4, 1, 1), bool))
    assert comp[0, 0, 0] < 0.07 < float(vals.mean())


def test_mosaic_same_instant_counts_one_look():
    t = np.array(["2021-08-01T14:00", "2021-08-01T14:00", "2021-08-06T14:00"], dtype="datetime64[s]")
    a = np.array([[0.1], [0.1], [0.2]], np.float32).reshape(3, 1, 1, 1)
    m, tt = mosaic_same_instant(a, t)
    assert len(tt) == 2
    _, cnt = median_composite(m, np.isfinite(m[:, 0]))
    assert cnt[0, 0] == 2


# ---------------------------------------------------------------- stackstac flags (silent failure #2)
def test_stackstac_called_with_rescale_false_and_nearest_scl(monkeypatch):
    from rasterio.enums import Resampling

    from src import stac_io
    from src.grid import Grid
    calls = []

    def fake_stack(items, **kw):
        calls.append(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(stac_io.stackstac, "stack", fake_stack)
    g = Grid(32720, (0, 0, 100, 100), 10)
    with pytest.raises(RuntimeError):
        stac_io._stack([], ["SCL"], g, Resampling.nearest)
    assert calls[0]["rescale"] is False
    assert stac_io.resampling_for("SCL") == Resampling.nearest
    assert stac_io.resampling_for("B04") == Resampling.bilinear


# ---------------------------------------------------------------- land-cover legend (silent failure #4)
def test_forest_code_looked_up_by_name_raw_scheme():
    lg = parse_legend(ESRI_RAW)
    assert class_codes(lg, "Trees") == [2]
    assert class_codes(lg, "rangeland") == [11]


def test_forest_code_looked_up_by_name_remapped_scheme():
    lg = parse_legend(ESRI_REMAP)
    assert class_codes(lg, "trees") == [2]
    assert class_codes(lg, "rangeland") == [9]   # differs from raw: hardcoding would break


def test_raster_in_other_scheme_is_detected():
    """Raw-scheme raster (contains 11) read with the remapped legend must raise, not silently mis-map."""
    raster = np.array([[2, 11], [5, 1]])
    with pytest.raises(LegendError, match="absent from legend"):
        forest_mask(raster, parse_legend(ESRI_REMAP))
    f, valid = forest_mask(raster, parse_legend(ESRI_RAW))
    assert f.tolist() == [[True, False], [False, False]]


def test_hardcoded_code_gives_plausible_wrong_mask():
    """Code 5 is 'Crops' in raw but 'Built area' in remapped: a hardcoded code is wrong without erroring."""
    assert class_codes(parse_legend(ESRI_RAW), "crops") != class_codes(parse_legend(ESRI_REMAP), "crops")


@pytest.mark.parametrize("bad", [{}, {"file:values": []}, {"file:values": [{"values": 2, "summary": "Trees"}]},
                                 {"file:values": [{"summary": "Trees"}]}, {"classification:classes": [{"value": "2"}]}])
def test_malformed_legend_raises(bad):
    with pytest.raises(LegendError):
        lg = parse_legend(bad)
        class_codes(lg, "trees")


def test_nodata_excluded():
    f, valid = forest_mask(np.array([0, 2, 2]), parse_legend(ESRI_RAW))
    assert valid.tolist() == [False, True, True]
    assert f.tolist() == [False, True, True]


def test_landcover_asset_read_with_nearest():
    from rasterio.enums import Resampling

    from src import stac_io
    assert stac_io.resampling_for("data") == Resampling.nearest
