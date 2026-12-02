"""Known-answer tests for indices and the processing-baseline 04.00 BOA offset."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harmonize import (boa_offset_for_baseline, dn_to_reflectance,  # noqa: E402
                           match_offsets_to_times, parse_baseline)
from src.indices import dnbr, nbr, ndvi  # noqa: E402


def T(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- indices
def test_ndvi_hand_calculated():
    # (0.40 - 0.05) / (0.40 + 0.05) = 0.35 / 0.45 = 0.777...
    assert ndvi(0.40, 0.05) == pytest.approx(7 / 9, abs=1e-6)
    # (0.30 - 0.30) = 0
    assert ndvi(0.30, 0.30) == pytest.approx(0.0)


def test_nbr_hand_calculated():
    # (0.30 - 0.05) / 0.35 = 0.714285...
    assert nbr(0.30, 0.05) == pytest.approx(5 / 7, abs=1e-6)
    # bare soil (0.25 - 0.30) / 0.55 = -0.0909
    assert nbr(0.25, 0.30) == pytest.approx(-1 / 11, abs=1e-6)


def test_dnbr_sign_convention():
    assert dnbr(0.7, 0.1) == pytest.approx(-0.6)   # loss is negative


def test_zero_denominator_is_nan():
    assert np.isnan(ndvi(0.0, 0.0))


# ---------------------------------------------------------------- baseline parsing
@pytest.mark.parametrize("b,off", [("02.12", 0), ("03.00", 0), ("03.01", 0), ("04.00", -1000), ("05.11", -1000), ("05.09", -1000)])
def test_offset_by_baseline(b, off):
    assert boa_offset_for_baseline(b) == off


def test_missing_baseline_raises():
    with pytest.raises(ValueError):
        parse_baseline(None)


def test_dn_to_reflectance_both_baselines():
    # identical surface (reflectance 0.25) encoded under both baselines
    assert dn_to_reflectance(np.array([2500]), 0)[0] == pytest.approx(0.25)
    assert dn_to_reflectance(np.array([3500]), -1000)[0] == pytest.approx(0.25)
    # nodata
    assert np.isnan(dn_to_reflectance(np.array([0]), -1000)[0])


# ---------------------------------------------------------------- silent failure #1
def test_additive_offset_does_not_cancel_in_normalised_difference():
    """Forgetting the offset is NOT harmless: it biases NBR, and the bias depends on land cover."""
    cases = {"forest": (0.30, 0.05), "water": (0.02, 0.005), "bare": (0.30, 0.35)}
    err = {}
    for k, (nir, sw) in cases.items():
        true = nbr(nir, sw)
        dn_nir, dn_sw = nir * 10000 + 1000, sw * 10000 + 1000      # baseline >= 04.00 encoding
        wrong = nbr(dn_nir / 10000, dn_sw / 10000)                 # offset forgotten
        right = nbr(dn_to_reflectance(np.array([dn_nir]), -1000)[0], dn_to_reflectance(np.array([dn_sw]), -1000)[0])
        assert right == pytest.approx(true, abs=1e-4)
        err[k] = float(wrong - true)
    assert err["forest"] < -0.1          # strongly negative on dense forest -> looks like clearing
    assert err["water"] < err["forest"]  # worse still on water
    assert 0 < err["bare"] < 0.05        # small and POSITIVE on bare soil -> traces real geography
    # whereas a pure multiplicative scale does cancel
    assert nbr(0.30 * 3, 0.05 * 3) == pytest.approx(nbr(0.30, 0.05))


def test_reprocessed_old_scene_gets_offset():
    """Keyed on processing baseline, not acquisition date: a 2021 scene reprocessed at 05.00 needs -1000."""
    times = [np.datetime64("2021-07-10T14:28:11")]
    offs = match_offsets_to_times(times, [(T("2021-07-10T14:28:11"), "05.00")])
    assert offs.tolist() == [-1000]
    # a date-based rule would have said 0 here - which is wrong
    date_rule = 0 if T("2021-07-10T14:28:11") < T("2022-01-25T00:00:00") else -1000
    assert date_rule != offs[0]


def test_merged_same_instant_tiles_match_by_timestamp_not_position():
    """Two tiles of one acquisition collapse into one stack time step; a positional zip
    then pairs the second step with the wrong scene's offset."""
    scenes = [
        (T("2021-08-01T14:28:11.024"), "03.00"),  # tile A
        (T("2021-08-01T14:28:11.024"), "03.00"),  # tile B, same instant
        (T("2021-08-06T14:28:09.000"), "05.00"),  # reprocessed scene
    ]
    stack_times = [np.datetime64("2021-08-01T14:28:11.024"), np.datetime64("2021-08-06T14:28:09")]
    offs = match_offsets_to_times(stack_times, scenes)
    assert offs.tolist() == [0, -1000]
    positional = [boa_offset_for_baseline(b) for _, b in scenes][: len(stack_times)]
    assert positional == [0, 0]                      # the silent bug
    assert positional != offs.tolist()


def test_timestamp_tolerance_one_second():
    offs = match_offsets_to_times([np.datetime64("2025-07-03T14:28:11.900")], [(T("2025-07-03T14:28:11.025"), "05.11")])
    assert offs.tolist() == [-1000]
    with pytest.raises(RuntimeError):
        match_offsets_to_times([np.datetime64("2025-07-03T14:28:14")], [(T("2025-07-03T14:28:11.025"), "05.11")])


def test_unmatched_time_step_refuses():
    with pytest.raises(RuntimeError, match="no matching scene"):
        match_offsets_to_times([np.datetime64("2025-01-01T00:00:00")], [(T("2021-01-01T00:00:00"), "03.00")])


def test_same_instant_conflicting_baselines_refuses():
    t = T("2022-03-01T14:00:00")
    with pytest.raises(RuntimeError):
        match_offsets_to_times([np.datetime64("2022-03-01T14:00:00")], [(t, "03.01"), (t, "04.00")])


def test_reprocessed_duplicates_deduped_to_newest():
    from types import SimpleNamespace as NS

    from src.stac_io import dedupe_reprocessed
    t = T("2023-06-04T14:27:21")
    orig = NS(datetime=t, id="S2A_MSIL2A_20230604T142721_R053_T20LNQ_20230604T200000",
              properties={"s2:mgrs_tile": "20LNQ", "s2:processing_baseline": "05.09"})
    repro = NS(datetime=t, id="S2A_MSIL2A_20230604T142721_R053_T20LNQ_20240910T053152",
               properties={"s2:mgrs_tile": "20LNQ", "s2:processing_baseline": "05.10"})
    other_tile = NS(datetime=t, id="S2A_MSIL2A_20230604T142721_R053_T20LMQ_20230604T200000",
                    properties={"s2:mgrs_tile": "20LMQ", "s2:processing_baseline": "05.09"})
    kept = dedupe_reprocessed([orig, repro, other_tile])
    assert {k.id for k in kept} == {repro.id, other_tile.id}
