"""Sentinel-2 L2A BOA offset harmonisation. Pure python/numpy, no network imports.

From processing baseline 04.00 (rolled out 2022-01-25) ESA writes L2A DN with a
BOA_ADD_OFFSET of -1000:   reflectance = (DN + BOA_ADD_OFFSET) / 10000.
Planetary Computer serves the DN unharmonised. The offset must be keyed on each
scene's `s2:processing_baseline`, NOT on acquisition date: old scenes that were
reprocessed carry the new baseline and the offset.

Offsets are matched to stack time steps by TIMESTAMP (tolerance ~1 s), never by
position: over a multi-tile area stackstac can collapse same-instant tiles into a
single time step, so a positional zip silently pairs offsets with the wrong scene.
"""
from datetime import datetime, timezone

import numpy as np

QUANTIFICATION = 10000.0
NEW_BASELINE_OFFSET = -1000
OFFSET_BASELINE = (4, 0)
NODATA_DN = 0


def parse_baseline(value) -> tuple:
    if value is None:
        raise ValueError("scene has no s2:processing_baseline; refusing to guess the offset")
    s = str(value).strip()
    try:
        major, minor = s.split(".")
        return int(major), int(minor)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"unparseable processing baseline {value!r}") from e


def boa_offset_for_baseline(value) -> int:
    return NEW_BASELINE_OFFSET if parse_baseline(value) >= OFFSET_BASELINE else 0


def _to_utc(t) -> datetime:
    if isinstance(t, np.datetime64):
        ns = t.astype("datetime64[ns]").astype("int64")
        return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc)


def match_offsets_to_times(stack_times, scenes, tol_seconds: float = 1.0) -> np.ndarray:
    """Return one BOA offset per stack time step.

    stack_times: sequence of timestamps (np.datetime64 / datetime / iso str).
    scenes: iterable of (datetime, processing_baseline) for every item that went into the stack.

    Raises if a time step has no matching scene, or if scenes sharing a time step
    disagree on the offset (cannot be applied to a merged pixel unambiguously).
    """
    scenes = [(_to_utc(t), boa_offset_for_baseline(b), str(b)) for t, b in scenes]
    out = []
    for st in stack_times:
        st = _to_utc(st)
        hits = [(off, b) for t, off, b in scenes if abs((t - st).total_seconds()) <= tol_seconds]
        if not hits:
            raise RuntimeError(f"stack time step {st.isoformat()} has no matching scene metadata; refusing to continue")
        offs = {h[0] for h in hits}
        if len(offs) != 1:
            raise RuntimeError(f"time step {st.isoformat()} merges scenes with different offsets {sorted({h[1] for h in hits})}")
        out.append(offs.pop())
    return np.asarray(out, dtype=np.int32)


def dn_to_reflectance(dn, offset) -> np.ndarray:
    """dn: integer array (..., y, x); offset: scalar or broadcastable array.

    DN == 0 is nodata -> NaN. Values below the offset clip to 0 reflectance
    (they are sensor/processing noise, not negative reflectance).
    """
    dn = np.asarray(dn)
    off = np.asarray(offset, dtype=np.float32)
    refl = (dn.astype(np.float32) + off) / QUANTIFICATION
    refl = np.maximum(refl, 0.0)
    refl = np.where(dn == NODATA_DN, np.nan, refl)
    return refl.astype(np.float32)
