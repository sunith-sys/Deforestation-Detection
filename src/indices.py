"""Spectral indices. Pure numpy, no network imports.

Inputs must already be surface reflectance (harmonised, see src/harmonize.py).
A normalised difference cancels a shared MULTIPLICATIVE scale but not an
ADDITIVE offset, so feeding raw DN from processing baseline >= 04.00 is wrong.
"""
import numpy as np


def normalized_difference(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / denom
    out = np.where(np.isfinite(out) & (denom != 0), out, np.nan)
    return out.astype(np.float32)


def ndvi(nir, red):
    return normalized_difference(nir, red)


def nbr(nir, swir2):
    return normalized_difference(nir, swir2)


def dnbr(nbr_t0, nbr_t1):
    """t1 - t0. Clearing (vegetation loss) is strongly NEGATIVE in this convention."""
    return (np.asarray(nbr_t1, np.float32) - np.asarray(nbr_t0, np.float32)).astype(np.float32)


def dndvi(ndvi_t0, ndvi_t1):
    return (np.asarray(ndvi_t1, np.float32) - np.asarray(ndvi_t0, np.float32)).astype(np.float32)
