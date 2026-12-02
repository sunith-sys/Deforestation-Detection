"""Grid helpers: lon/lat AOI -> snapped UTM grid. Pure (pyproj only, no network)."""
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer
from rasterio.transform import Affine, from_origin


@dataclass(frozen=True)
class Grid:
    epsg: int
    bounds: tuple  # (minx, miny, maxx, maxy) in metres, snapped to resolution
    resolution: float

    @property
    def shape(self):
        minx, miny, maxx, maxy = self.bounds
        return (int(round((maxy - miny) / self.resolution)), int(round((maxx - minx) / self.resolution)))

    @property
    def transform(self) -> Affine:
        return from_origin(self.bounds[0], self.bounds[3], self.resolution, self.resolution)

    @property
    def crs(self):
        return f"EPSG:{self.epsg}"


def lonlat_to_grid(aoi_lonlat, epsg, resolution) -> Grid:
    w, s, e, n = aoi_lonlat
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    # densify edges so the UTM bbox fully contains the lon/lat box
    lons = np.concatenate([np.linspace(w, e, 50), np.full(50, e), np.linspace(e, w, 50), np.full(50, w)])
    lats = np.concatenate([np.full(50, s), np.linspace(s, n, 50), np.full(50, n), np.linspace(n, s, 50)])
    x, y = tr.transform(lons, lats)
    r = resolution
    b = (np.floor(min(x) / r) * r, np.floor(min(y) / r) * r, np.ceil(max(x) / r) * r, np.ceil(max(y) / r) * r)
    return Grid(epsg, tuple(float(v) for v in b), float(resolution))


def grid_from_utm_bounds(bounds, epsg, resolution) -> Grid:
    r = resolution
    b = (np.floor(bounds[0] / r) * r, np.floor(bounds[1] / r) * r, np.ceil(bounds[2] / r) * r, np.ceil(bounds[3] / r) * r)
    return Grid(epsg, tuple(float(v) for v in b), float(resolution))


def utm_bounds_to_lonlat(bounds, epsg):
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    minx, miny, maxx, maxy = bounds
    xs = np.concatenate([np.linspace(minx, maxx, 50), np.full(50, maxx), np.linspace(maxx, minx, 50), np.full(50, minx)])
    ys = np.concatenate([np.full(50, miny), np.linspace(miny, maxy, 50), np.full(50, maxy), np.linspace(maxy, miny, 50)])
    lon, lat = tr.transform(xs, ys)
    return (float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat)))
