"""INPE PRODES / DETER reference polygons from TerraBrasilis WFS, rasterised onto the AOI grid.

PRODES (annual, clear-cut of primary forest, MMU 6.25 ha) is preferred; DETER
(near-real-time alerts, MMU ~3 ha, coarser WFI/AWFI sensors) is the fallback.
Both are validated by INPE analysts but neither is pixel-exact at 10 m.
"""
import json
import logging

import numpy as np
import requests
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

import config

log = logging.getLogger(__name__)
WFS = "https://terrabrasilis.dpi.inpe.br/geoserver/wfs"
PRODES_WS = "https://terrabrasilis.dpi.inpe.br/geoserver/prodes-legal-amz/ows"
DETER_CLEARCUT = ("DESMATAMENTO_CR", "DESMATAMENTO_VEG", "MINERACAO")
DETER_DEGRADATION = ("DEGRADACAO", "CICATRIZ_DE_QUEIMADA", "CS_DESORDENADO", "CS_GEOMETRICO")


def _get(url, params, timeout=240):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    if "json" not in r.headers.get("content-type", "") and not r.text.lstrip().startswith("{"):
        raise RuntimeError(f"non-JSON WFS response: {r.text[:300]}")
    return r.json()


def fetch_prodes(bbox_lonlat, years):
    w, s, e, n = bbox_lonlat
    yl = ",".join(str(y) for y in years)
    params = dict(service="WFS", version="1.0.0", request="GetFeature", typeName="prodes-legal-amz:yearly_deforestation",
                  outputFormat="application/json", maxFeatures=50000,
                  CQL_FILTER=f"BBOX(geom,{w},{s},{e},{n},'EPSG:4326') AND year IN ({yl})")
    return _get(PRODES_WS, params)["features"]


def fetch_deter(bbox_lonlat, start, end):
    w, s, e, n = bbox_lonlat
    params = dict(service="WFS", version="1.0.0", request="GetFeature", typeName="deter-amz:deter_amz",
                  outputFormat="application/json", maxFeatures=50000,
                  CQL_FILTER=f"BBOX(geom,{w},{s},{e},{n},'EPSG:4326') AND view_date >= '{start}' AND view_date <= '{end}'")
    return _get(WFS, params)["features"]


def rasterize_features(features, grid, value_fn=lambda f: 1):
    tr = Transformer.from_crs(4326, grid.epsg, always_xy=True).transform
    shapes = []
    for f in features:
        g = shape(f["geometry"])
        if g.is_empty:
            continue
        shapes.append((shp_transform(tr, g), value_fn(f)))
    if not shapes:
        return np.zeros(grid.shape, np.uint8)
    return rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8", all_touched=False)


def reference_cache_name(bbox_lonlat, start, end, prodes_years):
    """Cache file name for a reference pull. Includes the AOI bounds: keying on dates alone
    would silently reuse another area's polygons after the AOI changes."""
    import hashlib
    key = json.dumps({"bbox": [round(float(v), 5) for v in bbox_lonlat], "start": start, "end": end,
                      "years": sorted(int(y) for y in prodes_years)}, sort_keys=True)
    return f"inpe_{start}_{end}_{hashlib.md5(key.encode()).hexdigest()[:10]}.json"


def reference(grid, bbox_lonlat, start, end, prodes_years):
    """Returns dict with 'clearcut' bool raster, 'degradation' bool raster, 'source', 'n_features'."""
    cache = config.DATA_RAW / reference_cache_name(bbox_lonlat, start, end, prodes_years)
    feats, source = None, None
    if cache.exists():
        c = json.loads(cache.read_text())
        feats, source = c["features"], c["source"]
    else:
        try:
            feats = fetch_prodes(bbox_lonlat, prodes_years)
            source = f"PRODES yearly_deforestation {prodes_years}"
        except Exception as e:  # noqa: BLE001
            log.warning("PRODES unavailable (%s); falling back to DETER", str(e)[:200])
            feats = fetch_deter(bbox_lonlat, start, end)
            source = f"DETER alerts view_date {start}..{end}"
        cache.write_text(json.dumps({"source": source, "features": feats}))
    if source.startswith("PRODES"):
        clear = rasterize_features(feats, grid) > 0
        degr = np.zeros(grid.shape, bool)
        classes = {"PRODES": len(feats)}
    else:
        cc = [f for f in feats if f["properties"].get("classname") in DETER_CLEARCUT]
        dg = [f for f in feats if f["properties"].get("classname") in DETER_DEGRADATION]
        clear = rasterize_features(cc, grid) > 0
        degr = rasterize_features(dg, grid) > 0
        classes = {}
        for f in feats:
            k = f["properties"].get("classname")
            classes[k] = classes.get(k, 0) + 1
    return {"clearcut": clear, "degradation": degr, "source": source, "n_features": len(feats), "classes": classes,
            "features": feats}
