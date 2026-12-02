"""Land-cover legend handling. Pure python/numpy.

Esri ships two numbering schemes (raw 1,2,4,5,7,8,9,10,11 and remapped 1-9), so
class codes are NEVER hardcoded: the legend is read from the STAC asset/item
metadata (`file:values` or `classification:classes`) and the forest class is
looked up by NAME. A wrong code produces a completely plausible wrong mask, so
anything unexpected raises.
"""
import numpy as np


class LegendError(ValueError):
    pass


def _norm(s):
    return " ".join(str(s).strip().lower().replace("_", " ").split())


def parse_legend(meta: dict) -> dict:
    """meta: asset extra_fields or item properties (dict). Returns {name_lower: [codes]}."""
    if not isinstance(meta, dict):
        raise LegendError("legend metadata must be a dict")
    legend = {}
    if "file:values" in meta:
        fv = meta["file:values"]
        if not isinstance(fv, list) or not fv:
            raise LegendError("file:values is not a non-empty list")
        for e in fv:
            if not isinstance(e, dict) or "values" not in e or "summary" not in e:
                raise LegendError(f"unexpected file:values entry {e!r}")
            vals = e["values"]
            if not isinstance(vals, list) or not all(isinstance(v, int) for v in vals):
                raise LegendError(f"file:values 'values' must be a list of ints: {e!r}")
            legend.setdefault(_norm(e["summary"]), []).extend(vals)
    elif "classification:classes" in meta:
        cc = meta["classification:classes"]
        if not isinstance(cc, list) or not cc:
            raise LegendError("classification:classes is not a non-empty list")
        for e in cc:
            if not isinstance(e, dict) or "value" not in e or not isinstance(e["value"], int):
                raise LegendError(f"unexpected classification:classes entry {e!r}")
            name = e.get("description") or e.get("name") or e.get("title")
            if name is None:
                raise LegendError(f"class entry has no name/description: {e!r}")
            legend.setdefault(_norm(name), []).append(e["value"])
    else:
        raise LegendError("no file:values or classification:classes in metadata; refusing to guess class codes")
    return legend


def class_codes(legend: dict, name: str) -> list:
    key = _norm(name)
    if key not in legend:
        raise LegendError(f"class {name!r} not in legend {sorted(legend)}")
    codes = legend[key]
    if len(codes) != 1:
        raise LegendError(f"class {name!r} maps to {codes}; expected exactly one code")
    return codes


def forest_mask(classes, legend: dict, forest_name="trees", nodata_names=("no data",)):
    """Returns (forest bool, valid bool)."""
    classes = np.asarray(classes)
    if np.issubdtype(classes.dtype, np.floating) and not np.all(np.mod(classes[np.isfinite(classes)], 1) == 0):
        raise LegendError("class raster has non-integer values: it was interpolated")
    codes = class_codes(legend, forest_name)
    nod = [c for n in nodata_names if _norm(n) in legend for c in legend[_norm(n)]]
    present = set(np.unique(classes).tolist())
    known = {c for v in legend.values() for c in v}
    unknown = present - known
    if unknown:
        raise LegendError(f"raster contains codes {sorted(unknown)} absent from legend: wrong numbering scheme?")
    valid = ~np.isin(classes, nod) if nod else np.ones(classes.shape, bool)
    return np.isin(classes, codes) & valid, valid
