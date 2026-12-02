"""Phase 1: minimal network smoke test -> one real true-colour image on disk.

STAC search -> signing -> windowed read of B04/B03/B02 + SCL -> SCL mask ->
baseline-keyed harmonisation -> percentile stretch -> PNG + GeoTIFF.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from src import stac_io, viz  # noqa: E402
from src.grid import lonlat_to_grid  # noqa: E402
from src.rasterio_io import write_tif  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main(window_key="t1"):
    window = config.DATE_WINDOWS[window_key]
    grid = lonlat_to_grid(config.DEFAULT_AOI, config.WORK_EPSG, config.RESOLUTION)
    items = stac_io.search_s2(config.DEFAULT_AOI, window, max_cloud=30)
    print(f"{len(items)} items in {window}")
    sel = stac_io.least_cloudy_acquisitions(items, 1)
    print("selected acquisition:", sel[0].datetime, [i.id for i in sel],
          "baselines", [i.properties["s2:processing_baseline"] for i in sel])
    refl, cnt, meta = stac_io.composite(sel, grid, bands=config.RGB, block=1400)
    print("meta", meta)
    valid_frac = float(np.isfinite(refl[0]).mean())
    print(f"clear-pixel fraction {valid_frac:.3f}; reflectance percentiles R:",
          np.nanpercentile(refl[0], [2, 50, 98]).round(4))
    out = config.DATA_RAW / f"smoke_truecolor_{window_key}.tif"
    write_tif(out, refl, grid, nodata=np.nan, tags=meta)
    rgb = viz.stretch(refl)
    fig, ax = viz.plt.subplots(figsize=(9, 9))
    ax.imshow(rgb, extent=viz.extent_km(grid.transform, grid.shape))
    d = sel[0].datetime.strftime("%Y-%m-%d")
    ax.set_title(f"Phase 1 smoke test - Sentinel-2 L2A true colour (B04/B03/B02)\n"
                 f"single acquisition {d}, baseline {meta['baselines']}, offset {meta['offsets_applied']}\n"
                 f"default AOI {config.DEFAULT_AOI}, SCL-masked (black = masked), 2-98% stretch", fontsize=9)
    ax.set_xlabel("UTM 20S easting (km)"); ax.set_ylabel("northing (km)")
    viz.save(fig, config.FIGURES / "01_smoke_truecolor.png")
    print("geotiff ->", out)


if __name__ == "__main__":
    main()
