"""Network layer: Planetary Computer STAC search, signing, windowed reads via stackstac.

Every read uses rescale=False; scaling is done by src.harmonize keyed on each
scene's processing baseline and matched by timestamp.
"""
import logging
import time
from collections import defaultdict

from concurrent.futures import ThreadPoolExecutor

import dask
import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
import stackstac
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

import config
from src.grid import Grid
from src.harmonize import dn_to_reflectance, match_offsets_to_times, parse_baseline
from src.masking import median_composite, mosaic_same_instant, scl_valid

log = logging.getLogger(__name__)


def _install_requests_timeout(default=(20, 90)):
    """pystac-client and planetary-computer issue HTTP calls with no timeout; on a link that
    stalls mid-response they block forever. Give every requests call a default timeout so the
    stall becomes an exception that _retry can handle."""
    import requests
    if getattr(requests.Session.request, "_has_default_timeout", False):
        return
    orig = requests.Session.request

    def request(self, method, url, **kw):
        if kw.get("timeout") is None:
            kw["timeout"] = default
        return orig(self, method, url, **kw)
    request._has_default_timeout = True
    requests.Session.request = request


_install_requests_timeout()
if config.FORCE_IPV4:
    from src import ipv4_proxy
    ipv4_proxy.force_ipv4_for_python()
    ipv4_proxy.start()   # sets GDAL_HTTP_PROXY; pebble workers inherit the environment
# Reads are network-latency bound, not CPU bound: use many more threads than cores.
dask.config.set(scheduler="threads", num_workers=24)
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3",
                GDAL_HTTP_TIMEOUT="300", GDAL_HTTP_CONNECTTIMEOUT="20",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff")
# rasterio 1.5 logs a CPLE_NotSupported warning for every stackstac warp option; harmless noise.
logging.getLogger("rasterio").setLevel(logging.ERROR)
logging.getLogger("rasterio._env").setLevel(logging.ERROR)
_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _retry(lambda: pystac_client.Client.open(config.STAC_URL, modifier=pc.sign_inplace))
    return _CLIENT


def _retry(fn, tries=6, wait=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            log.warning("retry %d after error: %s | cause: %r", k + 1, e, getattr(e, "__cause__", None))
            time.sleep(wait * (k + 1))


def dedupe_reprocessed(items):
    """ESA reprocessing leaves two products for one (acquisition, tile): the original and a
    reprocessed copy with the same timestamp. Keep the newest processing (highest baseline,
    then latest processing time in the product id). Counting both doubles reads and gives
    one acquisition two votes in the median."""
    best = {}
    for it in items:
        key = (it.datetime.replace(microsecond=0), it.properties.get("s2:mgrs_tile"))
        rank = (parse_baseline(it.properties.get("s2:processing_baseline")), it.id.split("_")[-1])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, it)
    return [v[1] for v in best.values()]


def search_s2(bbox_lonlat, window, max_cloud=config.MAX_SCENE_CLOUD):
    s = client().search(collections=[config.S2_COLLECTION], bbox=bbox_lonlat,
                        datetime=f"{window[0]}/{window[1]}", query={"eo:cloud_cover": {"lt": max_cloud}})
    items = _retry(lambda: list(s.items()))
    kept = dedupe_reprocessed(items)
    if len(kept) != len(items):
        log.info("dropped %d superseded (reprocessed-duplicate) items", len(items) - len(kept))
    return sorted(kept, key=lambda i: i.datetime)


def group_acquisitions(items):
    """Group tile items by acquisition instant (same datatake -> identical datetime)."""
    g = defaultdict(list)
    for it in items:
        g[it.datetime.replace(microsecond=0)].append(it)
    return dict(sorted(g.items()))


def least_cloudy_acquisitions(items, n):
    acq = group_acquisitions(items)
    ranked = sorted(acq.items(), key=lambda kv: np.mean([i.properties["eo:cloud_cover"] for i in kv[1]]))
    keep = ranked[:n]
    return [it for _, its in sorted(keep) for it in its]


_TOKENS = {}


def _token(account, container, margin_s=900):
    """One SAS token per (account, container), refreshed only when < margin_s from expiry.
    Requesting a token per read hammered the SAS API into HTTP 429 and stalled the whole fetch."""
    from datetime import datetime, timezone

    import planetary_computer.sas as sas
    tok = _TOKENS.get((account, container))
    now = datetime.now(timezone.utc)
    if tok is None or (tok.expiry - now).total_seconds() < margin_s:
        tok = _retry(lambda: sas.get_token(account, container), tries=8, wait=30)
        _TOKENS[(account, container)] = tok
    return tok.token


def sign_href(href):
    base = href.split("?")[0]
    if ".blob.core.windows.net/" not in base:
        return base
    account = base.split("//")[1].split(".")[0]
    container = base.split(".blob.core.windows.net/")[1].split("/")[0]
    return base + "?" + _token(account, container)


def resign(items):
    """Fresh SAS signatures on clones of `items`, using the shared token cache (no API call
    unless a token is close to expiry)."""
    out = []
    for it in items:
        it = it.clone()
        for a in it.assets.values():
            a.href = sign_href(a.href)
        out.append(it)
    return out


def _stack(items, assets, grid: Grid, resampling, chunks=1024):
    return stackstac.stack(
        items, assets=assets, epsg=grid.epsg, resolution=grid.resolution, bounds=grid.bounds,
        resampling=resampling, rescale=False, dtype="uint16", fill_value=np.uint16(0),
        chunksize=chunks, snap_bounds=False, xy_coords="topleft",
        gdal_env=stackstac.DEFAULT_GDAL_ENV.updated(always=dict(GDAL_HTTP_TIMEOUT="300", GDAL_HTTP_CONNECTTIMEOUT="20",
                                                                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3")),
    )


def check_stack_grid(stack, grid: Grid):
    if stack.shape[-2:] != grid.shape:
        raise AssertionError(f"stack shape {stack.shape[-2:]} != grid {grid.shape}")
    x0 = float(stack.x.values[0]); y0 = float(stack.y.values[0])
    if abs(x0 - grid.bounds[0]) > 1e-6 or abs(y0 - grid.bounds[3]) > 1e-6:
        raise AssertionError(f"stack origin ({x0},{y0}) != grid origin ({grid.bounds[0]},{grid.bounds[3]})")


CATEGORICAL_ASSETS = (config.SCL_ASSET, "data")   # SCL and Esri land-cover class codes


def resampling_for(asset):
    """Class-code rasters (SCL, land cover) must use nearest; interpolating class codes is meaningless."""
    return Resampling.nearest if asset in CATEGORICAL_ASSETS else Resampling.bilinear


def _worker_read(item_dict, asset, grid_args):
    """Runs in a child process: one (item, asset) read over the whole grid via stackstac.
    Returns (raw DN uint16 array, stackstac time coordinate as ISO string)."""
    import logging as _l
    import pystac
    _l.getLogger("rasterio").setLevel(_l.ERROR)
    grid = Grid(*grid_args)
    it = pystac.Item.from_dict(item_dict, preserve_dict=False)   # hrefs pre-signed by the parent process
    st = _stack([it], [asset], grid, resampling_for(asset), chunks=max(grid.shape))
    check_stack_grid(st, grid)
    return st[0, 0].values.astype(np.uint16), str(st.time.values[0])


def _pieces(grid: Grid, n):
    """Split `grid` into n x n sub-grids (row/col pixel slices + sub-Grid)."""
    H, W = grid.shape
    ys = np.linspace(0, H, n + 1).astype(int); xs = np.linspace(0, W, n + 1).astype(int)
    out = []
    r = grid.resolution
    for i in range(n):
        for j in range(n):
            b = (grid.bounds[0] + xs[j] * r, grid.bounds[3] - ys[i + 1] * r,
                 grid.bounds[0] + xs[j + 1] * r, grid.bounds[3] - ys[i] * r)
            out.append(((i, j), slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]), Grid(grid.epsg, b, r)))
    return out


def fetch_items_watchdog(items, assets, grid: Grid, resume_dir=None, workers=4, timeout=600, tries=40, split=3):
    """Read every (item, asset) in killable worker processes, in split x split sub-windows.

    GDAL reads on a flaky link can stall forever without honouring GDAL_HTTP_TIMEOUT / LOW_SPEED
    settings; an in-process read stuck like that blocks everything. Here a stuck read is killed
    and retried. Small sub-window reads (~1.5 MB for a 10 m band) each finish inside the timeout
    even when the link crawls, and each is cached, so a kill never throws away much progress."""
    from concurrent.futures import TimeoutError as FTimeout

    from pebble import ProcessPool
    pieces = _pieces(grid, split)
    results, attempts, parts = {}, {}, {}
    todo = []
    for i in range(len(items)):
        for a in assets:
            full = resume_dir / f"{items[i].id}_{a}.npz" if resume_dir is not None else None
            if full is not None and full.exists():
                z = np.load(full)
                results[(i, a)] = (z["a"], str(z["t"]))
                continue
            for (pij, ys, xs, sg) in pieces:
                pf = resume_dir / f"{items[i].id}_{a}_p{pij[0]}{pij[1]}.npz" if resume_dir is not None else None
                if pf is not None and pf.exists():
                    z = np.load(pf)
                    parts[(i, a, pij)] = (z["a"], str(z["t"]))
                else:
                    todo.append((i, a, pij))
    total = len(items) * len(assets) * len(pieces)
    log.info("watchdog fetch: %d (item, asset) reads; %d sub-window reads still to fetch of %d; %d workers, %ds timeout",
             len(items) * len(assets), len(todo), total, workers, timeout)
    pg = {pij: (ys, xs, sg) for (pij, ys, xs, sg) in pieces}
    with ProcessPool(max_workers=workers) as pool:
        def sched(j):
            i, a, pij = j
            sg = pg[pij][2]
            d = resign([items[i]])[0].to_dict()
            d["links"] = []   # no root/collection links: workers must not call back to the STAC API
            return pool.schedule(_worker_read, args=(d, a, (sg.epsg, sg.bounds, sg.resolution)), timeout=timeout)
        pending = {j: sched(j) for j in todo}
        retry_at = {}
        done = 0
        while pending or retry_at:
            for j, t_ in list(retry_at.items()):
                if time.time() >= t_:
                    del retry_at[j]
                    pending[j] = sched(j)
            for j, fut in list(pending.items()):
                if not fut.done():
                    continue
                del pending[j]
                i, a, pij = j
                try:
                    arr, t = fut.result()
                except Exception as e:  # noqa: BLE001  (includes pebble's TimeoutError on a killed worker)
                    attempts[j] = attempts.get(j, 0) + 1
                    kind = "timeout (worker killed)" if isinstance(e, FTimeout) else str(e)[:150]
                    if attempts[j] >= tries:
                        raise RuntimeError(f"read {items[i].id} {a} {pij} failed {tries} times: {kind}") from e
                    delay = min(300, 10 * 2 ** min(attempts[j], 5))
                    if not isinstance(e, FTimeout) and attempts[j] % 3 == 0:
                        _TOKENS.clear()   # repeated immediate errors: maybe an expired/revoked token
                    log.warning("read %s %s %s attempt %d failed: %s; retry in %ds", items[i].id[-30:], a, pij,
                                attempts[j], kind[:80], delay)
                    retry_at[j] = time.time() + delay
                    continue
                parts[j] = (arr, t)
                if resume_dir is not None:
                    np.savez(resume_dir / f"{items[i].id}_{a}_p{pij[0]}{pij[1]}.npz", a=arr, t=t)
                done += 1
                if done % 20 == 0 or not pending:
                    log.info("  sub-window reads done %d/%d", done, len(todo))
            time.sleep(0.5)
    # assemble pieces into full arrays
    for i in range(len(items)):
        for a in assets:
            if (i, a) in results:
                continue
            full = np.zeros(grid.shape, np.uint16)
            ts = set()
            for (pij, ys, xs, sg) in pieces:
                arr, t = parts[(i, a, pij)]
                full[ys, xs] = arr
                ts.add(t)
            if len(ts) != 1:
                raise AssertionError(f"sub-windows of {items[i].id} {a} disagree on time: {ts}")
            results[(i, a)] = (full, ts.pop())
    return results


def composite(items, grid: Grid, bands=None, progress=True, resume_dir=None, workers=4, timeout=600, **_):
    """Cloud-masked median composite on `grid`. Returns (refl (B,Y,X), clear_count (Y,X), meta).

    Raw DN (stackstac rescale=False) -> offset matched to each time step by TIMESTAMP ->
    reflectance -> SCL mask -> same-instant mosaic -> per-pixel median + clear count."""
    bands = list(bands or config.BANDS)
    assets = bands + [config.SCL_ASSET]
    res = fetch_items_watchdog(items, assets, grid, resume_dir, workers, timeout)
    H, W = grid.shape
    T = len(items)
    times = np.array([np.datetime64(res[(i, bands[0])][1].replace("Z", "")) for i in range(T)])
    for i in range(T):
        for a in assets:
            if np.datetime64(res[(i, a)][1].replace("Z", "")) != times[i]:
                raise AssertionError(f"assets of item {items[i].id} disagree on time")
    scenes = [(it.datetime, it.properties.get("s2:processing_baseline")) for it in items]
    offsets = match_offsets_to_times(times, scenes, tol_seconds=1.0)
    dn = np.zeros((T, len(bands), H, W), np.uint16)
    scl = np.zeros((T, H, W), np.uint8)
    for i in range(T):
        for bi, b in enumerate(bands):
            dn[i, bi] = res[(i, b)][0]
        scl[i] = res[(i, config.SCL_ASSET)][0].astype(np.uint8)
    del res
    out = np.full((len(bands), H, W), np.nan, np.float32)
    cnt = np.zeros((H, W), np.uint16)
    for y0 in range(0, H, 256):
        ys = slice(y0, min(H, y0 + 256))
        refl = dn_to_reflectance(dn[:, :, ys], offsets[:, None, None, None])
        valid = scl_valid(scl[:, ys], config.SCL_MASK_VALUES)
        vref = np.where(valid[:, None], refl, np.nan)
        vref, _ = mosaic_same_instant(vref, times)   # one acquisition = one look, even across tiles
        c, n = median_composite(vref, np.all(np.isfinite(vref), axis=1))
        out[:, ys] = c
        cnt[ys] = n
    meta = {
        "n_items": T, "n_time_steps": int(T), "n_acquisitions": int(len(np.unique(times))),
        "baselines": sorted({str(b) for _, b in scenes}),
        "offsets_applied": sorted({int(o) for o in offsets}),
        "dates": sorted({str(np.datetime64(t, "D")) for t in times}),
        "reader": "stackstac per (item, asset) in watchdog worker processes",
    }
    return out, cnt, meta


def _read_overview(href, grid: Grid, resampling):
    """Windowed read of one asset onto `grid`, from the coarsest COG overview that is
    still at least as fine as the target resolution (stackstac always reads full res,
    which made a 130 km recon ~25x slower). rescale is never applied: raw DN out."""
    def go():
        with rasterio.Env(**GDAL_ENV):
            with rasterio.open(href) as src:
                native = src.res[0]
                facs = src.overviews(1)
            lvl = None
            for i, f in enumerate(facs):
                if native * f <= grid.resolution + 1e-6:
                    lvl = i
            kw = {} if lvl is None else {"overview_level": lvl}
            with rasterio.open(href, **kw) as src:
                with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.shape[1], height=grid.shape[0],
                               resampling=resampling, src_nodata=0, nodata=0) as vrt:
                    return vrt.read(1)
    return _retry(go)


def coarse_composite(items, grid: Grid, bands, workers=8):
    """Coarse median composite for recon. Reads item-by-item, so each item's offset comes
    from its own metadata; acquisitions are matched by timestamp like the stackstac path."""
    acq = group_acquisitions(items)
    times = list(acq)
    offsets = match_offsets_to_times([np.datetime64(t.replace(tzinfo=None)) for t in times],
                                     [(it.datetime, it.properties.get("s2:processing_baseline")) for it in items])
    H, W = grid.shape
    jobs = [(ai, it, a) for ai, t in enumerate(times) for it in acq[t] for a in list(bands) + [config.SCL_ASSET]]
    done = [0]

    def one(j):
        a = _read_overview(j[1].assets[j[2]].href, grid, Resampling.nearest if j[2] == config.SCL_ASSET else Resampling.bilinear)
        done[0] += 1
        if done[0] % 20 == 0 or done[0] == len(jobs):
            log.info("  coarse reads %d/%d", done[0], len(jobs))
        return a
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    dn = np.zeros((len(times), len(bands), H, W), np.uint16)
    scl = np.zeros((len(times), H, W), np.uint8)
    bidx = {b: i for i, b in enumerate(bands)}
    for (ai, it, a), arr in zip(jobs, res):  # first-valid mosaic of tiles within one acquisition
        tgt = scl[ai] if a == config.SCL_ASSET else dn[ai, bidx[a]]
        fill = (tgt == 0) & (arr > 0)
        tgt[fill] = arr[fill]
    out = np.full((len(bands), H, W), np.nan, np.float32)
    cnt = np.zeros((H, W), np.uint16)
    for y0 in range(0, H, 256):
        ys = slice(y0, min(H, y0 + 256))
        refl = dn_to_reflectance(dn[:, :, ys], offsets[:, None, None, None])
        valid = scl_valid(scl[:, ys], config.SCL_MASK_VALUES)
        c, n = median_composite(refl, valid)
        out[:, ys] = c; cnt[ys] = n
    meta = {"n_items": len(items), "n_acquisitions": len(times),
            "baselines": sorted({str(it.properties.get("s2:processing_baseline")) for it in items}),
            "offsets_applied": sorted({int(o) for o in offsets}),
            "dates": sorted({t.strftime("%Y-%m-%d") for t in times}), "reader": "overview"}
    return out, cnt, meta


def search_lulc(bbox_lonlat, year):
    s = client().search(collections=[config.LULC_COLLECTION], bbox=bbox_lonlat,
                        datetime=f"{year}-01-01/{year}-12-31")
    items = _retry(lambda: list(s.items()))
    items = [i for i in items if str(i.properties.get("start_datetime", ""))[:4] == str(year)]
    return items


def lulc_available_years(bbox_lonlat):
    s = client().search(collections=[config.LULC_COLLECTION], bbox=bbox_lonlat)
    return sorted({int(str(i.properties["start_datetime"])[:4]) for i in _retry(lambda: list(s.items()))})


def read_lulc(items, grid: Grid, resume_dir=None):
    """Class-code raster on `grid` (nearest resampling: class codes must not be interpolated).
    Read through the watchdog pool, like the Sentinel-2 bands."""
    res = fetch_items_watchdog(items, ["data"], grid, resume_dir=resume_dir, workers=4, timeout=300)
    out = np.zeros(grid.shape, np.uint16)
    for i in range(len(items)):  # first non-nodata wins
        a = res[(i, "data")][0]
        fill = (out == 0) & (a > 0)
        out[fill] = a[fill]
    return out
