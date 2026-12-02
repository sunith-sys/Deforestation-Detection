"""Phase 10: interactive Folium map (all overlays reprojected to EPSG:4326, masks block-MAX
downsampled) with a before/after swipe and the headline numbers baked into the page,
plus a gallery of the N largest detected clearings as full-resolution before/after crops."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import folium  # noqa: E402
import numpy as np  # noqa: E402
from branca.element import Element  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from scipy import ndimage  # noqa: E402

import config  # noqa: E402
from src import viz  # noqa: E402
from src.overlay import block_max_transform, block_reduce, mask_rgba, rgb_rgba, to_4326  # noqa: E402
from src.products import aoi_grid, load_composite, load_label  # noqa: E402

PX_HA = config.RESOLUTION ** 2 / 1e4
RGB_F = 2      # composite display downsample (mean is fine for imagery)
MASK_F = 2     # mask downsample, block-MAX


def rd(name):
    p = config.DATA_PROCESSED / name
    return json.loads(p.read_text()) if p.exists() else {}


def read_mask(name):
    import rasterio
    with rasterio.open(config.DATA_PROCESSED / name) as src:
        return src.read(1).astype(bool)


def rgb_overlay(refl, grid, stretch_valid=None):
    b = {n: i for i, n in enumerate(config.BANDS)}
    rgb = refl[[b["B04"], b["B03"], b["B02"]]]
    small = np.stack([block_reduce(c, RGB_F, "mean") for c in rgb])
    img, bounds = to_4326(small, block_max_transform(grid.transform, RGB_F), grid.crs, resampling=Resampling.bilinear)
    disp = viz.stretch(img)
    disp[~np.all(np.isfinite(img), axis=0)] = np.nan
    return rgb_rgba(disp), bounds


def mask_overlay(mask, grid, color):
    small = block_reduce(mask.astype(np.float32), MASK_F, "max")
    img, bounds = to_4326(small, block_max_transform(grid.transform, MASK_F), grid.crs, resampling=Resampling.nearest, nodata=0)
    return mask_rgba(img, color), bounds


def main():
    grid = aoi_grid()
    r0, *_ = load_composite("t0"); r1, *_ = load_composite("t1")
    base = read_mask("baseline_change_t0_t1.tif")
    unet_p = config.DATA_INTERIM / "unet_change_t0_t1.npy"
    unet = np.load(unet_p) if unet_p.exists() else None
    L0, V0, *_ = load_label("t0")
    inpe_p = config.DATA_INTERIM / "inpe_clearcut.npy"
    inpe = np.load(inpe_p) if inpe_p.exists() else None
    br, cr = rd("baseline_report.json"), rd("change_compare_report.json")

    w, s, e, n = config.AOI
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=12, tiles=None, control_scale=True)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery (basemap, date varies)", name="Satellite basemap (Esri)").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

    img0, b0 = rgb_overlay(r0, grid); img1, b1 = rgb_overlay(r1, grid)
    w0, w1 = config.DATE_WINDOWS["t0"], config.DATE_WINDOWS["t1"]
    folium.raster_layers.ImageOverlay(img0, bounds=b0, name=f"S2 composite {w0[0]}..{w0[1]}", show=True).add_to(m)
    folium.raster_layers.ImageOverlay(img1, bounds=b1, name=f"S2 composite {w1[0]}..{w1[1]} (swipe)", show=True,
                                      className="swipe-after").add_to(m)
    for nm, mask, col, show in [
        ("Esri forest 2021 (label)", L0 & V0, (0, 140, 60), False),
        ("dNBR baseline change 2021->2025", base, (255, 0, 160), True),
        ("U-Net change 2021->2025", unet, (255, 220, 0), False),
        ("INPE reference clear-cut", inpe, (255, 120, 0), False),
    ]:
        if mask is None:
            continue
        img, bb = mask_overlay(mask, grid, col)
        folium.raster_layers.ImageOverlay(img, bounds=bb, name=nm, show=show, opacity=0.85).add_to(m)
    from src.infer import prob_cache_path
    if (config.DATA_PROCESSED / "unet_best.pt").exists() and prob_cache_path("t0").exists():
        f0 = np.load(prob_cache_path("t0")) > 0.5
        img, bb = mask_overlay(f0, grid, (40, 200, 90))
        folium.raster_layers.ImageOverlay(img, bounds=bb, name="U-Net forest 2021", show=False, opacity=0.6).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#ffff00", weight=2, fill=False, name="AOI").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    # headline numbers baked into the page
    rows = cr.get("rows", [])
    tbl = "".join(f"<tr><td>{r['period']}</td><td>{r['method'][:28]}</td><td>{r['reference'][:18]}</td>"
                  f"<td>{r['iou']:.3f}</td><td>{r['f1']:.3f}</td></tr>" for r in rows)
    ha_b = br.get("t0_t1", {}).get("flagged_ha", float("nan"))
    ha_u = cr.get("full_aoi_flagged_ha_2021_2025", {}).get("U-Net change (forest t0 & non-forest t1)", float("nan"))
    html = f"""
    <div style="position:fixed;bottom:18px;left:10px;z-index:9999;background:rgba(255,255,255,.93);padding:8px 10px;
         font:11px/1.35 system-ui,sans-serif;max-width:470px;border-radius:6px;box-shadow:0 1px 6px rgba(0,0,0,.4)">
    <b>Deforestation detection, Rondonia (Sentinel-2 L2A, 10 m, UTM 20S)</b><br>
    AOI {config.AOI} &mdash; {config.AOI_SOURCE}<br>
    Dry-season medians {w0[0]}..{w0[1]} vs {w1[0]}..{w1[1]}; BOA offset keyed on processing baseline.<br>
    dNBR baseline flagged <b>{ha_b:.1f} ha</b> (threshold {br.get('t0_t1', {}).get('threshold', float('nan')):.3f}, from AOI histogram);
    U-Net change flagged <b>{ha_u:.1f} ha</b> (whole AOI).<br>
    Scores on held-out geographic test blocks, change class:
    <table style="border-collapse:collapse;font-size:10px" border=1 cellpadding=2>
    <tr><th>period</th><th>method</th><th>reference</th><th>IoU</th><th>F1</th></tr>{tbl}</table>
    U-Net = distilled from Esri 10 m land cover (not ground truth). Reference: {cr.get('R2_source', 'n/a')[:70]}.<br>
    Overlays reprojected to EPSG:4326; masks downsampled x{MASK_F} by block-max. Drag the slider to swipe 2021 | 2025.
    </div>
    <div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:9999;background:#fff;padding:4px 8px;
         border-radius:4px;font:12px system-ui"> 2021 &#8592; <input id="swipe" type="range" min="0" max="100" value="50"
         style="width:260px;vertical-align:middle"> &#8594; 2025</div>
    """
    m.get_root().html.add_child(Element(html))
    js = """
    <script>
    (function(){
      function clip(){
        var s=document.getElementById('swipe'); var img=document.querySelector('img.swipe-after');
        if(!s||!img) return;
        var mapEl=img.closest('.leaflet-container'); var mr=mapEl.getBoundingClientRect(); var ir=img.getBoundingClientRect();
        var x=mr.left+mr.width*s.value/100; var k=img.offsetWidth/ir.width;
        var left=Math.max(0,(x-ir.left)*k);
        img.style.clipPath='inset(0 0 0 '+left+'px)';
      }
      document.addEventListener('input',function(e){if(e.target.id==='swipe')clip();});
      var t=setInterval(function(){var mp=document.querySelector('.leaflet-container');
        if(mp&&document.querySelector('img.swipe-after')){clearInterval(t);
          for(var k in window){ if(k.indexOf('map_')===0 && window[k] && window[k].on){ window[k].on('move zoom zoomend moveend viewreset',clip);} }
          clip();}},300);
    })();
    </script>"""
    m.get_root().html.add_child(Element(js))
    out = config.MAPS / "deforestation_map.html"
    m.save(str(out))
    print("map ->", out, f"({out.stat().st_size / 1e6:.1f} MB)")

    # ---------------- gallery of the N largest detected clearings (baseline), full resolution
    N = 8
    lab, nl = ndimage.label(base, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    order = np.argsort(sizes)[::-1][:min(N, nl)]
    objs = ndimage.find_objects(lab)
    b = {nm: i for i, nm in enumerate(config.BANDS)}
    fig, axs = viz.plt.subplots(len(order), 2, figsize=(10, 5 * len(order)), layout="constrained")
    axs = np.atleast_2d(axs)
    gal = []
    from pyproj import Transformer
    tr = Transformer.from_crs(grid.epsg, 4326, always_xy=True)
    for row, li in zip(axs, order):
        sl = objs[li - 1]
        cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        half = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) // 2 + 25
        half = max(half, 40)
        ys = slice(max(0, cy - half), min(grid.shape[0], cy + half)); xs = slice(max(0, cx - half), min(grid.shape[1], cx + half))
        crops = viz.shared_stretch([r0[[b["B04"], b["B03"], b["B02"]], ys, xs], r1[[b["B04"], b["B03"], b["B02"]], ys, xs]])
        ha = sizes[li] * PX_HA
        x, y = grid.transform * (cx, cy)
        lon, lat = tr.transform(x, y)
        in_unet = bool(unet[lab == li].mean() > 0.3) if unet is not None else None
        in_inpe = bool(inpe[lab == li].mean() > 0.3) if inpe is not None else None
        gal.append({"ha": float(ha), "lon": lon, "lat": lat, "unet_agrees": in_unet, "inpe_agrees": in_inpe})
        outline = ndimage.binary_dilation(lab[ys, xs] == li, iterations=2) & ~(lab[ys, xs] == li)
        for ax, img, t in ((row[0], crops[0], f"{w0[0][:4]} dry season"), (row[1], crops[1], f"{w1[0][:4]} dry season")):
            ax.imshow(img, interpolation="nearest")
            ax.contour(outline, levels=[0.5], colors="magenta", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{t}: clearing {ha:.1f} ha at {lat:.4f}, {lon:.4f}\nU-Net agrees: {in_unet}, INPE agrees: {in_inpe} "
                         f"(10 m px, crop {(xs.stop - xs.start) * 10 / 1000:.1f} km)", fontsize=8)
    fig.suptitle("Largest dNBR-detected clearings, before/after at full 10 m resolution (shared stretch per pair)")
    viz.save(fig, config.FIGURES / "10_gallery_largest_clearings.png")
    (config.DATA_PROCESSED / "gallery.json").write_text(json.dumps(gal, indent=1))


if __name__ == "__main__":
    main()
