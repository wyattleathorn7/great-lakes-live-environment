"""NASA HLS v2 acquisition + single-mosaic compositor for LIVE LEAF COLOR.

Harmonized Landsat Sentinel-2 (HLS) v2.0 is produced by NASA at 30 m on a
common MGRS/UTM grid: HLSL30 (Landsat 8/9 OLI) and HLSS30 (Sentinel-2A/B/C
MSI).  Both collections are queried through the Microsoft Planetary
Computer STAC API and feed ONE temporal mosaic on the shared Great Lakes
canvas.  There are no per-tile/per-lake gradients: every scene is read into
the same canvas, the newest clear observation wins at each pixel, and the
phenology phase is computed once over the whole field.

Fmask v2.0 bits (LP DAAC HLS User Guide):
  0 cirrus (reserved), 1 cloud, 2 adjacent to cloud/shadow, 3 cloud shadow,
  4 snow/ice, 5 water, 6-7 aerosol level.
Surface-reflectance bands are int16 scaled by 0.0001 with fill -9999.
"""

import datetime as dt
import os
import re

import numpy as np

from geospatial_utils import load_bounds

# A single stalled COG request must not hang a weekly build.  GDAL otherwise
# waits indefinitely on a dead S3/HTTP connection.
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
os.environ.setdefault("GDAL_HTTP_CONNECTTIMEOUT", "20")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")

COLLECTIONS = ("hls2-l30", "hls2-s30")
PLATFORM = {"hls2-l30": "l30", "hls2-s30": "s30"}

# HLS keeps native sensor band names.  L30: B05=NIR, B06=SWIR1.
# S30: B08=NIR, B11=SWIR1.  Blue/green/red are B02/B03/B04 on both.
BANDS = {
    "hls2-l30": {"blue": "B02", "green": "B03", "red": "B04",
                 "nir": "B05", "swir": "B06"},
    "hls2-s30": {"blue": "B02", "green": "B03", "red": "B04",
                 "nir": "B08", "swir": "B11"},
}

FILL = -9999
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TILE_RE = re.compile(r"\.(T\d{2}[A-Z]{3})\.")


def _bbox(bounds):
    return [bounds["lon_min"], bounds["lat_min"],
            bounds["lon_max"], bounds["lat_max"]]


def tile_id(item):
    """MGRS tile id from an HLS item id (HLS.S30.T15TVH...)."""
    m = TILE_RE.search(item.id or "")
    return m.group(1) if m else None


def overlap_area(item, bounds):
    """Approximate lon/lat bbox overlap in square degrees (0 if disjoint)."""
    b = item.bbox
    if not b or len(b) < 4:
        return 0.0
    w = min(bounds["lon_max"], b[2]) - max(bounds["lon_min"], b[0])
    h = min(bounds["lat_max"], b[3]) - max(bounds["lat_min"], b[1])
    return max(0.0, w) * max(0.0, h)


def search_items(bounds, lookback_days=45, max_items=20000):
    """All HLS L30/S30 items intersecting the basin inside the window."""
    import pystac_client
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=int(lookback_days))
    cat = pystac_client.Client.open(STAC_URL)
    search = cat.search(
        collections=list(COLLECTIONS), bbox=_bbox(bounds),
        datetime=f"{start.isoformat()}/{end.isoformat()}", limit=1000)
    out = []
    for item in search.items():
        if item.collection_id not in COLLECTIONS:
            continue
        if not tile_id(item) or overlap_area(item, bounds) <= 0.0:
            continue
        keys = set(item.assets)
        if not {"Fmask"} <= keys:
            continue
        if not {"B02", "B03", "B04"} <= keys:
            continue
        out.append(item)
        if len(out) >= int(max_items):
            break
    return out


def _scene_date(item):
    try:
        return item.datetime.date()
    except Exception:
        return None


def select_scenes(items, max_per_tile=6, max_cloud=90.0):
    """Newest usable scenes per MGRS tile, spread across the window.

    HLS revisits every 2-3 days, but clouds are common.  The two newest
    scenes from each platform are kept, then the remaining slots are placed
    at even date targets so the phenology rules see an actual lookback
    trajectory instead of six copies of the same afternoon.
    """
    groups = {}
    for item in items:
        tid = tile_id(item)
        d = _scene_date(item)
        if not tid or d is None:
            continue
        groups.setdefault(tid, []).append(item)

    scenes = []
    for tid, group in groups.items():
        group.sort(key=lambda it: it.datetime, reverse=True)
        # Prefer low-cloud scenes, but never drop a tile entirely: a very
        # cloudy scene can still contain clear pixels the compositor needs.
        usable = [it for it in group
                  if float(it.properties.get("eo:cloud_cover", 0.0) or 0.0)
                  <= max_cloud]
        group = usable or group

        seen = set()
        deduped = []
        for it in group:
            key = (it.collection_id, _scene_date(it))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(it)

        chosen, picked = [], set()
        for col in COLLECTIONS:
            for it in [x for x in deduped if x.collection_id == col][:2]:
                if it.id not in picked:
                    chosen.append(it)
                    picked.add(it.id)

        want = int(max_per_tile) - len(chosen)
        remaining = [it for it in deduped if it.id not in picked]
        if want > 0 and remaining:
            dates = sorted({_scene_date(it) for it in deduped
                            if _scene_date(it)})
            if dates:
                lo, hi = dates[0], dates[-1]
                targets = [lo + dt.timedelta(
                    days=(hi - lo).days * (k + 1) / (want + 1))
                    for k in range(want)]
                for t in targets:
                    avail = [it for it in remaining if it.id not in picked]
                    if not avail:
                        break
                    pick = min(avail, key=lambda it: abs(
                        (_scene_date(it) - t).days))
                    chosen.append(pick)
                    picked.add(pick.id)
        for it in deduped:
            if len(chosen) >= int(max_per_tile):
                break
            if it.id not in picked:
                chosen.append(it)
                picked.add(it.id)
        scenes.extend(chosen[:int(max_per_tile)])

    # Globally newest-first so the first valid observation at every pixel is
    # the newest observation available for that pixel.
    scenes.sort(key=lambda it: it.datetime, reverse=True)
    return scenes


def decode_hls_fmask(fmask):
    """Decode HLS v2 Fmask bits into clear/cloud/snow/water/aerosol masks."""
    f = np.asarray(fmask)
    if f.dtype != np.uint8:
        f = np.clip(np.nan_to_num(f, nan=255), 0, 255).astype(np.uint8)
    valid = f != 255
    cloud = ((f & 0b00001110) != 0) | ~valid  # bit 0 reserved; 1-3 cloud
    snow = (f & 0b00010000) != 0
    water = (f & 0b00100000) != 0
    aerosol = (f >> 6) & 3
    clear = valid & ~cloud & ~snow & ~water & (aerosol < 3)
    return {"valid": valid, "cloud": cloud, "snow": snow,
            "water": water, "aerosol": aerosol, "clear": clear}


def _scene_geometry(item, bounds):
    """Canvas window/shape/offset for one HLS scene in EPSG:4326."""
    import rasterio
    from rasterio.enums import Resampling as RS
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window, from_bounds

    red_key = BANDS[item.collection_id]["red"]
    href = item.assets[red_key].href
    H, W = bounds["canvas_height"], bounds["canvas_width"]
    try:
        with rasterio.open(href) as src:
            with WarpedVRT(src, crs="EPSG:4326",
                           resampling=RS.nearest) as vrt:
                win = from_bounds(bounds["lon_min"], bounds["lat_min"],
                                  bounds["lon_max"], bounds["lat_max"],
                                  vrt.transform)
                r0 = max(int(win.row_off), 0)
                r1 = min(int(win.row_off + win.height), vrt.height)
                c0 = max(int(win.col_off), 0)
                c1 = min(int(win.col_off + win.width), vrt.width)
                if r1 <= r0 or c1 <= c0 or win.height <= 0 or win.width <= 0:
                    return None
                out_h = max(1, int(round((r1 - r0) / win.height * H)))
                out_w = max(1, int(round((c1 - c0) / win.width * W)))
                or0 = int(round((r0 - win.row_off) / win.height * H))
                oc0 = int(round((c0 - win.col_off) / win.width * W))
                return {
                    "window": Window(c0, r0, c1 - c0, r1 - r0),
                    "shape": (out_h, out_w),
                    "offset": (or0, oc0),
                }
    except Exception:
        return None


def _read_patch(href, geom, resampling, nodata=None, out_shape=None):
    import rasterio
    from rasterio.enums import Resampling as RS
    from rasterio.vrt import WarpedVRT
    rs = RS.average if resampling == "average" else RS.nearest
    with rasterio.open(href) as src:
        src_nodata = nodata if nodata is not None else src.nodata
        dst_nodata = np.nan if resampling == "average" else src_nodata
        kwargs = {"crs": "EPSG:4326", "src_nodata": src_nodata,
                  "dst_nodata": dst_nodata}
        if resampling == "average":
            kwargs["dtype"] = "float32"
        with WarpedVRT(src, **kwargs) as vrt:
            return vrt.read(1, window=geom["window"],
                            out_shape=out_shape or geom["shape"],
                            resampling=rs)


# A canvas pixel covers ~850 m, an HLS pixel 30 m, so one canvas pixel holds
# roughly 800 native pixels.  Screening cloud at canvas resolution therefore
# asks a single 30 m pixel to speak for the whole block.
SUBPIXEL = 8
CLEAR_FRACTION = 0.5


def _sub_shape(geom, factor=SUBPIXEL):
    """Oversampled patch shape used for subpixel cloud screening."""
    h, w = geom["shape"]
    f = max(1, int(factor))
    return max(1, int(h) * f), max(1, int(w) * f)


def _read_clear_fraction(href, geom, factor=SUBPIXEL, nodata=255):
    """Clear / snow flags per subpixel of one scene patch.

    The Fmask used to be read with nearest resampling straight to canvas
    resolution, so one 30 m pixel decided QA for a ~850 m canvas pixel and
    neighbouring canvas pixels landed on different overpasses.  Screening at
    `factor`x canvas resolution (about 106 m subpixels) keeps the QA decision
    coherent and lets the band average reject cloud instead of averaging it
    in.  The returned arrays are 0/1 on the subpixel grid.
    """
    arr = _read_patch(href, geom, "nearest", nodata=nodata,
                      out_shape=_sub_shape(geom, factor))
    f = np.clip(np.nan_to_num(arr.astype(np.float32), nan=nodata),
                0, 255).astype(np.uint8)
    qa = decode_hls_fmask(f)
    return (qa["clear"].astype(np.float32),
            qa["snow"].astype(np.float32))


def _pool_weighted(values, weights, shape, factor=SUBPIXEL):
    """Box-average `values` to canvas `shape`, weighted by `weights`.

    Both inputs are on the `factor`x subpixel grid.  Pixels with no valid
    value or zero weight are dropped from the mean, so a block that is half
    cloud keeps only the clear half instead of averaging cloud into the
    reflectance.
    """
    oh, ow = int(shape[0]), int(shape[1])
    f = max(1, int(factor))
    hh, ww = oh * f, ow * f

    def fit(a):
        out = np.full((hh, ww), np.nan, dtype=np.float64)
        y = min(hh, a.shape[0])
        x = min(ww, a.shape[1])
        out[:y, :x] = a[:y, :x]
        return out

    vals = fit(np.asarray(values, dtype=np.float64))
    wts = fit(np.asarray(weights, dtype=np.float64))
    good = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    num = np.where(good, vals * wts, 0.0).reshape(oh, f, ow, f).sum((1, 3))
    den = np.where(good, wts, 0.0).reshape(oh, f, ow, f).sum((1, 3))
    out = np.full((oh, ow), np.nan, dtype=np.float32)
    ok = den > 0
    out[ok] = (num[ok] / den[ok]).astype(np.float32)
    return out


def _ndvi_subpixels(red, nir):
    """NDVI per subpixel from averaged HLS reflectance, in physical units.

    Averaging reflectance over a window mixes fill into the mean, so a
    sentinel comparison can never detect it.  A real surface is never
    darker than zero, so non-positive reflectance is dropped here; without
    that guard a fill-contaminated subpixel divides by a near-zero
    denominator and yields NDVI values like -54 or +525.
    """
    valid = (np.isfinite(red) & np.isfinite(nir) &
             (red > 0.0) & (nir > 0.0))
    r = np.where(valid, red * 0.0001, np.nan)
    n = np.where(valid, nir * 0.0001, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = np.clip((n - r) / (n + r + 1e-6), -1.0, 1.0)
    return np.where(valid, nd, np.nan)


def _crop(full, offset, shape):
    h, w = shape
    or0, oc0 = offset
    H, W = full.shape
    out = np.zeros(shape, dtype=full.dtype)
    r0, c0 = max(or0, 0), max(oc0, 0)
    r1, c1 = min(or0 + h, H), min(oc0 + w, W)
    if r1 > r0 and c1 > c0:
        out[r0 - or0:r1 - or0, c0 - oc0:c1 - oc0] = full[r0:r1, c0:c1]
    return out


def _assign(full, patch, mask, offset):
    h, w = patch.shape
    or0, oc0 = offset
    H, W = full.shape
    r0, c0 = max(or0, 0), max(oc0, 0)
    r1, c1 = min(or0 + h, H), min(oc0 + w, W)
    if r1 <= r0 or c1 <= c0:
        return
    sub = full[r0:r1, c0:c1]
    ps = patch[r0 - or0:r1 - or0, c0 - oc0:c1 - oc0]
    ms = mask[r0 - or0:r1 - or0, c0 - oc0:c1 - oc0]
    sub[ms] = ps[ms]


def _coarse_date(obs_day, block=9):
    """Block-median date map: keeps granule regions, drops speckle.

    A raw date-boundary mask flags every 1-2 px date island the newest-clear
    rule leaves behind, which is most of the canvas, so feathering it washes
    the whole map toward its local mean.  Medianing the date over `block`
    pixels keeps the large acquisition footprints (the ones that actually
    read as rectangles) and erases the isolated islands.
    """
    H, W = obs_day.shape
    b = max(int(block), 1)
    bh, bw = H // b, W // b
    if bh == 0 or bw == 0:
        return np.zeros_like(obs_day)
    a = obs_day[:bh * b, :bw * b].reshape(bh, b, bw, b).astype(np.float32)
    a = np.where(a > 0, a, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(a, axis=(1, 3))
    med = np.nan_to_num(med, nan=0.0)
    up = np.repeat(np.repeat(med, b, axis=0), b, axis=1)
    out = np.zeros_like(obs_day)
    out[:up.shape[0], :up.shape[1]] = up.astype(obs_day.dtype)
    return out


def _coarse_mode(grid, block=9):
    """Block-mode of an integer grid: keeps large regions, drops speckle.

    Scene codes are unordered, so a median is meaningless; the most common
    code in each block is the consensus of the acquisition that actually
    covers it.  Isolated 1-2 px scenes disappear, real granule footprints
    survive.
    """
    H, W = grid.shape
    b = max(int(block), 1)
    bh, bw = H // b, W // b
    out = np.zeros_like(grid)
    if bh == 0 or bw == 0:
        return out
    cells = (grid[:bh * b, :bw * b]
             .reshape(bh, b, bw, b)
             .transpose(0, 2, 1, 3)
             .reshape(bh * bw, b * b))
    modes = np.full(bh * bw, -1, dtype=np.int64)
    for i in range(bh * bw):
        row = cells[i]
        row = row[row >= 0]
        if row.size == 0:
            continue
        modes[i] = int(np.argmax(np.bincount(row.astype(np.int64))))
    up = np.repeat(np.repeat(modes.reshape(bh, bw), b, axis=0), b, axis=1)
    out[:up.shape[0], :up.shape[1]] = up.astype(grid.dtype)
    return out


def _seam_mask(tile_grid, dilate=2, obs_day=None, min_day_gap=2,
               sensor_grid=None, scene_grid=None):
    """Pixels that sit on a mosaic seam.

    Three things make a seam.  An MGRS tile boundary is the obvious one.
    A *date* boundary matters because the newest-clear rule can hand
    adjacent pixels to overpasses several days apart, so the canopy on one
    side is further into leaf-off than the other.  A *scene* or *sensor*
    boundary matters because Landsat and Sentinel-2 are only approximately
    harmonised: adjacent pixels from L30 and S30 (or two different
    overpasses of the same tile) carry a small systematic NDVI offset that
    reads as a flat wedge.  The date test runs on a block-median map and the
    scene test on a block-mode map, so isolated 1-2 px islands do not count
    as seams.
    """
    m = np.zeros(tile_grid.shape, dtype=bool)
    if obs_day is not None:
        coarse = _coarse_date(obs_day)
    else:
        coarse = None
    coarse_scene = _coarse_mode(scene_grid) if scene_grid is not None else None
    for axis in (0, 1):
        for shift in (1, -1):
            other = np.roll(tile_grid, shift, axis=axis)
            m |= ((tile_grid >= 0) & (other >= 0) & (tile_grid != other))
            if coarse is not None:
                od = np.roll(coarse, shift, axis=axis)
                gap = np.abs(coarse.astype(np.int32) - od.astype(np.int32))
                m |= ((coarse > 0) & (od > 0) & (gap >= int(min_day_gap)))
            if sensor_grid is not None:
                os_ = np.roll(sensor_grid, shift, axis=axis)
                m |= ((sensor_grid >= 0) & (os_ >= 0) &
                      (sensor_grid != os_))
            if coarse_scene is not None:
                osc = np.roll(coarse_scene, shift, axis=axis)
                m |= ((coarse_scene >= 0) & (osc >= 0) &
                      (coarse_scene != osc))
    for _ in range(int(dilate)):
        grown = m.copy()
        for axis in (0, 1):
            for shift in (1, -1):
                grown |= np.roll(m, shift, axis=axis)
        m = grown
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False
    return m


def _nanboxmean(a, radius):
    """NaN-aware square box mean via integral images.

    Dependency-free (no scipy) and O(pixels) regardless of radius, so a wide
    feather costs the same as a narrow one.
    """
    r = int(max(radius, 1))
    H, W = a.shape
    fin = np.isfinite(a)
    v = np.where(fin, a, 0.0).astype(np.float64)
    c = fin.astype(np.float64)
    pad = r
    vp = np.pad(v, pad)
    cp = np.pad(c, pad)
    k = 2 * r + 1
    Sv = np.zeros((H + 2 * pad + 1, W + 2 * pad + 1), dtype=np.float64)
    Sc = np.zeros_like(Sv)
    Sv[1:, 1:] = vp.cumsum(0).cumsum(1)
    Sc[1:, 1:] = cp.cumsum(0).cumsum(1)
    sv = Sv[k:, k:] - Sv[:-k, k:] - Sv[k:, :-k] + Sv[:-k, :-k]
    sc = Sc[k:, k:] - Sc[:-k, k:] - Sc[k:, :-k] + Sc[:-k, :-k]
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = sc > 0
    out[ok] = (sv[ok] / sc[ok]).astype(np.float32)
    return out


def _nanmean3(a):
    import warnings
    stack = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            stack.append(np.roll(np.roll(a, dy, axis=0), dx, axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(stack), axis=0)


def balance_scene_offsets(arr, scene_grid, max_iter=400, min_pairs=6,
                          clamp=0.12):
    """Remove per-scene level offsets so granule seams disappear.

    Two adjacent granules can differ by a small systematic offset (L30 vs
    S30 harmonisation, view geometry, residual atmosphere).  Blurring that
    away also blurs real signal, and because it pulls every pixel toward its
    local mean it washes the whole map toward the dominant colour.  Instead,
    measure the median step across every shared scene boundary, solve for a
    zero-mean offset per scene, and subtract it.  Within-scene detail and the
    overall colour distribution are untouched; only the block levels move.
    """
    H, W = arr.shape
    ok = (scene_grid >= 0) & np.isfinite(arr)
    if not ok.any():
        return arr
    codes = np.unique(scene_grid[ok])
    n = int(codes.size)
    if n < 2:
        return arr
    lab = np.searchsorted(codes, scene_grid).astype(np.int32)
    lab[~ok] = -1

    sums = np.zeros(n * n, dtype=np.float64)
    cnts = np.zeros(n * n, dtype=np.float64)
    for axis in (1, 0):
        if axis == 1:
            s1, s2 = lab[:, :-1], lab[:, 1:]
            d = arr[:, :-1] - arr[:, 1:]
        else:
            s1, s2 = lab[:-1, :], lab[1:, :]
            d = arr[:-1, :] - arr[1:, :]
        m = (s1 >= 0) & (s2 >= 0) & (s1 != s2) & np.isfinite(d)
        if not m.any():
            continue
        key = s1[m].astype(np.int64) * n + s2[m].astype(np.int64)
        np.add.at(sums, key, d[m].astype(np.float64))
        np.add.at(cnts, key, 1.0)

    e = np.nonzero(cnts >= min_pairs)[0]
    if e.size == 0:
        return arr
    ei, ej = (e // n).astype(np.int32), (e % n).astype(np.int32)
    ew = cnts[e]
    ed = sums[e] / cnts[e]

    off = np.zeros(n, dtype=np.float64)
    for _ in range(int(max_iter)):
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)
        np.add.at(num, ei, ew * (off[ej] + ed))
        np.add.at(den, ei, ew)
        np.add.at(num, ej, ew * (off[ei] - ed))
        np.add.at(den, ej, ew)
        upd = np.where(den > 0, num / np.maximum(den, 1e-9), off)
        # Damped Jacobi: an undamped two-node update just swaps the pair
        # and oscillates forever.
        new = 0.5 * off + 0.5 * upd
        new -= new.mean()
        delta = float(np.max(np.abs(new - off)))
        off = new
        if delta < 1e-5:
            break
    off = np.clip(off, -clamp, clamp)

    out = arr.astype(np.float32).copy()
    m = lab >= 0
    out[m] = (arr[m] - off[lab[m]].astype(np.float32))
    return out


def blend_tile_seams(ndvi, redness, tile_grid, obs_day=None,
                     radius=3, feather=2.0, min_day_gap=2,
                     sensor_grid=None, scene_grid=None):
    """Remove mosaic seams: level each scene, then feather what is left.

    Granule boundaries used to be feathered with a ~4 px band, far narrower
    than a footprint, so each block kept its own NDVI level and read as a
    patch.  Widening the feather removes the patches but washes the map
    toward its local mean.  The fix is two-stage: first subtract a
    zero-mean offset per scene (measured across shared boundaries), which
    removes the level differences without moving the distribution; then a
    narrow feather cleans the residual 1-2 px edges.  Pixels away from a
    seam are returned unchanged.
    """
    if scene_grid is not None:
        ndvi = balance_scene_offsets(ndvi, scene_grid)
        redness = balance_scene_offsets(redness, scene_grid)
    seam = _seam_mask(tile_grid, dilate=radius, obs_day=obs_day,
                      min_day_gap=min_day_gap, sensor_grid=sensor_grid,
                      scene_grid=scene_grid)
    if not seam.any():
        return ndvi, redness
    weight = _nanboxmean(seam.astype(np.float32), max(radius // 2, 1))
    weight = np.clip(np.nan_to_num(weight, nan=0.0) * feather, 0.0, 1.0)
    for arr in (ndvi, redness):
        smooth = _nanboxmean(arr, radius)
        use = seam & np.isfinite(smooth) & np.isfinite(arr)
        arr[use] = ((1.0 - weight[use]) * arr[use] +
                    weight[use] * smooth[use])
    return ndvi, redness


def _sign(item):
    import planetary_computer as pc
    return pc.sign(item)


def mosaic_scenes(scenes, target, bounds, epochs=4):
    """Composite all selected scenes into one canvas field.

    target: bool canvas mask of vegetated land.  Returns newest-clear NDVI,
    same-scene redness proxy, observation age, and provenance.  Snow is
    tracked separately so it can render as dormant winter (the legend's
    deep-blue end) instead of leaving a hole.

    Alongside the full newest-clear field, the same single pass accumulates
    `epochs` equal time slices of NDVI/redness across the selected scenes.
    Those slices are the HLS-only NDVI trajectory used by the phenology
    rules (rise/fall vs the recent mean), so no MODIS-era history is ever
    mixed into a 30 m HLS phase.  Each scene is still read exactly once.
    """
    H, W = bounds["canvas_height"], bounds["canvas_width"]
    ndvi = np.full((H, W), np.nan, dtype=np.float32)
    redness = np.full((H, W), np.nan, dtype=np.float32)
    obs_day = np.full((H, W), -1, dtype=np.int32)
    tile_grid = np.full((H, W), -1, dtype=np.int16)
    sensor_grid = np.full((H, W), -1, dtype=np.int8)
    scene_grid = np.full((H, W), -1, dtype=np.int32)
    observed = np.zeros((H, W), dtype=bool)
    snow_seen = np.zeros((H, W), dtype=bool)

    days = [d for d in (_scene_date(it) for it in scenes) if d]
    end_day = max(days) if days else dt.date.today()
    start_day = min(days) if days else end_day
    span = max((end_day - start_day).days, 1)
    E = max(1, int(epochs))
    ep_ndvi = np.full((E, H, W), np.nan, dtype=np.float32)
    ep_red = np.full((E, H, W), np.nan, dtype=np.float32)
    ep_seen = np.zeros((E, H, W), dtype=bool)

    tile_codes = {}
    scene_codes = {}
    used_ids = []
    used_dates = []
    item_map = {}
    used_tiles = set()
    print(f"[leaf_hls] compositing {len(scenes)} scenes into the basin canvas",
          flush=True)

    for item in scenes:
        tid = tile_id(item)
        if not tid:
            continue
        try:
            signed = _sign(item)
            geom = _scene_geometry(signed, bounds)
        except Exception as exc:
            print(f"[leaf_hls] skip {item.id}: {exc}")
            continue
        if geom is None:
            continue
        shape, off = geom["shape"], geom["offset"]

        try:
            clear_sub, snow_sub = _read_clear_fraction(
                signed.assets["Fmask"].href, geom)
        except Exception as exc:
            print(f"[leaf_hls] Fmask skip {item.id}: {exc}")
            continue
        clear_frac = _pool_weighted(
            np.ones(clear_sub.shape, dtype=np.float32), clear_sub, shape)
        clear_px = clear_frac >= CLEAR_FRACTION
        snow_frac = _pool_weighted(
            np.ones(snow_sub.shape, dtype=np.float32), snow_sub, shape)

        target_patch = _crop(target, off, shape)
        seen_patch = _crop(observed, off, shape)
        new = clear_px & target_patch & ~seen_patch
        # Track snow only where no clear observation exists yet.
        _assign(snow_seen, (snow_frac >= CLEAR_FRACTION) & target_patch
                & ~seen_patch, np.ones(shape, dtype=bool), off)

        day = _scene_date(item)
        if day is None:
            e = E - 1
        else:
            frac = (day - start_day).days / span
            e = min(E - 1, max(0, int(frac * E)))
        e_seen_patch = _crop(ep_seen[e], off, shape)
        e_new = clear_px & target_patch & ~e_seen_patch
        if not new.any() and not e_new.any():
            continue

        bands = BANDS[item.collection_id]
        try:
            sub = _sub_shape(geom)
            red = _read_patch(signed.assets[bands["red"]].href,
                              geom, "average", nodata=FILL,
                              out_shape=sub).astype(np.float32)
            nir = _read_patch(signed.assets[bands["nir"]].href,
                              geom, "average", nodata=FILL,
                              out_shape=sub).astype(np.float32)
        except Exception as exc:
            print(f"[leaf_hls] band skip {item.id}: {exc}")
            continue
        # An averaged patch never equals FILL, so the sentinel test above
        # cannot catch fill that was mixed into the mean.  _ndvi_subpixels
        # rejects non-physical reflectance instead.
        n_sub = _ndvi_subpixels(red, nir)
        valid = np.isfinite(n_sub)
        red = np.where(valid, red * 0.0001, np.nan)
        nir = np.where(valid, nir * 0.0001, np.nan)
        # Average only over clear subpixels: a half-cloudy canvas pixel keeps
        # its clear half instead of reading as a dim mixture.
        n = _pool_weighted(n_sub, clear_sub, shape)
        usable = (new | e_new) & np.isfinite(n)
        if not usable.any():
            continue

        try:
            green = _read_patch(signed.assets[bands["green"]].href,
                                geom, "average", nodata=FILL,
                                out_shape=sub).astype(np.float32)
            blue = _read_patch(signed.assets[bands["blue"]].href,
                               geom, "average", nodata=FILL,
                               out_shape=sub).astype(np.float32)
        except Exception:
            green = np.full(sub, np.nan, dtype=np.float32)
            blue = np.full(sub, np.nan, dtype=np.float32)
        green = np.where(green == FILL, np.nan, green * 0.0001)
        blue = np.where(blue == FILL, np.nan, blue * 0.0001)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_sub = np.clip(((red / (red + green + blue + 1e-6)) - 0.38)
                            / 0.12, 0.0, 1.0)
        # Drop subpixels with no usable chromaticity from the mean rather
        # than letting them count as zero redness.
        r_w = clear_sub * np.isfinite(r_sub).astype(np.float32)
        r_sub = np.where(np.isfinite(r_sub), r_sub, 0.0)
        r = _pool_weighted(r_sub, r_w, shape)
        r = np.where(np.isfinite(r), r, 0.0)

        day_ord = day.toordinal() if day else 0
        code = tile_codes.setdefault(tid, len(tile_codes))
        sens = 0 if item.collection_id == "hls2-l30" else 1
        scode = scene_codes.setdefault(item.id, len(scene_codes))

        _assign(ndvi, n, usable & new, off)
        _assign(redness, r, usable & new, off)
        _assign(obs_day, np.full(shape, day_ord, dtype=np.int32),
                usable & new, off)
        _assign(tile_grid, np.full(shape, code, dtype=np.int16),
                usable & new, off)
        _assign(sensor_grid, np.full(shape, sens, dtype=np.int8),
                usable & new, off)
        _assign(scene_grid, np.full(shape, scode, dtype=np.int32),
                usable & new, off)
        _assign(observed, np.ones(shape, dtype=bool), usable & new, off)
        # Epoch slices feed the phenology trajectory, newest-first per slice.
        _assign(ep_ndvi[e], n, usable & e_new, off)
        _assign(ep_red[e], r, usable & e_new, off)
        _assign(ep_seen[e], np.ones(shape, dtype=bool), usable & e_new, off)

        used_ids.append(item.id)
        used_tiles.add(tid)
        if day:
            used_dates.append(day)
        if len(used_ids) % 50 == 0:
            print(f"[leaf_hls] {len(used_ids)}/{len(scenes)} scenes read, "
                  f"{int(observed.sum())} pixels observed", flush=True)
        slot = item_map.setdefault(tid, {})
        plat = PLATFORM.get(item.collection_id, item.collection_id)
        slot[plat] = item.id

        # Stop only when the current field is complete AND every epoch has
        # enough coverage to describe the lookback trajectory.
        need = 0.10 * float(target.sum())
        ep_ok = all(float((ep_seen[i] & target).sum()) >= need
                    for i in range(E))
        if ep_ok and int(observed.sum()) >= int(target.sum() * 0.999):
            break

    if not used_ids:
        raise RuntimeError("no usable HLS observations after QA")

    stats = {
        "scenes_selected": len(scenes),
        "scenes_used": len(used_ids),
        "tiles_used": len(used_tiles),
        "observed_pixels": int(observed.sum()),
        "target_pixels": int(target.sum()),
        "composite_date": max(used_dates) if used_dates else None,
        "epoch_pixels": [int((ep_seen[i] & target).sum()) for i in range(E)],
    }
    return {
        "ndvi": ndvi, "redness": redness, "obs_day": obs_day,
        "tile_grid": tile_grid, "sensor_grid": sensor_grid,
        "scene_grid": scene_grid, "observed": observed,
        "snow_seen": snow_seen, "used_ids": used_ids,
        "ndvi_epochs": ep_ndvi, "redness_epochs": ep_red,
        "item_map": item_map, "stats": stats,
    }
