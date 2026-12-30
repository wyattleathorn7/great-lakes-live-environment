#!/usr/bin/env python3
"""Global Live Wind builder (Pipeline GW) — independent global layer.

Fetches the latest NOAA/NCEP GFS 0.25-degree f000 analysis (10 m U/V)
from NOMADS by GRIB byte ranges (the same pattern as precip_gfs.py),
then renders the verified external-delivery hierarchy:

  * 46 latitude bands, each a "child" KML with 4 GroundOverlay tiles
    (external PNG URLs, never data URIs — Earth renders data-URI
    textures with a pink polar artifact, external URLs render clean);
  * each tile is ONE combined image: Beaufort speed field with the
    pure-white streamlines composited ON TOP of it. No separate layer
    and no draw-order dependency, so the lines stay pure white over the
    gradient at every zoom on every client (same design as the Basin
    wind image);
  * a parent KML whose 46 child NetworkLinks are always loaded (no
    Regions), ordered pole-to-pole;
  * a stable loader.kml that always points at the current generation.

Generations are content-addressed (id = sha256 over the PNG payloads)
under site/wind_global/generations/<id>/. Output goes ONLY to the
gitignored site/ tree (artifact-mode publishing); nothing generated is
ever committed. The whole generation is validated before exit 0; any
failure exits 2 (source unavailable) or 1 (error) with no artifact
uploaded, so the publish lane keeps serving the previous generation.

Exit codes: 0 updated; 2 source unavailable (previous kept); 1 error.
"""

import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from beaufort import FORCE_COLORS, MS_TO_KT

PRODUCT = "wind_global"
# Display title deliberately omits worldwide wording (repo gradient-title
# contract, enforced by selftest); coverage naming lives in KML layer names.
TITLE = "Live Wind"
BANDS = 46
TILES = 4
TILE_W = 2048
GLOBAL_W = 8192
GLOBAL_H = 4096
FIELD_ALPHA = 205
NOMADS_GFS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
UA = {"User-Agent": "great-lakes-live-environment/1.0 (global-wind)"}

_FORCE_RGB = np.array(
    [tuple(int(FORCE_COLORS[f].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
     for f in range(13)], dtype=np.int32)


def band_bounds(band):
    """(lat_hi, lat_lo) for a band index, pole-to-pole equal spans."""
    span = 180.0 / BANDS
    hi = 90.0 - band * span
    return hi, hi - span


def tile_lon(tile):
    west = -180.0 + 90.0 * tile
    return west, west + 90.0


def _fmt(x):
    return f"{x:.10f}".rstrip("0").rstrip(".") or "0"


# --------------------------------------------------------------------------
# Regular-grid sampling
# --------------------------------------------------------------------------

def to_regular(vals, lats, lons):
    """Flattened GRIB values + lat/lon arrays -> (grid, lats_desc, lons_asc).

    Grid rows run north-to-south, columns 0..360 eastward (exclusive).
    """
    lat_u = np.unique(np.round(lats, 6))[::-1]          # descending
    lon_u = np.unique(np.round(lons % 360.0, 6))        # ascending 0..360
    lat_idx = {round(float(v), 6): i for i, v in enumerate(lat_u)}
    lon_idx = {round(float(v), 6): i for i, v in enumerate(lon_u)}
    rows = np.array([lat_idx[round(float(v), 6)] for v in lats])
    cols = np.array([lon_idx[round(float(v % 360.0), 6)] for v in lons])
    grid = np.full((len(lat_u), len(lon_u)), np.nan)
    grid[rows, cols] = vals
    return grid, lat_u, lon_u


def _bilinear(grid, fy, fx):
    """Bilinear sample; fy row fraction (0=north), fx wraps in longitude."""
    nlat, nlon = grid.shape
    fy = np.clip(fy, 0.0, nlat - 1.001)
    fx = np.mod(fx, float(nlon))
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    x1 = (x0 + 1) % nlon
    wy = fy - y0
    wx = fx - x0
    top = grid[y0, x0] * (1 - wx) + grid[y0, x1] * wx
    bot = grid[y0 + 1, x0] * (1 - wx) + grid[y0 + 1, x1] * wx
    return top * (1 - wy) + bot * wy


class WindField:
    """Regular lat/lon U/V grid with bilinear sampling in index space."""

    def __init__(self, u_grid, v_grid, lats, lons):
        self.u, self.v = u_grid, v_grid
        self.lats, self.lons = lats, lons
        if len(lats) > 1:
            self.dlat = float(abs(lats[1] - lats[0]))
        else:
            self.dlat = 0.25
        if len(lons) > 1:
            self.dlon = float(lons[1] - lons[0])
        else:
            self.dlon = 0.25

    def sample(self, lat, lon):
        fy = (self.lats[0] - lat) / self.dlat
        fx = np.mod(lon, 360.0) / self.dlon
        return _bilinear(self.u, fy, fx), _bilinear(self.v, fy, fx)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def band_rows(band):
    """Canvas pixel rows [y0, y1) for a latitude band on the global canvas."""
    return (round(band * GLOBAL_H / BANDS),
            round((band + 1) * GLOBAL_H / BANDS))


def render_field_canvas(field):
    """Beaufort-colored speed field on one seamless 8192x4096 canvas.

    Rendering globally first (instead of per-tile) keeps the field
    continuous across band/tile boundaries — no seams at the joins.
    """
    rgba = np.zeros((GLOBAL_H, GLOBAL_W, 4), dtype=np.uint8)
    xs = -180.0 + (np.arange(GLOBAL_W) + 0.5) * (360.0 / GLOBAL_W)
    thresholds = (1, 4, 7, 11, 17, 22, 28, 34, 41, 48, 56, 64)
    for y0 in range(0, GLOBAL_H, 256):
        y1 = min(y0 + 256, GLOBAL_H)
        ys = 90.0 - (np.arange(y0, y1) + 0.5) * (180.0 / GLOBAL_H)
        lon2, lat2 = np.meshgrid(xs, ys)
        u, v = field.sample(lat2, lon2)
        speed_kt = np.hypot(u, v) * MS_TO_KT
        force = np.zeros(speed_kt.shape, dtype=int)
        for thr in thresholds:
            force += (speed_kt >= thr).astype(int)
        valid = np.isfinite(speed_kt)
        chunk = rgba[y0:y1]
        chunk[..., :3][valid] = _FORCE_RGB[force[valid]].astype(np.uint8)
        chunk[..., 3][valid] = FIELD_ALPHA
    return Image.fromarray(rgba, "RGBA")


def _stream_px(lon):
    """Canvas x for a streamline longitude, snapped to the outer edges.

    Trails live in [-180, 180). The explicit seam endpoints produced by an
    antimeridian crossing map to the continuous canvas edges (0 and
    GLOBAL_W); Pillow clips GLOBAL_W to the last pixel column. Both sides
    of the wrapped canvas therefore receive the crossing at the same
    latitude.
    """
    lon = float(lon)
    if lon <= -180.0:
        return 0.0
    if lon >= 180.0:
        return float(GLOBAL_W)
    return (lon + 180.0) / 360.0 * GLOBAL_W


def _stream_py(lat):
    """Canvas y for a streamline latitude, clamped to the canvas extent."""
    y = (90.0 - float(lat)) / 180.0 * GLOBAL_H
    return min(max(y, 0.0), float(GLOBAL_H - 1))


def _antimeridian_crossing(lon0, lat0, lon1, lat1):
    """Return seam data when one trail segment crosses the antimeridian.

    Returns ``(departing_lon, arriving_lon, crossing_lat)``. An eastward
    wrap (+180 to -180) departs at +180 and arrives at -180; a westward
    wrap does the reverse. ``None`` means the segment does not cross.
    """
    lon0, lat0 = float(lon0), float(lat0)
    lon1, lat1 = float(lon1), float(lat1)
    dlon = lon1 - lon0
    if dlon < -180.0:
        # Eastward: +179 -> -179 crosses +180. Unwrap the next point.
        span = (lon1 + 360.0) - lon0
        frac = (180.0 - lon0) / span if span > 0.0 else 0.5
        frac = min(max(frac, 0.0), 1.0)
        return 180.0, -180.0, lat0 + frac * (lat1 - lat0)
    if dlon > 180.0:
        # Westward: -179 -> +179 crosses -180. Unwrap the next point.
        span = lon0 - (lon1 - 360.0)
        frac = (lon0 + 180.0) / span if span > 0.0 else 0.5
        frac = min(max(frac, 0.0), 1.0)
        return -180.0, 180.0, lat0 + frac * (lat1 - lat0)
    return None


def _split_stream_trail(lons, lats):
    """Split a trail at the antimeridian and add exact seam endpoints.

    Each returned piece stays on one side of the canvas. A crossing piece
    ends at the departing edge and the next piece starts at the opposite
    edge with the same interpolated latitude. Pieces are never joined
    across the map interior.
    """
    lons = [float(v) for v in lons]
    lats = [float(v) for v in lats]
    if len(lons) < 2:
        return [(lons, lats)] if lons else []
    pieces = []
    cur_lon = [lons[0]]
    cur_lat = [lats[0]]
    for i in range(len(lons) - 1):
        cross = _antimeridian_crossing(
            lons[i], lats[i], lons[i + 1], lats[i + 1])
        if cross is None:
            cur_lon.append(lons[i + 1])
            cur_lat.append(lats[i + 1])
            continue
        depart, arrive, cross_lat = cross
        cur_lon.append(depart)
        cur_lat.append(cross_lat)
        pieces.append((cur_lon, cur_lat))
        cur_lon = [arrive, lons[i + 1]]
        cur_lat = [cross_lat, lats[i + 1]]
    if len(cur_lon) >= 2:
        pieces.append((cur_lon, cur_lat))
    return pieces


def _draw_stream_trail(draw, lons, lats, fill, line_w):
    """Draw one streamline trail as seam-clipped raster polylines."""
    for piece_lon, piece_lat in _split_stream_trail(lons, lats):
        if len(piece_lon) < 2:
            continue
        pts = [(_stream_px(lon), _stream_py(lat))
               for lon, lat in zip(piece_lon, piece_lat)]
        draw.line(pts, fill=fill, width=line_w)


def render_stream_canvas(field):
    """Pure-white streamlines on a transparent full-globe canvas.

    The caller composites this canvas OVER the Beaufort field canvas, so
    the white lines are always fully opaque on top of the gradient in
    ONE image. There is no separate layer and no draw-order dependency.

    Every stroke is pure opaque white (255,255,255,255). Seeds sit on a
    jittered ground-fixed lattice (~1.23 deg, same density as the 4096
    canvas) and are advected with RK2 along the true ground direction
    (longitude scaled by 1/cos(lat)). Trails follow the Basin rules:
    minimum wind 0.5 m/s, break on a sharp reversal (dot < 0.3), minimum
    length 6 steps, terminal micro-chevron on every second accepted
    trail. Trails are seeded once for the whole globe and sliced into
    tiles afterwards, so lines cross band/tile joins without a seam.
    Chevrons stay away from a slice edge so they never clip.
    """
    scale = GLOBAL_W / 4096.0
    seed_step_deg = 14.0 * scale / GLOBAL_W * 360.0
    seed_lons = np.arange(-180.0 + seed_step_deg / 2, 180.0, seed_step_deg)
    seed_lats = np.arange(90.0 - seed_step_deg / 2, -90.0, -seed_step_deg)
    slon, slat = np.meshgrid(seed_lons, seed_lats)
    lon = slon.ravel().astype(float).copy()
    lat = slat.ravel().astype(float).copy()
    n = lon.size
    max_steps = 14
    step_deg = 0.30
    min_speed = 0.5
    trail_lon = np.empty((n, max_steps + 1), dtype=np.float32)
    trail_lat = np.empty((n, max_steps + 1), dtype=np.float32)
    trail_lon[:, 0] = lon
    trail_lat[:, 0] = lat
    lengths = np.ones(n, dtype=int)
    hits = np.zeros(n)
    active = np.ones(n, dtype=bool)
    prev_dlon = np.zeros(n)
    prev_dlat = np.zeros(n)

    def unit_dir(u, v, lat_deg, ok):
        sp = np.hypot(u, v)
        coslat = np.maximum(np.cos(np.radians(lat_deg)), 0.1)
        dlon = np.where(ok, u / np.maximum(sp, 1e-9) / coslat, 0.0)
        dlat = np.where(ok, v / np.maximum(sp, 1e-9), 0.0)
        norm = np.hypot(dlon, dlat)
        return (np.where(ok, dlon / np.maximum(norm, 1e-9), 0.0),
                np.where(ok, dlat / np.maximum(norm, 1e-9), 0.0))

    for step in range(1, max_steps + 1):
        u, v = field.sample(lat, lon)
        sp = np.hypot(u, v)
        ok = active & np.isfinite(sp) & (sp > min_speed)
        dlon, dlat = unit_dir(u, v, lat, ok)
        if step > 1:
            ok = ok & ((dlon * prev_dlon + dlat * prev_dlat) >= 0.3)
            dlon = np.where(ok, dlon, 0.0)
            dlat = np.where(ok, dlat, 0.0)
        if not ok.any():
            break
        mlon = lon + dlon * step_deg * 0.5
        mlat = lat + dlat * step_deg * 0.5
        u2, v2 = field.sample(mlat, mlon)
        sp2 = np.hypot(u2, v2)
        ok2 = ok & np.isfinite(sp2) & (sp2 > min_speed)
        dlon2, dlat2 = unit_dir(u2, v2, mlat, ok2)
        lon = ((lon + dlon2 * step_deg + 180.0) % 360.0) - 180.0
        lat = lat + dlat2 * step_deg
        inside = ok2 & (np.abs(lat) < 89.5)
        idx = np.nonzero(inside)[0]
        trail_lon[idx, step] = lon[idx]
        trail_lat[idx, step] = lat[idx]
        lengths[idx] = step + 1
        hits[idx] += 1
        prev_dlon = np.where(inside, dlon2, prev_dlon)
        prev_dlat = np.where(inside, dlat2, prev_dlat)
        active = inside
        if not active.any():
            break
    img = Image.new("RGBA", (GLOBAL_W, GLOBAL_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    band_h = GLOBAL_H / BANDS
    tile_w = GLOBAL_W // TILES
    covered = np.zeros((GLOBAL_H, GLOBAL_W), bool)
    sep = int(round(3 * scale))
    edge = 6 * scale
    line_w = max(1, int(round(scale)))
    head_len = 4.5 * scale
    fill = (255, 255, 255, 255)
    accepted = 0
    for i in range(n):
        L = int(lengths[i])
        if L < 6 or hits[i] < 3:
            continue
        lons = trail_lon[i, :L].astype(float)
        lats = trail_lat[i, :L].astype(float)
        px = (lons + 180.0) / 360.0 * GLOBAL_W
        py = (90.0 - lats) / 180.0 * GLOBAL_H
        if covered[int(min(max(py[0], 0), GLOBAL_H - 1)),
                   int(min(max(px[0], 0), GLOBAL_W - 1))]:
            continue
        # Split at antimeridian jumps, clip each side to its exact canvas
        # edge, and never draw a line across the map interior.
        breaks = np.nonzero(np.abs(np.diff(lons)) > 180.0)[0]
        _draw_stream_trail(draw, lons, lats, fill, line_w)
        for j in range(0, L, 3):
            cx, cy = int(px[j]), int(py[j])
            covered[max(0, cy - sep):cy + sep + 1,
                    max(0, cx - sep):cx + sep + 1] = True
        accepted += 1
        # Terminal micro-chevron every second accepted trail (Basin
        # head_every=2, head_len=4.0 scaled by canvas width).
        if accepted % 2 == 0 and L >= 10 and not breaks.size:
            x, y = float(px[-1]), float(py[-1])
            near_x = min(x % tile_w, tile_w - (x % tile_w)) < edge
            frac = (y / band_h) % 1.0
            near_y = min(frac, 1.0 - frac) * band_h < edge
            if not (near_x or near_y):
                ang = math.atan2(float(py[-1] - py[-2]),
                                 float(px[-1] - px[-2]))
                for s in (1, -1):
                    ha = ang + s * (math.pi - 0.6)
                    draw.line([(x, y),
                               (x + math.cos(ha) * head_len,
                                y + math.sin(ha) * head_len)],
                              fill=fill, width=line_w)
    return img


# --------------------------------------------------------------------------
# KML generation
# --------------------------------------------------------------------------

def _esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def _overlay(name, href, north, south, east, west):
    return (
        "<GroundOverlay>"
        f"<name>{_esc(name)}</name>"
        f"<Icon><href>{_esc(href)}</href></Icon>"
        "<LatLonBox>"
        f"<north>{_fmt(north)}</north><south>{_fmt(south)}</south>"
        f"<east>{_fmt(east)}</east><west>{_fmt(west)}</west>"
        "</LatLonBox></GroundOverlay>")


def _doc(name, body):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f"<name>{_esc(name)}</name>{body}</Document></kml>\n")


def child_kml(band, base, gen_id):
    hi, lo = band_bounds(band)
    ovs = []
    for tile in range(TILES):
        west, east = tile_lon(tile)
        href = (f"{base}/wind_global/generations/{gen_id}"
                f"/tiles/band_{band:03d}_t{tile}.png")
        ovs.append(_overlay(f"band {band:03d} tile {tile}", href,
                            hi, lo, east, west))
    return _doc(f"Global Wind child {band:03d} ({lo:.1f}..{hi:.1f})",
                "<Folder>" + "".join(ovs) + "</Folder>")


def parent_kml(base, gen_id):
    links = []
    for band in range(BANDS):
        hi, lo = band_bounds(band)
        href = (f"{base}/wind_global/generations/{gen_id}"
                f"/children/child_{band:03d}.kml")
        links.append(
            "<NetworkLink>"
            f"<name>Child {band:03d} ({lo:.1f}..{hi:.1f})</name>"
            f"<Link><href>{_esc(href)}</href>"
            "<refreshMode>onInterval</refreshMode>"
            "<refreshInterval>900</refreshInterval></Link>"
            "</NetworkLink>")
    return _doc("Global Wind hierarchy (46 bands)",
                "<Folder><name>Wind Coverage</name>"
                + "".join(links) + "</Folder>")


def loader_kml(base, gen_id):
    href = (f"{base}/wind_global/generations/{gen_id}/parent.kml")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
            "  <Document>\n"
            "    <name>Global Wind</name>\n"
            "    <NetworkLink>\n"
            "      <name>Global Wind</name>\n"
            "      <Link>\n"
            f"        <href>{_esc(href)}</href>\n"
            "        <refreshMode>onInterval</refreshMode>\n"
            "        <refreshInterval>900</refreshInterval>\n"
            "      </Link>\n"
            "    </NetworkLink>\n"
            "  </Document>\n"
            "</kml>\n")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate_generation(gen_dir, base, gen_id):
    """Fail closed unless the staged generation is complete and exact."""
    problems = []

    def fail(msg):
        problems.append(msg)

    gen_base = f"{base}/wind_global/generations/{gen_id}"
    kmls = []
    for root, _dirs, files in os.walk(gen_dir):
        for f in files:
            if f.endswith(".kml"):
                kmls.append(os.path.join(root, f))
    if not kmls:
        fail("no KML documents")
    referenced = set()
    for path in kmls:
        text = open(path, encoding="utf-8").read()
        if "data:" in text:
            fail(f"{os.path.basename(path)}: data URI present")
        for href in re.findall(r"<href>([^<]*)</href>", text):
            if not href.startswith(gen_base + "/"):
                fail(f"{os.path.basename(path)}: href outside generation {href[:70]}")
                continue
            rel = href[len(gen_base) + 1:]
            referenced.add(rel)
            if not os.path.isfile(os.path.join(gen_dir, rel)):
                fail(f"missing referenced resource {rel}")
    counts = {"tiles": 0, "children": 0}
    for root, _dirs, files in os.walk(gen_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), gen_dir)
            if rel.startswith("tiles/") and f.endswith(".png"):
                counts["tiles"] += 1
            elif rel.startswith("children/") and f.endswith(".kml"):
                counts["children"] += 1
    if counts != {"tiles": 184, "children": 46}:
        fail(f"resource counts {counts} != 184 tiles / 46 children")
    # Every tile PNG decodes at its exact cell size (the gradient and the
    # white streamlines live in this one image; no separate layers).
    from PIL import Image as _Image
    for band in range(BANDS):
        y0, y1 = band_rows(band)
        for tile in range(TILES):
            tp = os.path.join(gen_dir, "tiles", f"band_{band:03d}_t{tile}.png")
            if not os.path.isfile(tp):
                continue
            try:
                with _Image.open(tp) as im:
                    if im.size != (GLOBAL_W // TILES, y1 - y0):
                        fail(f"tile {band:03d}_{tile} size {im.size} != "
                             f"{(GLOBAL_W // TILES, y1 - y0)}")
            except Exception as exc:
                fail(f"tile {band:03d}_{tile} unreadable: {exc}")
    # Parent links every band child.
    parent = os.path.join(gen_dir, "parent.kml")
    if os.path.isfile(parent):
        text = open(parent, encoding="utf-8").read()
        if text.count("<NetworkLink>") != 46:
            fail(f"parent NetworkLinks {text.count('<NetworkLink>')} != 46")
        if text.count("/children/child_") != 46:
            fail(f"parent child hrefs {text.count('/children/child_')} != 46")
    # Every overlay LatLonBox equals its band/tile cell exactly.
    box_re = re.compile(
        r"<LatLonBox><north>([^<]+)</north><south>([^<]+)</south>"
        r"<east>([^<]+)</east><west>([^<]+)</west></LatLonBox>")
    for band in range(BANDS):
        hi, lo = band_bounds(band)
        cp = os.path.join(gen_dir, "children", f"child_{band:03d}.kml")
        if not os.path.isfile(cp):
            continue
        boxes = [(float(a), float(b), float(c), float(d))
                 for a, b, c, d in box_re.findall(open(cp, encoding="utf-8").read())]
        expect = [(hi, lo, tile_lon(t)[1], tile_lon(t)[0]) for t in range(TILES)]
        if len(boxes) != 4 or any(abs(a - e) > 1e-9 for box, exp in zip(boxes, expect)
                                  for a, e in zip(box, exp)):
            fail(f"child {band:03d} LatLonBox mismatch")
    if problems:
        raise ValueError("generation validation failed:\n  " + "\n  ".join(problems[:20]))
    return counts


# --------------------------------------------------------------------------
# Source fetch
# --------------------------------------------------------------------------

def fetch_gfs(raw_dir):
    """Latest GFS f000 10 m U/V. Returns (WindField, cycle_token, when)."""
    from na_common import eccodes_read_idx_ranges, fetch_http
    from hrrr import read_messages
    import precip_gfs
    yyyymmdd, hh = precip_gfs.latest_cycle()
    tag = f"gfs-{yyyymmdd}{hh}"
    dest = os.path.join(raw_dir, f"gfs_uv_{tag}.grib2")
    if not (os.path.exists(dest) and os.path.getsize(dest) > 100_000):
        base_url = f"{NOMADS_GFS}/gfs.{yyyymmdd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f000"
        idx = fetch_http(base_url + ".idx", timeout=60).decode("utf-8", "replace")
        ranges = eccodes_read_idx_ranges(
            idx, [("UGRD", "10 m above ground"), ("VGRD", "10 m above ground")])
        lo = min(a for a, _ in ranges.values())
        hi = max(b for _, b in ranges.values())
        req = urllib.request.Request(
            base_url, headers=dict(UA, **{"Range": f"bytes={lo}-{hi - 1}"}))
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        os.makedirs(raw_dir, exist_ok=True)
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
    got = read_messages(dest, {"UGRD": 1, "VGRD": 1})
    ug, ulat, ulon, date_s, time_s = got["UGRD"]
    vg, vlat, vlon, _, _ = got["VGRD"]
    u_grid, lats, lons = to_regular(np.asarray(ug, float),
                                    np.asarray(ulat, float),
                                    np.asarray(ulon, float))
    v_grid, _, _ = to_regular(np.asarray(vg, float),
                              np.asarray(vlat, float),
                              np.asarray(vlon, float))
    when = dt.datetime.strptime(f"{date_s}{time_s}", "%Y%m%d%H%M").replace(
        tzinfo=dt.timezone.utc)
    token = f"gfs-{yyyymmdd}-{hh}00"
    return WindField(u_grid, v_grid, lats, lons), token, when


def synthetic_field():
    """Analytic test field (no network): jet + two cyclones."""
    lats = np.arange(90.0, -90.01, -1.0)
    lons = np.arange(0.0, 360.0, 1.0)
    lon2, lat2 = np.meshgrid(lons, lats)
    lon360 = lon2 % 360.0
    u = 6.0 + 5.0 * np.sin(np.radians(lat2) * 2.0) + 4.0 * np.exp(-((lat2 - 45) ** 2) / 200.0)
    v = 3.0 * np.sin(np.radians(lon360) * 2.0) * np.cos(np.radians(lat2))
    for clon, clat, amp in ((200.0, 30.0, 9.0), (60.0, -35.0, 7.0)):
        dx = ((lon360 - clon + 180.0) % 360.0) - 180.0
        dy = lat2 - clat
        r2 = dx * dx + dy * dy
        fall = amp * np.exp(-r2 / 300.0)
        u += -dy / np.sqrt(r2 + 1.0) * fall
        v += dx / np.sqrt(r2 + 1.0) * fall
    return WindField(u, v, lats, lons), "gfs-20261221-1200", dt.datetime(
        2026, 12, 21, 12, tzinfo=dt.timezone.utc)


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def _kml_payloads(root):
    """Relative path -> bytes for the KML documents of one generation."""
    paths = [os.path.join(root, "parent.kml")]
    paths += [os.path.join(root, "children", f"child_{band:03d}.kml")
              for band in range(BANDS)]
    payloads = {}
    for path in paths:
        with open(path, "rb") as handle:
            payloads[os.path.relpath(path, root)] = handle.read()
    return payloads


def _remove_path(path):
    import shutil
    if not os.path.lexists(path):
        return
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def _recover_retired(wind_dir, gens_dir):
    """Undo an interrupted generation swap before starting new work.

    A swap renames the old generation to ``.retired-<id>`` and then moves
    staging into place. If the process dies between those two renames, the
    next build restores the retired directory under its own generation id
    instead of leaving the active generation missing.
    """
    if not os.path.isdir(wind_dir):
        return
    for name in sorted(os.listdir(wind_dir)):
        if not name.startswith(".retired-"):
            continue
        path = os.path.join(wind_dir, name)
        gen_id = name[len(".retired-"):]
        if re.fullmatch(r"[0-9a-f]{16}", gen_id):
            target = os.path.join(gens_dir, gen_id)
            if not os.path.lexists(target):
                os.makedirs(gens_dir, exist_ok=True)
                os.rename(path, target)
                continue
        _remove_path(path)


def _write_atomic(path, data):
    """Write bytes via a temp file in the same directory, then rename."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def build(field, token, when, out_root, base):
    """Render + write one generation under out_root; returns (gen_id, counts)."""
    import shutil
    wind_dir = os.path.join(out_root, "wind_global")
    gens_dir = os.path.join(wind_dir, "generations")
    staging = os.path.join(wind_dir, ".staging-generation")
    _remove_path(staging)
    _recover_retired(wind_dir, gens_dir)
    for leftover in ("loader.kml.tmp", "metadata.json.tmp",
                     "current.png.tmp"):
        _remove_path(os.path.join(wind_dir, leftover))
    for sub in ("tiles", "children"):
        os.makedirs(os.path.join(staging, sub), exist_ok=True)
    # Render seamless full-globe canvases, composite the white streamlines
    # ON TOP of the Beaufort field into one image, then slice into tiles.
    # One overlay per cell = identical layering at every zoom on every
    # client; the lines can never be blended under the gradient.
    field_img = render_field_canvas(field)
    stream_img = render_stream_canvas(field)
    canvas = Image.alpha_composite(field_img, stream_img)
    del field_img, stream_img
    tile_w = GLOBAL_W // TILES
    for band in range(BANDS):
        y0, y1 = band_rows(band)
        for tile in range(TILES):
            canvas.crop((tile * tile_w, y0, (tile + 1) * tile_w, y1)).save(
                os.path.join(staging, "tiles",
                             f"band_{band:03d}_t{tile}.png"))
    # Content-derived generation id over PNG payloads (stable across runs
    # with identical winds; the KMLs embed the id, so it cannot hash them).
    h = hashlib.sha256()
    for root, dirs, files in os.walk(staging):
        dirs.sort()
        for f in sorted(files):
            if f.endswith(".png"):
                rel = os.path.relpath(os.path.join(root, f), staging)
                h.update(rel.encode())
                with open(os.path.join(root, f), "rb") as fh:
                    h.update(fh.read())
    gen_id = h.hexdigest()[:16]
    # Write the KML documents into staging too and validate the whole
    # generation BEFORE anything already published can change. An active
    # generation is never rewritten in place.
    for band in range(BANDS):
        with open(os.path.join(staging, "children", f"child_{band:03d}.kml"),
                  "w", encoding="utf-8") as f:
            f.write(child_kml(band, base, gen_id))
    with open(os.path.join(staging, "parent.kml"),
              "w", encoding="utf-8") as f:
        f.write(parent_kml(base, gen_id))
    validate_generation(staging, base, gen_id)
    os.makedirs(gens_dir, exist_ok=True)
    gen_dir = os.path.join(gens_dir, gen_id)
    if os.path.isdir(gen_dir) and not os.path.islink(gen_dir):
        try:
            validate_generation(gen_dir, base, gen_id)
            existing_ok = (_kml_payloads(gen_dir) == _kml_payloads(staging))
        except Exception:
            existing_ok = False
        if existing_ok:
            shutil.rmtree(staging)  # identical generation already published
        else:
            # Repair a damaged copy by an atomic swap. If the second rename
            # fails, put the previous directory back; never leave the active
            # generation missing.
            retired = os.path.join(wind_dir, f".retired-{gen_id}")
            _remove_path(retired)
            os.rename(gen_dir, retired)
            try:
                os.rename(staging, gen_dir)
            except Exception:
                os.rename(retired, gen_dir)
                raise
            shutil.rmtree(retired)
    else:
        if os.path.lexists(gen_dir):
            os.unlink(gen_dir)
        os.rename(staging, gen_dir)
    counts = validate_generation(gen_dir, base, gen_id)
    # Product preview raster (site asset contract: every directory with
    # metadata.json must carry current.png at >=1800x1175). Downscaled
    # combined canvas (gradient + white streamlines); unreferenced by KML.
    preview_w = 2400
    preview_h = round(preview_w * canvas.height / canvas.width)
    if preview_w < 1800 or preview_h < 1175:
        raise ValueError(
            f"preview raster {preview_w}x{preview_h} below site contract "
            "minimum 1800x1175")
    preview = canvas.resize((preview_w, preview_h), Image.LANCZOS)
    preview_path = os.path.join(wind_dir, "current.png")
    preview_tmp = preview_path + ".tmp"
    try:
        preview.quantize(colors=256, method=Image.FASTOCTREE).save(
            preview_tmp, format="PNG", optimize=True)
        os.replace(preview_tmp, preview_path)
    except Exception:
        try:
            os.unlink(preview_tmp)
        except OSError:
            pass
        raise
    del canvas, preview
    # Stable loader + metadata are replaced atomically; the loader is
    # written before metadata so an interruption never produces a partial
    # loader or a new generation without its stable pointer.
    _write_atomic(os.path.join(wind_dir, "loader.kml"),
                  loader_kml(base, gen_id).encode("utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    meta = {
        "product": PRODUCT,
        "title": TITLE,
        "freshness": "Hourly refresh of the latest GFS analysis (6-hourly cycles)",
        "noaa_source": "NOAA/NCEP GFS 0.25-degree analysis, 10 m U/V",
        "variable": "10 m wind: streamlines + Beaufort speed field",
        "source_url": NOMADS_GFS,
        "data_time_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "processing_time_utc": now.strftime("%Y-%m-%d %I:%M %p UTC"),
        "source_version": token,
        "source_id": token,
        "generation": gen_id,
        "units": "m/s source; field colored by Beaufort force (kt)",
        "spatial_resolution_source": "0.25 deg GFS grid",
        "spatial_resolution_rendered": "2048 px per 90-degree tile",
        "color_scale_min": 0,
        "color_scale_max": 12,
        "color_units": "Beaufort force",
        "missing_data_treatment": "GFS analysis is globally complete; "
                                  "non-finite samples render transparent, never calm.",
        "shoreline_mask": "none (global field)",
        "counts": counts,
    }
    _write_atomic(os.path.join(wind_dir, "metadata.json"),
                  (json.dumps(meta, indent=2, sort_keys=True) + "\n")
                  .encode("utf-8"))
    return gen_id, counts, meta


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    synthetic = "--synthetic" in argv
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_root = os.path.join(repo_root, "site")
    base = os.environ.get(
        "PAGES_BASE_URL",
        "https://wyattleathorn7.github.io/great-lakes-live-environment").rstrip("/")
    try:
        if synthetic:
            field, token, when = synthetic_field()
        else:
            raw_dir = os.path.join(repo_root, "output", "raw")
            try:
                field, token, when = fetch_gfs(raw_dir)
            except Exception as e:
                print(f"[wind_global] GFS source unavailable: {type(e).__name__}: {e}. "
                      "Keeping previous generation.")
                return 2
        gen_id, counts, meta = build(field, token, when, out_root, base)
    except ValueError as e:
        print(f"[wind_global] VALIDATION FAILED: {e}")
        return 1
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    # Pipeline state file (artifact-carried; never committed).
    state_dir = os.path.join(repo_root, "output", "state")
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(state_dir, "wind_global.json"), "w") as f:
        json.dump({"product": PRODUCT, "source_id": token,
                   "generation": gen_id,
                   "processing_time_utc": meta["processing_time_utc"]}, f, indent=2)
    print(f"[wind_global] UPDATED OK generation={gen_id} counts={counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
