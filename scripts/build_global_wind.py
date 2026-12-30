#!/usr/bin/env python3
"""Global Live Wind builder (Pipeline GW) — independent global layer.

Fetches the latest NOAA/NCEP GFS 0.25-degree f000 analysis (10 m U/V)
from NOMADS by GRIB byte ranges (the same pattern as precip_gfs.py),
then renders the verified external-delivery hierarchy:

  * 46 latitude bands, each a "child" KML with 4 streamlet GroundOverlay
    tiles (external PNG URLs, never data URIs — Earth renders data-URI
    textures with a pink polar artifact, external URLs render clean);
  * one shared speed-field layer (46 bands, Beaufort colors, split into
    documents of at most 20 images for the Earth Web per-document limit);
  * a parent KML whose 46 child NetworkLinks carry the band Regions
    (minLodPixels 1024), ordered pole-to-pole;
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
TILE_W = 1024
TILE_H = 128
GLOBAL_W = 4096
GLOBAL_H = 2048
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
    """Beaufort-colored speed field on one seamless 4096x2048 canvas.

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


def render_stream_canvas(field):
    """Basin-native streamlets on one seamless global canvas.

    Matches scripts/build_wind.py paint_wind_streamlets at native size:
    1 px lines, short trails (~14 steps), and terminal micro-chevrons
    (4.5 px) on every second accepted trail. All strokes are pure
    opaque white (255,255,255,255) so they never blend away against
    the field. Density is controlled the Basin way — a jittered seed
    lattice (14 px, Basin's 12 px scaled 4096/3600) with a covered-
    corridor claim — which is the ONLY quality trade-off: fewer
    streamlines, each identical in weight and glyph size to Basin's.
    Seeds are placed once over the whole globe and advected across
    band/tile boundaries without clipping, then the canvas is sliced
    into tiles, so no seams appear at the joins. Chevrons are
    suppressed within 6 px of a slice boundary so they never clip.
    """
    seed_step_deg = 14.0 / GLOBAL_W * 360.0
    seed_lons = np.arange(-180.0 + seed_step_deg / 2, 180.0, seed_step_deg)
    seed_lats = np.arange(90.0 - seed_step_deg / 2, -90.0, -seed_step_deg)
    slon, slat = np.meshgrid(seed_lons, seed_lats)
    lon = slon.ravel().astype(float).copy()
    lat = slat.ravel().astype(float).copy()
    n = lon.size
    max_steps = 14
    step_deg = 0.30
    trail_lon = np.empty((n, max_steps + 1), dtype=np.float32)
    trail_lat = np.empty((n, max_steps + 1), dtype=np.float32)
    trail_lon[:, 0] = lon
    trail_lat[:, 0] = lat
    lengths = np.ones(n, dtype=int)
    speed_sum = np.zeros(n)
    hits = np.zeros(n)
    active = np.ones(n, dtype=bool)
    for step in range(1, max_steps + 1):
        u, v = field.sample(lat, lon)
        sp = np.hypot(u, v)
        ok = active & np.isfinite(sp) & (sp > 0.3)
        if not ok.any():
            break
        ulon = np.where(ok, u / np.maximum(sp, 1e-9), 0.0)
        vlat = np.where(ok, v / np.maximum(sp, 1e-9), 0.0)
        mlon = lon + ulon * step_deg * 0.5
        mlat = lat + vlat * step_deg * 0.5
        u2, v2 = field.sample(mlat, mlon)
        sp2 = np.hypot(u2, v2)
        ok2 = ok & np.isfinite(sp2) & (sp2 > 0.3)
        ulon2 = np.where(ok2, u2 / np.maximum(sp2, 1e-9), 0.0)
        vlat2 = np.where(ok2, v2 / np.maximum(sp2, 1e-9), 0.0)
        lon = ((lon + ulon2 * step_deg + 180.0) % 360.0) - 180.0
        lat = lat + vlat2 * step_deg
        inside = ok2 & (np.abs(lat) < 89.5)
        idx = np.nonzero(inside)[0]
        trail_lon[idx, step] = lon[idx]
        trail_lat[idx, step] = lat[idx]
        lengths[idx] = step + 1
        speed_sum[idx] += sp[idx]
        hits[idx] += 1
        active = inside
        if not active.any():
            break
    img = Image.new("RGBA", (GLOBAL_W, GLOBAL_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    band_h = GLOBAL_H / BANDS
    tile_w = GLOBAL_W // TILES
    covered = np.zeros((GLOBAL_H, GLOBAL_W), bool)
    sep = 3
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
        # Pure white, fully opaque: blended/grey streamlines vanish
        # against the bright field (explicit user requirement).
        fill = (255, 255, 255, 255)
        # Split at antimeridian jumps so no line streaks across the map.
        breaks = np.nonzero(np.abs(np.diff(lons)) > 180.0)[0]
        starts = [0] + [int(b) + 1 for b in breaks]
        ends = [int(b) + 1 for b in breaks] + [L]
        for s, e in zip(starts, ends):
            if e - s >= 2:
                draw.line(list(zip(px[s:e].tolist(), py[s:e].tolist())),
                          fill=fill, width=1)
        for j in range(0, L, 3):
            cx, cy = int(px[j]), int(py[j])
            covered[max(0, cy - sep):cy + sep + 1,
                    max(0, cx - sep):cx + sep + 1] = True
        accepted += 1
        # Terminal micro-chevron every second accepted trail (Basin
        # head_every=2, head_len=4.0 at 3600-px canvas -> 4.5 px here).
        if accepted % 2 == 0 and L >= 10 and not breaks.size:
            x, y = float(px[-1]), float(py[-1])
            near_x = min(x % tile_w, tile_w - (x % tile_w)) < 6
            frac = (y / band_h) % 1.0
            near_y = min(frac, 1.0 - frac) * band_h < 6
            if not (near_x or near_y):
                ang = math.atan2(float(py[-1] - py[-2]),
                                 float(px[-1] - px[-2]))
                for s in (1, -1):
                    ha = ang + s * (math.pi - 0.6)
                    draw.line([(x, y),
                               (x + math.cos(ha) * 4.5,
                                y + math.sin(ha) * 4.5)],
                              fill=(255, 255, 255, 255), width=1)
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
                f"/streamlet_raster/band_{band:03d}_t{tile}.png")
        ovs.append(_overlay(f"band {band:03d} tile {tile}", href,
                            hi, lo, east, west))
    return _doc(f"Global Wind child {band:03d} ({lo:.1f}..{hi:.1f})",
                "<Folder>" + "".join(ovs) + "</Folder>")


def field_chunk_kml(chunk_index, bands, base, gen_id):
    ovs = []
    for band in bands:
        hi, lo = band_bounds(band)
        href = (f"{base}/wind_global/generations/{gen_id}"
                f"/field_layer_div4/field_band_{band:02d}.png")
        ovs.append(_overlay(f"field band {band}", href, hi, lo, 180.0, -180.0))
    return _doc(f"Global Wind field background part {chunk_index}",
                "<Folder>" + "".join(ovs) + "</Folder>")


def field_parent_kml(base, gen_id):
    links = []
    for c in range(3):
        href = (f"{base}/wind_global/generations/{gen_id}/field_ext_{c}.kml")
        links.append("<NetworkLink>"
                     f"<name>Wind field part {c}</name>"
                     f"<Link><href>{_esc(href)}</href>"
                     "<refreshMode>onInterval</refreshMode>"
                     "<refreshInterval>900</refreshInterval></Link>"
                     "</NetworkLink>")
    return _doc("Global Wind field background",
                "<Folder>" + "".join(links) + "</Folder>")


def parent_kml(base, gen_id):
    links = []
    for band in range(BANDS):
        hi, lo = band_bounds(band)
        href = (f"{base}/wind_global/generations/{gen_id}"
                f"/children/child_{band:03d}.kml")
        links.append(
            "<NetworkLink>"
            f"<name>Child {band:03d} ({lo:.1f}..{hi:.1f})</name>"
            "<Region><LatLonAltBox>"
            f"<north>{_fmt(hi)}</north><south>{_fmt(lo)}</south>"
            "<east>180</east><west>-180</west>"
            "</LatLonAltBox><Lod><minLodPixels>1024</minLodPixels>"
            "<maxLodPixels>-1</maxLodPixels></Lod></Region>"
            f"<Link><href>{_esc(href)}</href>"
            "<refreshMode>onInterval</refreshMode>"
            "<refreshInterval>900</refreshInterval></Link>"
            "</NetworkLink>")
    field_href = (f"{base}/wind_global/generations/{gen_id}"
                  "/field_parent.kml")
    links.append("<NetworkLink><name>Wind field background</name>"
                 f"<Link><href>{_esc(field_href)}</href>"
                 "<refreshMode>onInterval</refreshMode>"
                 "<refreshInterval>900</refreshInterval></Link>"
                 "</NetworkLink>")
    return _doc("Global Wind hierarchy (46 children + field)",
                "<Folder><name>Wind Coverage</name>"
                + "".join(links) + "</Folder>")


def loader_kml(base, gen_id):
    href = (f"{base}/wind_global/generations/{gen_id}"
            "/parent_lod46_1024_field.kml")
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
    counts = {"streamlets": 0, "field": 0, "children": 0}
    for root, _dirs, files in os.walk(gen_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), gen_dir)
            if rel.startswith("streamlet_raster/"):
                counts["streamlets"] += 1
            elif rel.startswith("field_layer_div4/"):
                counts["field"] += 1
            elif rel.startswith("children/") and f.endswith(".kml"):
                counts["children"] += 1
    if counts != {"streamlets": 184, "field": 46, "children": 46}:
        fail(f"resource counts {counts} != 184 streamlets / 46 field / 46 children")
    # Field chunk documents hold at most 20 images each.
    for c in range(3):
        p = os.path.join(gen_dir, f"field_ext_{c}.kml")
        if os.path.isfile(p):
            n = open(p, encoding="utf-8").read().count("<GroundOverlay>")
            if n > 20:
                fail(f"field_ext_{c}: {n} images exceeds 20-per-document limit")
    # Parent keeps all 46 band Regions at minLodPixels 1024.
    parent = os.path.join(gen_dir, "parent_lod46_1024_field.kml")
    if os.path.isfile(parent):
        text = open(parent, encoding="utf-8").read()
        if text.count("<Region>") != 46:
            fail(f"parent Regions {text.count('<Region>')} != 46")
        if text.count("<minLodPixels>1024</minLodPixels>") != 46:
            fail("parent minLodPixels 1024 count != 46")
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

def build(field, token, when, out_root, base):
    """Render + write one generation under out_root; returns (gen_id, counts)."""
    wind_dir = os.path.join(out_root, "wind_global")
    staging = os.path.join(wind_dir, ".staging-generation")
    for sub in ("streamlet_raster", "field_layer_div4", "children"):
        os.makedirs(os.path.join(staging, sub), exist_ok=True)
    # Render seamless full-globe canvases, then slice into band/tile PNGs.
    field_img = render_field_canvas(field)
    stream_img = render_stream_canvas(field)
    tile_w = GLOBAL_W // TILES
    for band in range(BANDS):
        y0, y1 = band_rows(band)
        field_img.crop((0, y0, GLOBAL_W, y1)).save(
            os.path.join(staging, "field_layer_div4",
                         f"field_band_{band:02d}.png"))
        for tile in range(TILES):
            stream_img.crop((tile * tile_w, y0, (tile + 1) * tile_w, y1)).save(
                os.path.join(staging, "streamlet_raster",
                             f"band_{band:03d}_t{tile}.png"))
    # Content-derived generation id over PNG payloads (stable across runs
    # with identical winds; the KMLs embed the id, so it cannot hash them).
    h = hashlib.sha256()
    for root, _dirs, files in os.walk(staging):
        for f in sorted(files):
            if f.endswith(".png"):
                rel = os.path.relpath(os.path.join(root, f), staging)
                h.update(rel.encode())
                with open(os.path.join(root, f), "rb") as fh:
                    h.update(fh.read())
    gen_id = h.hexdigest()[:16]
    gen_dir = os.path.join(wind_dir, "generations", gen_id)
    os.makedirs(os.path.dirname(gen_dir), exist_ok=True)
    if os.path.isdir(gen_dir):
        import shutil
        shutil.rmtree(staging)  # identical generation already published
    else:
        os.rename(staging, gen_dir)
    # KML documents (written after the id exists).
    for band in range(BANDS):
        with open(os.path.join(gen_dir, "children", f"child_{band:03d}.kml"),
                  "w", encoding="utf-8") as f:
            f.write(child_kml(band, base, gen_id))
    chunks = [(list(range(0, 20))), (list(range(20, 40))), (list(range(40, 46)))]
    for ci, bands in enumerate(chunks):
        with open(os.path.join(gen_dir, f"field_ext_{ci}.kml"),
                 "w", encoding="utf-8") as f:
            f.write(field_chunk_kml(ci, bands, base, gen_id))
    with open(os.path.join(gen_dir, "field_parent.kml"), "w", encoding="utf-8") as f:
        f.write(field_parent_kml(base, gen_id))
    with open(os.path.join(gen_dir, "parent_lod46_1024_field.kml"),
              "w", encoding="utf-8") as f:
        f.write(parent_kml(base, gen_id))
    counts = validate_generation(gen_dir, base, gen_id)
    # Product preview raster (site asset contract: every directory with
    # metadata.json must carry current.png at >=1800x1175). Downscaled
    # global field canvas; unreferenced by KML.
    preview_w = 2400
    preview_h = round(preview_w * field_img.height / field_img.width)
    if preview_w < 1800 or preview_h < 1175:
        raise ValueError(
            f"preview raster {preview_w}x{preview_h} below site contract "
            "minimum 1800x1175")
    field_img.resize((preview_w, preview_h), Image.LANCZOS).save(
        os.path.join(wind_dir, "current.png"))
    del field_img, stream_img
    # Stable loader + metadata (loader written last).
    with open(os.path.join(wind_dir, "loader.kml"), "w", encoding="utf-8") as f:
        f.write(loader_kml(base, gen_id))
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
        "spatial_resolution_rendered": "1024 px per 90-degree tile",
        "color_scale_min": 0,
        "color_scale_max": 12,
        "color_units": "Beaufort force",
        "missing_data_treatment": "GFS analysis is globally complete; "
                                  "non-finite samples render transparent, never calm.",
        "shoreline_mask": "none (global field)",
        "counts": counts,
    }
    with open(os.path.join(wind_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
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
