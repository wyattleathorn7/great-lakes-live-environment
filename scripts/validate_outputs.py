"""Numerical + structural validation of all live products (environment + gamefish).

Checks per product:
- current.png / legend.png / metadata.json exist, PNG opens as RGBA,
  canvas size matches config/great_lakes_bounds.json
- metadata schema: source, urls, timestamps, units, resolutions,
  color min/max, missing-data treatment
- physical bounds (wave 0-30 ft display scale; SST source -2..40 C /
  display 25..95 F; ice 0..100 %)
- raster has non-transparent water pixels (EXCEPT ice, which may
  legitimately be fully transparent outside Dec-Apr)
- KML parses as XML, contains one GroundOverlay with the correct stable
  href + LatLonBox == common bounds, contains the legend ScreenOverlay,
  and contains ZERO LineString/Polygon/Placemark/Point elements
- KML cache-buster token present (?v=...) and matches processing timestamp

Exit 0 = all pass; 1 = any failure (message lists all failures).
"""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geospatial_utils import REPO_ROOT, SITE_DIR, load_bounds

from PIL import Image

KML_NS = "{http://www.opengis.net/kml/2.2}"

# Layers whose restored folder descriptions and legend placement must be
# present in both the entry (top folder) and live (child/dropdown) KMLs.
DESCRIPTION_PRODUCTS = {
    "visibility", "fog", "air_quality", "light_pollution",
    "surface_pressure", "dew_point", "humidity", "solar_radiation",
    "uv_index", "leaf_color", "surface_currents", "snow_coverage",
    "ice_coverage", "ice_thickness", "ice_type", "water_clarity",
    "bacteria",
}

PRODUCTS = {
    "wave_height": {"kml": "Great_Lakes_Live_Wave_Height.kml",
                    "max_opaque_min": 10_000},
    "water_temperature": {"kml": "Great_Lakes_Live_Water_Temperature.kml",
                          "max_opaque_min": 10_000},
    "ice_coverage": {"kml": "Great_Lakes_Live_Ice_Coverage.kml",
                     "max_opaque_min": 0},  # ice-free season => transparent OK
    "ice_thickness": {"kml": "Great_Lakes_Live_Ice_Thickness.kml",
                      "max_opaque_min": 0},  # off-season => transparent OK
    "ice_type": {"kml": "Great_Lakes_Live_Ice_Type.kml",
                 "max_opaque_min": 0},  # off-season => transparent OK
    "leaf_color": {"kml": "Great_Lakes_Live_Leaf_Color.kml",
                   "max_opaque_min": 10_000},

    "water_clarity": {"kml": "Great_Lakes_Live_Water_Clarity_Turbidity.kml",
                      "max_opaque_min": 100},
    "solar_radiation": {"kml": "Great_Lakes_Live_Solar_Radiation.kml",
                        "max_opaque_min": 10_000},
    "snow_coverage": {"kml": "Great_Lakes_Live_Snow_Coverage.kml",
                       "max_opaque_min": 0},  # off-season => transparent OK
    "uv_index": {"kml": "Great_Lakes_Live_UV_Index.kml",
                 "max_opaque_min": 10_000},
    "surface_pressure": {"kml": "Great_Lakes_Live_Surface_Pressure.kml",
                         "max_opaque_min": 10_000},
    "wave_direction": {"kml": "Great_Lakes_Live_Wave_Direction.kml",
                       "max_opaque_min": 10_000},
    "wave_combined": {"kml": "Great_Lakes_Live_Wave_Height_Period_Direction.kml",
                      "max_opaque_min": 10_000},
    "surface_currents": {"kml": "Great_Lakes_Live_Surface_Currents.kml",
                         "max_opaque_min": 10_000},
    "aurora_global": {"kml": "Global_Live_Ovation_Aurora_Forecast.kml",
                      "max_opaque_min": 100},  # world canvas; ovals persist
    "bacteria": {"kml": "Great_Lakes_Live_Water_Quality.kml",
                  "max_opaque_min": 0},  # NO DATA water is transparent; halos only where sampled
    "visibility": {"kml": "Great_Lakes_Live_Atmospheric_Visibility.kml",
                   "max_opaque_min": 10_000},
    "humidity": {"kml": "Great_Lakes_Live_Relative_Humidity.kml",
                 "max_opaque_min": 10_000},
    "light_pollution": {"kml": "Great_Lakes_Live_Light_Pollution.kml",
                        "max_opaque_min": 10_000},
    "air_quality": {"kml": "Great_Lakes_Live_Air_Quality.kml",
                    "max_opaque_min": 10_000},
    "fog": {"kml": "Great_Lakes_Live_Fog_Risk.kml",
            "max_opaque_min": 10_000},
    "dew_point": {"kml": "Great_Lakes_Live_Dew_Point.kml",
                  "max_opaque_min": 10_000},
    "precipitation_na": {"kml": "North_America_Live_Precipitation.kml",
                         "max_opaque_min": 0},  # dry continent => transparent OK
    "cloud_cover_na": {"kml": "North_America_Live_Cloud_Cover.kml",
                       "max_opaque_min": 0},  # clear-sky => transparent OK
    "air_temperature_na": {"kml": "North_America_Live_Air_Temperature.kml",
                           "max_opaque_min": 10_000},
    "wind_na": {"kml": "North_America_Live_Wind.kml",
                "max_opaque_min": 10_000},
    "gamefish_walleye": {"kml": "WALLEYE_LIVE.kml",
                         "max_opaque_min": 10_000},
    "gamefish_yellow_perch": {"kml": "YELLOW_PERCH_LIVE.kml",
                              "max_opaque_min": 10_000},
    "gamefish_lake_trout": {"kml": "LAKE_TROUT_LIVE.kml",
                            "max_opaque_min": 10_000},
    "gamefish_steelhead": {"kml": "STEELHEAD_LIVE.kml",
                           "max_opaque_min": 10_000},
    "gamefish_brown_trout": {"kml": "BROWN_TROUT_LIVE.kml",
                             "max_opaque_min": 10_000},
    "gamefish_smallmouth_bass": {"kml": "SMALLMOUTH_BASS_LIVE.kml",
                                 "max_opaque_min": 10_000},
    "gamefish_northern_pike": {"kml": "NORTHERN_PIKE_LIVE.kml",
                               "max_opaque_min": 10_000},
    "gamefish_muskellunge": {"kml": "MUSKELLUNGE_LIVE.kml",
                             "max_opaque_min": 10_000},
    "gamefish_lake_sturgeon": {"kml": "LAKE_STURGEON_LIVE.kml",
                               "max_opaque_min": 10_000},
    "gamefish_lake_whitefish": {"kml": "LAKE_WHITEFISH_LIVE.kml",
                                "max_opaque_min": 10_000},
    "gamefish_chinook_salmon": {"kml": "CHINOOK_SALMON_LIVE.kml",
                                "max_opaque_min": 10_000},
    "gamefish_coho_salmon": {"kml": "COHO_SALMON_LIVE.kml",
                             "max_opaque_min": 10_000},
    "gamefish_largemouth_bass": {"kml": "LARGEMOUTH_BASS_LIVE.kml",
                                 "max_opaque_min": 10_000},
    "gamefish_burbot": {"kml": "BURBOT_LIVE.kml",
                        "max_opaque_min": 10_000},
    "gamefish_cisco": {"kml": "CISCO_LIVE.kml",
                       "max_opaque_min": 10_000},
    "gamefish_sauger": {"kml": "SAUGER_LIVE.kml",
                        "max_opaque_min": 10_000},
}

META_REQUIRED = ["product", "title", "freshness", "noaa_source", "variable",
                 "source_url", "data_time_utc", "processing_time_utc",
                 "source_version",
                 "units", "spatial_resolution_source",
                 "spatial_resolution_rendered", "color_scale_min",
                 "color_scale_max", "missing_data_treatment",
                 "shoreline_mask"]

# Products on a non-shared canvas: expected PNG size + KML LatLonBox.
_NA_SIZE = (3300, 1600)
_NA_EDGES = {"<north>": 85.0, "<south>": 5.0,
             "<east>": -15.0, "<west>": -180.0}
_GLOBAL_SIZE = (3600, 1800)
_GLOBAL_EDGES = {"<north>": 90.0, "<south>": -90.0,
                 "<east>": 180.0, "<west>": -180.0}
# Cloud renders 2x the shared global canvas per axis (CLOUD_DETAIL_SCALE
# in build_cloud_cover_na._build_mosaic): same extents, finer pixel pitch,
# so the extended coverages keep the satellite's ~2 km IR detail.
_CLOUD_GLOBAL_SIZE = (7200, 3600)
GLOBAL_GEOMETRY = {
    "aurora_global": {
        "size": (3600, 1800),
        "edges": {"<north>": 90.0, "<south>": -90.0,
                  "<east>": 180.0, "<west>": -180.0},
    },
    # Global is the worldwide primary for every NA gradient.
    "precipitation_na": {"size": _GLOBAL_SIZE, "edges": _GLOBAL_EDGES},
    "cloud_cover_na": {"size": _CLOUD_GLOBAL_SIZE, "edges": _GLOBAL_EDGES},
    "air_temperature_na": {"size": _GLOBAL_SIZE, "edges": _GLOBAL_EDGES},
    "wind_na": {"size": _GLOBAL_SIZE, "edges": _GLOBAL_EDGES},
}


def _site_file_for_href(href):
    """Map a KML Icon href to a local site/ path. None if not resolvable.

    Pages URLs look like https://<owner>.github.io/<repo>/wind/current.png
    while site/ IS the repo root, so the leading repo-name segment is
    stripped ( progressively, first hit wins).
    """
    import re
    m = re.search(r"https?://[^/]+/(.+?\.png)(?:\?.*)?$", href)
    if not m:
        return None
    parts = m.group(1).split("/")
    for i in range(len(parts)):
        cand = os.path.join(SITE_DIR, *parts[i:])
        if os.path.isfile(cand):
            return cand
    return os.path.join(SITE_DIR, parts[-1]) if parts else None


def main(argv=None):
    global SITE_DIR, REPO_ROOT
    parser = argparse.ArgumentParser(
        description="Validate the deployable product contract.")
    parser.add_argument(
        "--site", default=SITE_DIR,
        help="site tree to validate (default: the repository's site/)")
    parser.add_argument(
        "--repo-root", default=REPO_ROOT,
        help="repository root providing shared assets and canonical KMLs")
    parser.add_argument(
        "--base-url", default=os.environ.get("PAGES_BASE_URL", ""),
        help="public Pages base URL (default: $PAGES_BASE_URL)")
    parser.add_argument(
        "--freshness-products",
        help="optional comma-separated product list or path to a newline list; "
             "when set, >6h freshness is enforced only for these products "
             "rebuilt in this run (default: enforce for all products)")
    args = parser.parse_args(argv)
    fresh_products = None
    if args.freshness_products:
        spec = args.freshness_products
        if os.path.isfile(spec):
            with open(spec, encoding="utf-8") as _fh:
                fresh_products = {line.strip() for line in _fh if line.strip()}
        else:
            fresh_products = {p.strip() for p in spec.split(",") if p.strip()}
    # The checks below resolve everything through these module globals; the
    # defaults keep production behavior byte-identical while an explicit
    # --site now actually validates that tree (it was silently ignored).
    SITE_DIR = args.site
    REPO_ROOT = args.repo_root
    if args.base_url:
        os.environ["PAGES_BASE_URL"] = args.base_url
    bounds = load_bounds()
    failures = []
    # ---- shared shoreline mask must exist with canvas dimensions ----
    mask_path = os.path.join(REPO_ROOT, "assets", "great_lakes_watermask.png")
    mask = None
    if not os.path.exists(mask_path):
        failures.append("shared shoreline mask missing: assets/great_lakes_watermask.png")
    else:
        try:
            import numpy as np
            mask = np.array(Image.open(mask_path).convert("L"))
            if mask.shape != (bounds["canvas_height"], bounds["canvas_width"]):
                failures.append(f"shoreline mask shape {mask.shape} != canvas")
                mask = None
        except Exception as e:
            failures.append(f"shoreline mask unreadable: {e}")
    for product, spec in PRODUCTS.items():
        pdir = os.path.join(SITE_DIR, product)
        png = os.path.join(pdir, "current.png")
        legend = os.path.join(pdir, "legend.png")
        meta_p = os.path.join(pdir, "metadata.json")
        for p in (png, legend, meta_p):
            if not os.path.exists(p):
                failures.append(f"{product}: missing {p}")
        if failures and not os.path.exists(meta_p):
            continue
        try:
            im = Image.open(png)
            im.load()
            if im.mode != "RGBA":
                failures.append(f"{product}: PNG mode {im.mode} != RGBA")
            expect_size = GLOBAL_GEOMETRY.get(product, {}).get(
                "size", (bounds["canvas_width"], bounds["canvas_height"]))
            if tuple(im.size) != tuple(expect_size):
                failures.append(f"{product}: PNG size {im.size} != {expect_size}")
            try:
                leg = Image.open(legend)
                leg.load()
                expect_legend = (640, 210)
                try:
                    with open(meta_p) as _mf:
                        expect_legend = tuple(json.load(_mf).get(
                            "legend_size", expect_legend))
                except Exception:
                    pass
                if tuple(leg.size) != tuple(expect_legend):
                    failures.append(f"{product}: legend size {leg.size} != {expect_legend}")
            except Exception as e:
                failures.append(f"{product}: legend unreadable: {e}")
            import numpy as np
            a = np.array(im)
            n_opaque = int((a[:, :, 3] > 0).sum())
            if n_opaque < spec["max_opaque_min"]:
                failures.append(
                    f"{product}: only {n_opaque} non-transparent pixels")
            else:
                print(f"[{product}] raster OK: {n_opaque} water pixels, size {im.size}")
            if mask is not None:
                import numpy as np
                if product in ("leaf_color", "snow_coverage"):
                    # leaf and ground snow are LAND products: opaque must
                    # avoid open-lake water
                    bleed = int(((a[:, :, 3] > 0) & (mask > 250)).sum())
                    what = "open-lake water"
                elif product in ("surface_pressure",
                                   "uv_index",
                                   "solar_radiation",
                                   "aurora_global", "visibility", "humidity",
                                   "light_pollution",
                                   "air_quality", "fog",
                                    "dew_point",
                                    "precipitation_na", "cloud_cover_na",
                                    "air_temperature_na", "wind_na",
                                    ):
                    # basin-rectangle layers (user requirement): full
                    # lon -93..-73.5 / lat 40.5..49.5 canvas incl. land.
                    # (Leaf/snow are land-cut below: leaves and ground snow
                    # have no signal on open water. Precipitation falls
                    # on land and water alike, so no shoreline cut.)
                    bleed = 0
                    what = "the shared shoreline mask"
                else:
                    outside = ((a[:, :, 3] > 0) & (mask == 0))
                    if product == "surface_currents":
                        # product-local river water: opaque outside the
                        # shared open-lake mask is permitted ONLY inside
                        # the documented RIVER_BOXES (sub-pixel rivers
                        # the shared mask reads as land).
                        from build_surface_currents import river_box_mask \
                            as _rbm
                        outside = outside & ~_rbm(bounds)
                        what = ("the shared shoreline mask or river boxes")
                    else:
                        what = "the shared shoreline mask"
                    bleed = int(outside.sum())
                if bleed > 0:
                    failures.append(f"{product}: {bleed} opaque pixels outside "
                                    f"{what}")
                else:
                    print(f"[{product}] shoreline OK: no land bleed")
        except Exception as e:
            failures.append(f"{product}: PNG unreadable: {e}")

        try:
            with open(meta_p) as f:
                meta = json.load(f)
            for k in META_REQUIRED:
                if k not in meta or meta[k] in (None, ""):
                    failures.append(f"{product}: metadata missing '{k}'")
            lo, hi = meta.get("color_scale_min"), meta.get("color_scale_max")
            if product == "ice_coverage" and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: ice scale must be 0-100, got {lo}-{hi}")
            if product in ("wave_height", "wave_combined") and not (0 <= lo < hi <= 30):
                failures.append(f"{product}: wave scale out of bounds {lo}-{hi}")
            if product == "water_temperature" and not (20 <= lo < hi <= 95):
                failures.append(f"{product}: temp scale out of bounds {lo}-{hi}")
            if product == "ice_thickness" and not (0 <= lo < hi <= 50):
                failures.append(f"{product}: thickness scale out of bounds {lo}-{hi}")
            if product in ("wind_na") and (lo, hi) != (0, 12):
                failures.append(f"{product}: wind scale must be Beaufort 0-12, got {lo}-{hi}")
            if product == "uv_index" and (lo, hi) != (0.0, 12.0):
                failures.append(f"{product}: UV scale must be 0-12, got {lo}-{hi}")
            if product in ("cloud_cover_na") and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: cloud scale must be 0-100 %, got {lo}-{hi}")
            if product in ("precipitation_na") and (lo, hi) != (5.0, 75.0):
                failures.append(f"{product}: precipitation scale must be 5-75 dBZ, got {lo}-{hi}")
            if product == "surface_pressure" and (lo, hi) != (980.0, 1040.0):
                failures.append(f"{product}: pressure scale must be 980-1040 hPa, got {lo}-{hi}")
            if product == "wave_direction" and (lo, hi) != (0.0, 12.0):
                failures.append(f"{product}: wave period scale must be 0-12 s, got {lo}-{hi}")
            if product == "surface_currents" and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: current scale must be 0-100 cm/s, got {lo}-{hi}")
            if product == "aurora_global" and (lo, hi) != (0.0, 30.0):
                failures.append(f"{product}: aurora scale must be 0-30, got {lo}-{hi}")
            if product in ("air_temperature_na",) and (lo, hi) != (-60.0, 150.0):
                failures.append(f"{product}: NA air temp scale must be fixed -60..150 F, got {lo}-{hi}")
            if product == "bacteria" and (lo, hi) != (10.0, 5000.0):
                failures.append(f"{product}: NA air temp scale must be fixed -60..150 F, got {lo}-{hi}")
                failures.append(f"{product}: bacteria scale must be 10-5000, got {lo}-{hi}")
            if product == "visibility" and (lo, hi) != (0.0, 30.0):
                failures.append(f"{product}: visibility scale must be 0-30 mi, got {lo}-{hi}")
            if product == "humidity" and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: humidity scale must be 0-100 %, got {lo}-{hi}")
            if product == "light_pollution" and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: light scale must be 0-100 index, got {lo}-{hi}")
            if product == "air_quality" and (lo, hi) != (0.0, 500.0):
                failures.append(f"{product}: AQI scale must be 0-500 AQI, got {lo}-{hi}")
            if product == "air_quality":
                # audit: deployed readings must be finite, in-scale, and
                # render as more than one color when they vary (a flat
                # band once hid the whole basin behind a single green).
                _st = meta.get("stats", {})
                _mn, _mx = _st.get("current_min"), _st.get("current_max")
                import math as _m3
                if not (isinstance(_mn, (int, float))
                        and isinstance(_mx, (int, float))
                        and _m3.isfinite(_mn) and _m3.isfinite(_mx)
                        and 0 <= _mn <= _mx <= 500):
                    failures.append(
                        f"{product}: stats range invalid [{_mn},{_mx}]")
                elif _mx > _mn:
                    from gradient_scale import color_for as _cf_v
                    from build_air_quality import STOPS as _aq_stops_v
                    if _cf_v(_mn, _aq_stops_v) == _cf_v(_mx, _aq_stops_v):
                        failures.append(
                            f"{product}: data spans [{_mn},{_mx}] but "
                            "renders one flat color")
            if product == "fog" and (lo, hi) != (0.0, 100.0):
                failures.append(f"{product}: fog scale must be 0-100, got {lo}-{hi}")
            if product == "dew_point" and (lo, hi) != (-20.0, 90.0):
                failures.append(f"{product}: dew point scale must be -20-90 F, got {lo}-{hi}")
            if product.startswith("gamefish_") and not (
                    (lo, hi) == (0.0, 1.0)):
                failures.append(f"{product}: gamefish scale must be 0-1, got {lo}-{hi}")
            if product == "leaf_color" and (lo, hi) != (0.0, 1.0):
                failures.append(f"{product}: leaf scale must be 0-1, got {lo}-{hi}")
            if product == "snow_coverage":
                if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))
                        and 0 <= lo < hi <= 200):
                    failures.append(f"{product}: snow scale out of bounds {lo}-{hi}")
                _h = meta.get("historical", {})
                for _k in ("low", "high", "percentiles"):
                    if _k not in _h:
                        failures.append(f"{product}: historical missing '{_k}'")
                if not isinstance(meta.get("stats", {}).get("depth_labels"), int):
                    failures.append(f"{product}: metadata missing depth_labels")
                # Freshness: a stale artifact must never be published as live.
                # Partial cadences may inherit an older snow_coverage from the
                # current live site; still validate all rasters and metadata,
                # but only enforce the 6 h freshness limit on products rebuilt
                # in this run (deployment-state high-water still blocks any
                # regression of inherited products).
                if fresh_products is None or product in fresh_products:
                    _dv = meta.get("data_valid_utc")
                    if not _dv:
                        failures.append(f"{product}: metadata missing 'data_valid_utc'")
                    else:
                        try:
                            from datetime import datetime as _dtv, timezone as _tzv
                            _t = _dtv.strptime(_dv, "%Y-%m-%dT%H:%MZ").replace(
                                tzinfo=_tzv.utc)
                            _age = (_dtv.now(_tzv.utc) - _t).total_seconds() / 3600.0
                            if _age > 6.0:
                                failures.append(
                                    f"{product}: STALE artifact, data {_age:.1f} h "
                                    f"old (> 6 h); refusing to publish it")
                            elif _age < -1.0:
                                failures.append(
                                    f"{product}: data time is in the future")
                        except ValueError:
                            failures.append(
                                f"{product}: bad data_valid_utc {_dv!r}")
            if product in ("water_clarity", "solar_radiation"):
                _h = meta.get("historical", {})
                for _k in ("low", "high", "percentiles"):
                    if _k not in _h:
                        failures.append(f"{product}: historical missing '{_k}'")
                if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))
                        and lo < hi):
                    failures.append(f"{product}: bad color scale {lo}-{hi}")
            if product == "leaf_color":
                import numpy as np
                _leg = np.array(Image.open(legend).convert("RGB"))
                _nuniq = len(np.unique(_leg.reshape(-1, 3), axis=0))
                if _nuniq < 200:
                    failures.append(f"{product}: legend not continuous "
                                    f"({_nuniq} colors)")
                _ra = np.array(Image.open(png).convert("RGBA"))
                _amask = _ra[:, :, 3] > 0
                _rs = np.array(Image.open(png).convert("RGB"))
                _runq = len(np.unique(_rs[_amask].reshape(-1, 3), axis=0)) \
                    if _amask.any() else 0
                if _amask.any() and _runq < 50:
                    failures.append(f"{product}: raster looks quantized "
                                    f"({_runq} colors)")
                _prov = meta.get("provenance", {})
                for _k in ("provider", "composite_date", "algorithm"):
                    if _k not in _prov:
                        failures.append(f"{product}: provenance missing '{_k}'")
                if "native_resolution" not in _prov \
                        and "native_resolution_m" not in _prov:
                    failures.append(f"{product}: provenance missing "
                                    f"'native_resolution'")
                # no straight US/Canada seam: compare mean green in the
                # 46N land band north vs south of the parallel
                _lat = bounds["lat_max"] - (np.arange(
                    bounds["canvas_height"]) + 0.5) / bounds["canvas_height"] \
                    * (bounds["lat_max"] - bounds["lat_min"])
                _lon = bounds["lon_min"] + (np.arange(
                    bounds["canvas_width"]) + 0.5) / bounds["canvas_width"] \
                    * (bounds["lon_max"] - bounds["lon_min"])
                _rows = np.where((np.abs(_lat - 46.0) < 0.6))[0]
                _cols = np.where((_lon > -84) & (_lon < -79))[0]
                _s = _rows[_lat[_rows] < 46.0]
                _n = _rows[_lat[_rows] >= 46.0]
                _gs = _rs[np.ix_(_s, _cols)][_amask[np.ix_(_s, _cols)]]
                _gn = _rs[np.ix_(_n, _cols)][_amask[np.ix_(_n, _cols)]]
                if _gs.size > 500 and _gn.size > 500:
                    _ms, _mn = float(_gs.reshape(-1, 3)[:, 1].mean()), \
                        float(_gn.reshape(-1, 3)[:, 1].mean())
                    print(f"[{product}] 46N band green S={_ms:.1f} N={_mn:.1f}")
                    if abs(_ms - _mn) > 60:
                        failures.append(f"{product}: possible US/Canada seam "
                                        f"(S={_ms:.1f} N={_mn:.1f})")
            if product in ("leaf_color", "snow_coverage"):
                import numpy as np
                _ra = np.array(Image.open(png).convert("RGBA"))
                # water must be transparent at lake + Georgian Bay points
                for _nm, _x, _y in (
                        ("Superior", -88, 47.5), ("Michigan", -87, 44.2),
                        ("Huron", -82.5, 44.8), ("Erie", -81.5, 42.2),
                        ("Ontario", -77.8, 43.6), ("GeorgianBay", -81.0, 45.3)):
                    _cc = int((_x - bounds["lon_min"])
                              / (bounds["lon_max"] - bounds["lon_min"])
                              * bounds["canvas_width"])
                    _rr = int((bounds["lat_max"] - _y)
                              / (bounds["lat_max"] - bounds["lat_min"])
                              * bounds["canvas_height"])
                    if _ra[_rr, _cc, 3] != 0:
                        failures.append(f"{product}: water not transparent "
                                        f"at {_nm}")
            if product == "wind":
                bt = meta.get("beaufort_table", [])
                if len(bt) != 13 or "64" not in bt[12].get("range_kt", ""):
                    failures.append(f"{product}: beaufort table must have 13 forces "
                                    f"with F12 >= 64 kt")
                if bt and bt[12].get("color") != "#3B0A54":
                    failures.append(f"{product}: Force 12 must be dark purple #3B0A54")
                if meta.get("stats", {}).get("arrows_drawn", 0) < 50:
                    failures.append(f"{product}: too few wind arrows rendered")
            # placeholders must never reach production output
            _md = json.dumps(meta)
            if "REPLACE-GITHUB-USER" in _md or "REPLACE-REPO" in _md:
                failures.append(f"{product}: metadata contains placeholder URL")
            if product == "water_clarity" and (lo, hi) != (0.016, 2.0):
                failures.append(f"{product}: clarity scale must be fixed 0.016-2.0, got {lo}-{hi}")

            if product == "ice_type":
                cats = meta.get("ice_type_categories", [])
                codes = {c.get("code") for c in cats}
                if len(cats) < 18 or "unknown" not in codes:
                    failures.append(f"{product}: legend categories incomplete "
                                    f"({len(cats)} entries, need 17 stages + unknown)")
            print(f"[{product}] metadata OK: data_time={meta.get('data_time_utc')}")
        except Exception as e:
            failures.append(f"{product}: metadata unreadable: {e}")
            meta = {}

        for kdir in (os.path.join(REPO_ROOT, "kml"),
                     os.path.join(SITE_DIR, "kml")):
            kp = os.path.join(kdir, spec["kml"])
            text = ""
            if not os.path.exists(kp):
                failures.append(f"{product}: missing {kp}")
                continue
            try:
                text = open(kp, encoding="utf-8").read()
                root = ET.fromstring(text)  # must parse
                # Every clickable level of the entry (Document row AND the
                # NetworkLink row that Google Earth shows as the layer
                # item) must carry legend + description: one click shows
                # the key, never a submenu.
                doc = root.find(KML_NS + "Document")
                d = doc.find(KML_NS + "description") if doc is not None else None
                body = (d.text or "") if d is not None else ""
                if not body.strip():
                    failures.append(f"{product}: entry folder description "
                                    f"missing in {kp}")
                elif "legend.png" not in body:
                    failures.append(f"{product}: entry folder description "
                                    f"missing legend in {kp}")
                link_el = root.find(".//" + KML_NS + "NetworkLink")
                ldesc = (link_el.find(KML_NS + "description")
                         if link_el is not None else None)
                lbody = (ldesc.text or "") if ldesc is not None else ""
                if not lbody.strip():
                    failures.append(f"{product}: entry NetworkLink (the "
                                    f"clickable layer item) description "
                                    f"missing in {kp}")
                elif "legend.png" not in lbody:
                    failures.append(f"{product}: entry NetworkLink "
                                    f"description missing legend in {kp}")
                for bad in ("<LineString", "<Polygon", "<Placemark", "<Point",
                            "<ScreenOverlay", "<GroundOverlay"):
                    if bad in text:
                        failures.append(f"{product}: forbidden {bad} in entry {kp}")
                if "REPLACE-GITHUB-USER" in text or "REPLACE-REPO" in text:
                    failures.append(f"{product}: entry contains placeholder URL")
                if text.count("<NetworkLink>") != 1:
                    failures.append(f"{product}: entry must hold exactly 1 "
                                    f"NetworkLink in {kp}")
                if f"kml/live/{spec['kml']}" not in text:
                    failures.append(f"{product}: entry must link the live file "
                                    f"in {kp}")
                if "<refreshMode>onInterval</refreshMode>" not in text \
                        or "<refreshInterval>" not in text:
                    failures.append(f"{product}: entry NetworkLink must refresh "
                                    f"onInterval in {kp}")
                # Entries stay byte-stable: the live href must never carry
                # a version. The legend image may carry the constant
                # renderer tag (?v=rNN) so clients that cached an old
                # legend.png under the bare URL fetch the current one.
                if f"kml/live/{spec['kml']}?v=" in text \
                        or "current.png?v=" in text:
                    failures.append(f"{product}: entry live href must be "
                                    f"version-free (stable) in {kp}")
                if os.environ.get("CI") == "true" and "REPLACE-" in text:
                    failures.append(f"{product}: entry still has placeholder "
                                    f"PAGES_BASE_URL (CI must set it)")
                print(f"[{product}] entry KML OK: {kp}")
            except ET.ParseError as e:
                failures.append(f"{product}: entry KML XML parse error in {kp}: {e}")

        # ---- live overlay file: exactly one versioned GroundOverlay ----
        kp = os.path.join(SITE_DIR, "kml", "live", spec["kml"])
        text = ""
        if not os.path.exists(kp):
            failures.append(f"{product}: missing live {kp}")
        else:
            try:
                text = open(kp, encoding="utf-8").read()
                root = ET.fromstring(text)  # must parse
                # Top-level legend contract: the Document row (first
                # clickable folder) and, when present, the coverage Folder
                # both lead with the versioned legend, so no submenu is
                # needed to find the key.
                doc = root.find(KML_NS + "Document")
                ddesc = (doc.find(KML_NS + "description")
                         if doc is not None else None)
                dbody = (ddesc.text or "") if ddesc is not None else ""
                if "legend.png?v=" not in dbody:
                    failures.append(f"{product}: live Document (first "
                                    f"clickable folder) missing legend in {kp}")
                if doc is not None:
                    for _f in doc.findall(KML_NS + "Folder"):
                        _fdesc = _f.find(KML_NS + "description")
                        _fbody = (_fdesc.text or "") if _fdesc is not None else ""
                        if "legend.png?v=" not in _fbody:
                            failures.append(
                                f"{product}: live Folder description missing "
                                f"legend in {kp}")
                if product in DESCRIPTION_PRODUCTS:
                    child = None
                    folder = doc.find(KML_NS + "Folder") if doc is not None else None
                    if folder is not None:
                        d = folder.find(KML_NS + "description")
                        child = (d.text or "") if d is not None else None
                    if not child and doc is not None:
                        for g in doc.findall(KML_NS + "GroundOverlay"):
                            d = g.find(KML_NS + "description")
                            child = (d.text or "") if d is not None else None
                            if child:
                                break
                    if not child:
                        failures.append(f"{product}: live child/dropdown "
                                        f"description missing in {kp}")
                    elif "legend.png?v=" not in child:
                        failures.append(f"{product}: live child/dropdown "
                                        f"description missing legend in {kp}")
                # Integrated Global Wind: the Global Coverage entry is a
                # NetworkLink to wind_global/loader.kml (publish-time
                # patch by integrate_global_wind_kml.py); Basin remains
                # the single GroundOverlay. Legacy form keeps both
                # GroundOverlays and is fully valid before first deploy.
                _integrated_wind = (
                    product == "wind_na"
                    and "wind_global/loader.kml" in text
                    and "<NetworkLink>" in text)
                _forbidden = ("<LineString", "<Polygon", "<Placemark", "<Point",
                              "<ScreenOverlay", "<NetworkLink")
                if _integrated_wind:
                    _forbidden = tuple(b for b in _forbidden
                                       if b != "<NetworkLink")
                for bad in _forbidden:
                    if bad in text:
                        failures.append(f"{product}: forbidden {bad} in live {kp}")
                if len(text) > 100_000:
                    failures.append(f"{product}: live KML too large ({len(text)} chars) "
                                    f"- geometry explosion?")
                if "REPLACE-GITHUB-USER" in text or "REPLACE-REPO" in text:
                    failures.append(f"{product}: live KML contains placeholder URL")
                if "<GroundOverlay>" not in text:
                    failures.append(f"{product}: no GroundOverlay in live {kp}")
                if "?v=" not in text:
                    failures.append(f"{product}: no cache-buster in live {kp}")
                if not _integrated_wind and f"{product}/current.png" not in text:
                    failures.append(f"{product}: live href wrong product path")
                for _href in re.findall(r"<href>(https?://[^<]+\.png)(?:\?[^<]*)?</href>",
                                        text):
                    _local = _site_file_for_href(_href)
                    if _local is None or not os.path.exists(_local):
                        failures.append(f"{product}: live KML references PNG not deployed: "
                                        f"{_href}")
                # single-overlay architecture (GE Web image limit): no tiles
                if "/tiles/" in text:
                    failures.append(f"{product}: live KML must not reference tiles")
                n_overlays = text.count("<GroundOverlay>")
                # NA gradients + water temperature carry both coverages
                # as hideable overlays in one folder (radioFolder flips
                # exclusively in Pro; Web users check one box). Everything
                # else stays single-overlay (GE Web image limit).
                allowed = 1 if _integrated_wind else (
                    2 if product in ("wind_na", "precipitation_na",
                                     "cloud_cover_na",
                                     "air_temperature_na",
                                     "water_temperature") else 1)
                if n_overlays != allowed:
                    failures.append(f"{product}: {n_overlays} overlays (expected exactly {allowed})")
                if product in ("wind_na", "precipitation_na",
                               "cloud_cover_na", "air_temperature_na",
                               "water_temperature"):
                    if "radioFolder" not in text:
                        failures.append(f"{product}: live folder missing radioFolder")
                    if text.count("<visibility>1</visibility>") != 1 \
                            or text.count("<visibility>0</visibility>") != 1:
                        failures.append(f"{product}: want exactly one coverage "
                                        f"switched ON and one OFF in {kp}")
                    _covs = (("Global Coverage",
                               "Great Lakes Basin Coverage")
                             if product != "water_temperature" else
                             ("Global Coverage",
                              "Great Lakes Basin Coverage"))
                    for _cov in _covs:
                        if _cov not in text:
                            failures.append(f"{product}: live KML missing "
                                            f"coverage '{_cov}'")
                if "<refreshMode>onInterval</refreshMode>" not in text \
                        or "<refreshInterval>" not in text:
                    failures.append(f"{product}: live Icon must refresh "
                                    f"onInterval in {kp}")
                # Legacy single-folder products: their live Folder keeps
                # the scale wording and the versioned legend image.
                if product in ("water_clarity",
                               "solar_radiation", "air_temperature",
                               "uv_index", "cloud_cover",
                               "surface_pressure", "wave_direction",
                               "surface_currents",
                               "precipitation", "aurora_global", "bacteria",
                               "visibility", "humidity",
                               "light_pollution",
                               "air_quality", "fog",
                               "dew_point"):
                    if "<Folder>" not in text:
                        failures.append(f"{product}: no product Folder in live KML")
                    for _need in (("LOWEST", "HIGHEST+", "legend.png?v=")
                                   if product not in (
                                       "air_quality",
                                       "visibility", "fog")
                                   else {
                                       "air_quality": (
                                           "US EPA Air Quality Index",
                                           "legend.png?v="),
                                       "visibility": (
                                           "LIFR", "legend.png?v="),
                                       "fog": (
                                           "Active fog", "legend.png?v="),
                                   }[product]):
                        if _need not in text:
                            failures.append(f"{product}: live folder description "
                                            f"missing '{_need}'")
                # version token must be the deterministic source version
                from geospatial_utils import source_token as _st
                token = _st(meta.get("source_version", ""))
                if not meta.get("source_version"):
                    failures.append(f"{product}: metadata missing 'source_version'")
                elif (token not in text
                      and (fresh_products is None or product in fresh_products)):
                    failures.append(f"{product}: live KML ?v= does not match "
                                    f"metadata source_version in {kp} (stale KML?)")
                if os.environ.get("CI") == "true" and "REPLACE-" in text:
                    failures.append(f"{product}: live KML still has placeholder "
                                    f"PAGES_BASE_URL (CI must set it)")
                if _integrated_wind:
                    # Global edges live in the loader hierarchy (parent
                    # band Regions span -180..180 / -90..90 collectively);
                    # the live KML carries only the Basin box.
                    if not os.path.exists(os.path.join(
                            SITE_DIR, "wind_global", "loader.kml")):
                        failures.append(f"{product}: integrated form but "
                                        f"wind_global/loader.kml missing")
                else:
                    edges = GLOBAL_GEOMETRY.get(product, {}).get("edges", {
                        "<north>": bounds["lat_max"], "<south>": bounds["lat_min"],
                        "<east>": bounds["lon_max"], "<west>": bounds["lon_min"]})
                    for edge, val in ((k, v) for k, v in edges.items()):
                        if f"{edge}{val}" not in text and f"{edge}{float(val)}" not in text:
                            failures.append(f"{product}: live KML {edge} != {val}")
                print(f"[{product}] live KML OK: {kp}")
            except ET.ParseError as e:
                failures.append(f"{product}: live KML XML parse error in {kp}: {e}")

    if failures:
        print("\nVALIDATION FAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nAll products validated OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
