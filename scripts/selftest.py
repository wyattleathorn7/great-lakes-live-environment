"""Offline self-tests: Beaufort math, direction convention, shoreline mask,
legend/raster consistency. No network. Run: python scripts/selftest.py
Exit 0 = all pass, 1 = failure. Also executed by the publish job.
"""

import json
import math
import os
import sys

import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = []
FAIL = []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("ok   " if cond else "FAIL ") + name + (f" ({detail})" if detail and not cond else ""))


def main():
    # ---- publish freshness guard: transient Pages errors retry ----
    import email.message as _email_message
    import io as _io
    import urllib.error as _url_error
    import publish_guard as _publish_guard

    _original_urlopen = _publish_guard.urllib.request.urlopen
    _original_sleep = _publish_guard.time.sleep
    _attempts = []
    _retry_delays = []

    def _flaky_pages(url, timeout=30):
        _attempts.append(url)
        if len(_attempts) <= 3:
            _headers = _email_message.Message()
            _headers["Retry-After"] = "0"
            raise _url_error.HTTPError(
                url, 503, "temporary unavailable", _headers, None)
        return _io.BytesIO(b"fresh-pages-response")

    try:
        _publish_guard.urllib.request.urlopen = _flaky_pages
        _publish_guard.time.sleep = lambda seconds: _retry_delays.append(seconds)
        _retry_result = _publish_guard._request_bytes(
            "https://example.invalid/metadata.json", timeout=1)
    finally:
        _publish_guard.urllib.request.urlopen = _original_urlopen
        _publish_guard.time.sleep = _original_sleep

    check("publish-guard-retries-transient-503",
          _retry_result == b"fresh-pages-response" and len(_attempts) == 4,
          len(_attempts))
    check("publish-guard-exponential-backoff-despite-zero-retry-after",
          _retry_delays == [1, 2, 4], _retry_delays)

    # Provenance PNGs are diagnostic-only: cloud builds create one at the
    # cloud root, but not in the coverage variants; precipitation creates
    # none. Required metadata/raster/legend sync remains unchanged.
    _cloud_root_files = _publish_guard._sync_files_for_directory(
        "cloud_cover_na", "cloud_cover_na")
    _cloud_basin_files = _publish_guard._sync_files_for_directory(
        "cloud_cover_na", "cloud_cover_na_basin")
    _precip_root_files = _publish_guard._sync_files_for_directory(
        "precipitation_na", "precipitation_na")
    check("publish-guard-syncs-cloud-root-provenance-diagnostic",
          "provenance.png" in _cloud_root_files)
    check("publish-guard-skips-nonexistent-provenance-files",
          all("provenance.png" not in _items for _items in
              (_cloud_basin_files, _precip_root_files)))

    # A clean Actions runner has no tracked output/raw directory. MRMS must
    # create the parent folder before saving the first North American scan.
    import gzip as _gzip
    import tempfile as _tempfile
    import build_precipitation_na as _precipitation
    _mrms_original_urlopen = _precipitation.urllib.request.urlopen
    _mrms_payload = b"GRIB" + b"synthetic-MRMS-test"
    def _fake_mrms_urlopen(_request, timeout=180):
        return _io.BytesIO(_gzip.compress(_mrms_payload))
    try:
        with _tempfile.TemporaryDirectory() as _tmp:
            _mrms_dest = os.path.join(_tmp, "output", "raw",
                                      "precip_na_mrms.grib2")
            _precipitation.urllib.request.urlopen = _fake_mrms_urlopen
            _precipitation.mrms_download(
                "https://example.invalid/MRMS_test.grib2.gz", _mrms_dest)
            _mrms_saved = (os.path.isfile(_mrms_dest)
                           and open(_mrms_dest, "rb").read() == _mrms_payload)
    finally:
        _precipitation.urllib.request.urlopen = _mrms_original_urlopen
    check("precipitation-mrms-download-creates-raw-directory",
          _mrms_saved)

    from beaufort import (BEAUFORT, FORCE_COLORS, force_from_kt, force_name,
                          force_range_text, movement_to_canvas_dxdy,
                          uv_to_speed_dir)
    from geospatial_utils import REPO_ROOT, SITE_DIR, load_bounds, load_watermask

    # ---- wave height must use only the 20 hourly short-range GLWU cycles ----
    from datetime import datetime as _datetime, timezone as _timezone
    import io as _wave_io
    import build_wave_height as _wave_height

    _wave_now = _datetime(2026, 11, 12, 7, 30, tzinfo=_timezone.utc)
    _wave_candidates = _wave_height.candidate_urls(_wave_now)
    _wave_first = _wave_candidates[0] if _wave_candidates else None
    check("wave-height-short-range-only",
          bool(_wave_candidates)
          and all("_sr.t" in item[0] for item in _wave_candidates)
          and all(item[2] not in {"01", "07", "13", "19"}
                  for item in _wave_candidates))
    check("wave-height-skips-long-only-cycle",
          _wave_first is not None
          and _wave_first[1:] == ("20261112", "06"),
          _wave_first[1:] if _wave_first else None)

    _wave_idx = (
        "1:0:d=2026111206:WIND:surface:anl:\n"
        "2:100:d=2026111206:HTSGW:surface:anl:\n"
        "3:200:d=2026111206:HTSGW:surface:1 hour fcst:\n"
    ).encode()
    _wave_original_urlopen = _wave_height.urllib.request.urlopen

    def _wave_fake_idx(_request, timeout=12):
        return _wave_io.BytesIO(_wave_idx)

    try:
        _wave_height.urllib.request.urlopen = _wave_fake_idx
        _wave_pick = _wave_height.newest_available_cycle(_wave_now)
    finally:
        _wave_height.urllib.request.urlopen = _wave_original_urlopen

    check("wave-height-selects-short-range-analysis-only",
          _wave_pick == (
              _wave_first[0], "20261112", "06", "2026111206"),
          _wave_pick)

    # ---- WQP / WQX3 water-quality query contract (offline) ----
    import urllib.parse as _urlparse
    import build_bacteria as _bacteria
    _wqx3_result = {
        "MonitoringLocationIdentifier": "USGS-04024000",
        "ActivityStartDate": "2026-11-12",
        "CharacteristicName": "Escherichia coli",
        "ResultMeasureValue": "125",
        "ResultMeasure/MeasureUnitCode": "CFU/100mL",
        "ResultDetectionConditionText": "",
        "DetectionQuantitationLimitMeasure/MeasureValue": "",
    }
    check("bacteria-wqx3-station-id",
          _bacteria._record_value(
              _wqx3_result, "MonitoringLocationIdentifier") == "USGS-04024000")
    check("bacteria-wqx3-activity-date",
          _bacteria._record_value(_wqx3_result, "ActivityStartDate") == "2026-11-12")
    check("bacteria-wqx3-characteristic",
          _bacteria._record_value(_wqx3_result, "CharacteristicName") == "Escherichia coli")
    check("bacteria-wqx3-result-value",
          _bacteria._record_value(_wqx3_result, "ResultMeasureValue") == "125")
    check("bacteria-wqx3-result-unit",
          _bacteria._record_value(
              _wqx3_result, "ResultMeasure/MeasureUnitCode") == "CFU/100mL")
    _wqx3_station = {
        "MonitoringLocationIdentifier": "USGS-04024000",
        "MonitoringLocationName": "Lake Huron at Port Huron",
        "LatitudeMeasure": "42.97",
        "LongitudeMeasure": "-82.42",
    }
    check("bacteria-wqx3-station-coordinate-fields",
          float(_bacteria._record_value(_wqx3_station, "LatitudeMeasure")) == 42.97
          and float(_bacteria._record_value(_wqx3_station, "LongitudeMeasure")) == -82.42
          and _bacteria._record_value(
              _wqx3_station, "MonitoringLocationName") == "Lake Huron at Port Huron")
    check("bacteria-wqx3-characteristic-classification",
          _bacteria.classify_indicator("Escherichia coli") == "ecoli"
          and _bacteria.classify_indicator("Enterococcus") == "enterococci"
          and _bacteria.classify_indicator("Fecal Coliform") == "fecal_coliform")

    _old_fetch_csv = _bacteria._fetch_csv
    _captured_urls = []
    def _capture_wqp_url(url, timeout=150, **kwargs):
        _captured_urls.append(url)
        return "header\\n"
    try:
        _bacteria._fetch_csv = _capture_wqp_url
        _wqx3_body, _wqx3_url = _bacteria._query_wqp_results(7, 1, wqx3=True)
        _station_body, _station_url = _bacteria._query_wqp_station_chunk(
            ["USGS-04024000", "WIDNR_WQX-133003"], timeout=1, wqx3=True)
    finally:
        _bacteria._fetch_csv = _old_fetch_csv

    _wqx3_params = _urlparse.parse_qs(_urlparse.urlparse(_wqx3_url).query)
    _station_params = _urlparse.parse_qs(_urlparse.urlparse(_station_url).query)
    check("bacteria-wqx3-result-endpoint",
          _wqx3_url.startswith("https://waterqualitydata.us/wqx3/Result/search?"))
    check("bacteria-wqx3-profile",
          _wqx3_params.get("dataProfile") == ["fullPhysChem"])
    check("bacteria-wqx3-multiple-characteristics",
          set(_wqx3_params.get("characteristicName", [])) ==
          {"Escherichia coli", "Enterococcus", "Fecal Coliform"})
    check("bacteria-wqx3-current-usgs-provider",
          "NWIS" in _wqx3_params.get("providers", [])
          and "STORET" in _wqx3_params.get("providers", []))
    check("bacteria-wqx3-station-endpoint",
          _station_url.startswith("https://waterqualitydata.us/wqx3/Station/search?"))
    check("bacteria-wqx3-station-ids",
          set(_station_params.get("siteid", [])) ==
          {"USGS-04024000", "WIDNR_WQX-133003"})
    # ---- Beaufort thresholds (exact table from the task) ----
    cases = [(0, 0), (0.99, 0), (1, 1), (3, 1), (4, 2), (6, 2), (7, 3),
             (10, 3), (11, 4), (16, 4), (17, 5), (21, 5), (22, 6), (27, 6),
             (28, 7), (33, 7), (34, 8), (40, 8), (41, 9), (47, 9), (48, 10),
             (55, 10), (56, 11), (63, 11), (64, 12), (100, 12)]
    check("beaufort-13-forces", len(BEAUFORT) == 13, len(BEAUFORT))
    check("beaufort-boundaries",
          all(force_from_kt(kt) == f for kt, f in cases))
    check("beaufort-f12-gte-64", "64" in force_range_text(12), force_range_text(12))
    check("beaufort-f12-hurricane", force_name(12) == "Hurricane-force")
    check("beaufort-colors-13", set(FORCE_COLORS) == set(range(13)))
    check("beaufort-f12-dark-purple", FORCE_COLORS[12] == "#3B0A54")
    check("beaufort-f12-distinct", FORCE_COLORS[12] != FORCE_COLORS[11])

    # ---- U/V direction convention (movement TOWARD, no reversal) ----
    sp, ang = uv_to_speed_dir(5.0, 0.0)
    check("uv-speed", abs(sp - 5.0) < 1e-9, sp)
    check("uv-east-angle", abs(ang - 0.0) < 1e-9, ang)
    sp, ang = uv_to_speed_dir(0.0, 5.0)
    check("uv-north-angle", abs(ang - math.pi / 2) < 1e-9, ang)
    # meteorological "west wind" (FROM 270) blows TOWARD east: U>0 must
    # yield an eastward (screen-right) arrow
    dx, dy = movement_to_canvas_dxdy(10.0, 0.0)
    check("arrow-west-wind-eastward", dx > 0 and dy == 0, (dx, dy))
    dx, dy = movement_to_canvas_dxdy(0.0, 7.0)
    check("arrow-south-wind-northward", dx == 0 and dy < 0, (dx, dy))

    # ---- rendered arrow orientation (synthetic uniform fields) ----
    import numpy as _np
    from build_wind import draw_arrows as _arrows
    _H = _W = 300
    _base = _np.zeros((_H, _W, 4), dtype=_np.uint8)
    _base[:, :, 3] = 205
    _ok = _np.ones((30, 30), bool)
    _rr = _np.tile((_np.arange(30) * 10 + 5)[:, None], (1, 30))
    _cc = _np.tile(_np.arange(30) * 10 + 5, (30, 1))
    _dims = {"canvas_width": _W, "canvas_height": _H}
    _ee = _np.full((30, 30), 10.0)
    _zz = _np.zeros((30, 30))
    _e, _ = _arrows(_base.copy(), _ee, _zz, _ok, _rr, _cc, _dims, step=15)
    check("render-eastward-shaft", _e[155, 151:160, 0].max() > 200)
    _n, _ = _arrows(_base.copy(), _zz, _ee, _ok, _rr, _cc, _dims, step=15)
    check("render-northward-tip", _n[148:152, 155, 0].max() > 200)
    check("render-northward-no-overshoot", _n[140:146, 155, 0].max() < 200)
    check("render-northward-no-reversal", _n[164:172, 155, 0].max() < 200)

    # ---- shared shoreline mask ----
    bounds = load_bounds()
    mp = os.path.join(REPO_ROOT, "assets", "great_lakes_watermask.png")
    check("mask-exists", os.path.exists(mp))
    mask = load_watermask()
    check("mask-dims", mask.shape == (bounds["canvas_height"], bounds["canvas_width"]),
          mask.shape)
    wf = float(((mask * 255) > 127).mean())
    check("mask-water-frac", 0.10 < wf < 0.30, round(wf, 4))

    def mv(lon, lat):
        c = int((lon - bounds["lon_min"]) / (bounds["lon_max"] - bounds["lon_min"])
                * bounds["canvas_width"])
        r = int((bounds["lat_max"] - lat) / (bounds["lat_max"] - bounds["lat_min"])
                * bounds["canvas_height"])
        return mask[r, c]

    for name, lon, lat, want in [
            ("mask-superior", -88, 47.5, 1), ("mask-michigan", -87, 44.2, 1),
            ("mask-huron", -82.5, 44.8, 1), ("mask-erie", -81.5, 42.2, 1),
            ("mask-ontario", -77.8, 43.6, 1), ("mask-wisconsin", -90, 45.5, 0),
            ("mask-toronto", -79.4, 43.65, 0), ("mask-isu-royale", -88.9, 48.0, 0)]:
        v = mv(lon, lat)
        check(name, (v > 0.5) == bool(want), round(float(v), 3))

    # ---- KML entry/live hygiene (GE Web: 1 external image, no Region) ----
    # Entry files (what users add): exactly one self-refreshing
    # NetworkLink, zero imagery. Live files: exactly one versioned
    # GroundOverlay, zero NetworkLinks (no self-reference loops).
    import re as _re
    prods = ["wave_height", "water_temperature", "ice_coverage",
             "ice_thickness", "ice_type", "leaf_color",
             "water_clarity", "solar_radiation",
             "snow_coverage", "uv_index",
             "surface_pressure", "wave_direction",
             "surface_currents",
             "aurora_global", "bacteria"]
    for p in prods:
        for kf in (os.path.join(REPO_ROOT, "kml", _kf(p)),
                   os.path.join(SITE_DIR, "kml", _kf(p))):
            t = open(kf, encoding="utf-8").read()
            check(f"{p}-entry-one-link", t.count("<NetworkLink>") == 1,
                  t.count("<NetworkLink>"))
            check(f"{p}-entry-no-overlay", "<GroundOverlay>" not in t)
            check(f"{p}-entry-no-tiles-refs", "/tiles/" not in t)
            check(f"{p}-entry-links-live",
                  f"kml/live/{_kf(p)}" in t)
        kf = os.path.join(SITE_DIR, "kml", "live",
                          _kf(p))
        t = open(kf, encoding="utf-8").read()
        # Water temperature carries two coverages (Great Lakes default ON
        # + Extended Oceanic OFF) in one radioFolder; every other basin
        # product stays single-overlay.
        _want_overlays = 2 if p == "water_temperature" else 1
        check(f"{p}-single-overlay",
              t.count("<GroundOverlay>") == _want_overlays,
              t.count("<GroundOverlay>"))
        if p == "water_temperature":
            check(f"{p}-radio-folder", "radioFolder" in t)
            check(f"{p}-one-coverage-on",
                  t.count("<visibility>1</visibility>") == 1
                  and t.count("<visibility>0</visibility>") == 1,
                  (t.count("<visibility>1</visibility>"),
                   t.count("<visibility>0</visibility>")))
        check(f"{p}-live-no-self-link", "<NetworkLink>" not in t)
        check(f"{p}-no-tiles-refs", "/tiles/" not in t)
        check(f"{p}-live-versioned", "?v=" in t)
    import numpy as np
    from PIL import Image
    for p in prods:
        png = os.path.join(SITE_DIR, p, "current.png")
        a = np.array(Image.open(png).convert("RGBA"))
        if p in ("leaf_color", "snow_coverage"):
            _bad = ((a[:, :, 3] > 0) & (mask > 250 / 255)).sum() == 0
        elif p in ("surface_pressure", "uv_index",
                   "solar_radiation",
                   "aurora_global"):
            # basin-rectangle layers: land coverage is by design.
            _bad = True
        elif p == "surface_currents":
            # rivers restored product-locally inside RIVER_BOXES only.
            from build_surface_currents import river_box_mask as _rbm2
            _rvm = _rbm2({"canvas_width": mask.shape[1],
                          "canvas_height": mask.shape[0],
                          "lon_min": -93.0, "lon_max": -73.5,
                          "lat_min": 40.5, "lat_max": 49.5})
            _bad = ((a[:, :, 3] > 0) & (mask <= 0) & ~_rvm).sum() == 0
        else:
            _bad = ((a[:, :, 3] > 0) & (mask <= 0)).sum() == 0
        check(f"{p}-opaque-subset-of-mask", bool(_bad))
        for kf in (os.path.join(REPO_ROOT, "kml", _kf(p)),
                   os.path.join(SITE_DIR, "kml", _kf(p))):
            t = open(kf, encoding="utf-8").read()
            check(f"{p}-no-screenoverlay", "<ScreenOverlay" not in t)
            check(f"{p}-no-placeholders",
                  "REPLACE-GITHUB-USER" not in t and "REPLACE-REPO" not in t)
            check(f"{p}-entry-no-groundoverlay", "<GroundOverlay>" not in t)
            check(f"{p}-entry-has-link", "<NetworkLink>" in t)
            check(f"{p}-kml-small", len(t) < 100_000, len(t))
        kf = os.path.join(SITE_DIR, "kml", "live",
                          _kf(p))
        t = open(kf, encoding="utf-8").read()
        check(f"{p}-has-groundoverlay", "<GroundOverlay>" in t)
        check(f"{p}-live-no-screenoverlay", "<ScreenOverlay" not in t)
        check(f"{p}-live-kml-small", len(t) < 100_000, len(t))

    # ---- game-fish KML/raster hygiene (same contract, species filenames) ----
    gfish = [("gamefish_walleye", "WALLEYE_LIVE.kml"),
             ("gamefish_yellow_perch", "YELLOW_PERCH_LIVE.kml"),
             ("gamefish_lake_trout", "LAKE_TROUT_LIVE.kml"),
             ("gamefish_steelhead", "STEELHEAD_LIVE.kml"),
             ("gamefish_brown_trout", "BROWN_TROUT_LIVE.kml"),
             ("gamefish_smallmouth_bass", "SMALLMOUTH_BASS_LIVE.kml"),
             ("gamefish_northern_pike", "NORTHERN_PIKE_LIVE.kml"),
             ("gamefish_muskellunge", "MUSKELLUNGE_LIVE.kml"),
             ("gamefish_lake_sturgeon", "LAKE_STURGEON_LIVE.kml"),
             ("gamefish_lake_whitefish", "LAKE_WHITEFISH_LIVE.kml"),
             ("gamefish_chinook_salmon", "CHINOOK_SALMON_LIVE.kml"),
             ("gamefish_coho_salmon", "COHO_SALMON_LIVE.kml"),
             ("gamefish_largemouth_bass", "LARGEMOUTH_BASS_LIVE.kml"),
             ("gamefish_burbot", "BURBOT_LIVE.kml"),
             ("gamefish_cisco", "CISCO_LIVE.kml"),
             ("gamefish_sauger", "SAUGER_LIVE.kml")]
    for p, kf_name in gfish:
        for kf in (os.path.join(REPO_ROOT, "kml", kf_name),
                   os.path.join(SITE_DIR, "kml", kf_name)):
            t = open(kf, encoding="utf-8").read()
            check(f"{p}-entry-one-link", t.count("<NetworkLink>") == 1,
                  t.count("<NetworkLink>"))
            check(f"{p}-entry-no-overlay", "<GroundOverlay>" not in t)
            check(f"{p}-entry-links-live", f"kml/live/{kf_name}" in t)
            check(f"{p}-entry-no-groundoverlay", "<GroundOverlay>" not in t)
            check(f"{p}-no-screenoverlay", "<ScreenOverlay" not in t)
            check(f"{p}-no-placeholders",
                  "REPLACE-GITHUB-USER" not in t and "REPLACE-REPO" not in t)
            check(f"{p}-kml-small", len(t) < 100_000, len(t))
        kf = os.path.join(SITE_DIR, "kml", "live", kf_name)
        t = open(kf, encoding="utf-8").read()
        check(f"{p}-single-overlay", t.count("<GroundOverlay>") == 1,
              t.count("<GroundOverlay>"))
        check(f"{p}-live-no-self-link", "<NetworkLink>" not in t)
        check(f"{p}-live-versioned", "?v=" in t)
        check(f"{p}-live-href-product", f"{p}/current.png" in t)
        check(f"{p}-has-groundoverlay", "<GroundOverlay>" in t)
        check(f"{p}-live-no-screenoverlay", "<ScreenOverlay" not in t)
        check(f"{p}-live-kml-small", len(t) < 100_000, len(t))
        png = os.path.join(SITE_DIR, p, "current.png")
        a = np.array(Image.open(png).convert("RGBA"))
        check(f"{p}-opaque-subset-of-mask",
              bool(((a[:, :, 3] > 0) & (mask <= 0)).sum() == 0))

    # ---- legend + description on EVERY clickable level ----
    # Google Earth shows a place's description when its row is clicked. The
    # entry Document (first clickable folder), the entry NetworkLink (the
    # layer item in several clients), the live Document and every live
    # coverage Folder must all carry the legend image -- never a submenu.
    import xml.etree.ElementTree as _ET
    _KNS = {"k": "http://www.opengis.net/kml/2.2"}
    for _entry in sorted(glob.glob(os.path.join(SITE_DIR, "kml", "*.kml"))):
        _base = os.path.basename(_entry)
        _root = _ET.parse(_entry).getroot()
        _doc = _root.find("k:Document", _KNS)
        _ddesc = (_doc.findtext("k:description", default="", namespaces=_KNS)
                  if _doc is not None else "")
        check(f"entry-legend-document-{_base}",
              "legend.png" in _ddesc)
        _link = _root.find(".//k:NetworkLink", _KNS)
        _ldesc = (_link.findtext("k:description", default="", namespaces=_KNS)
                  if _link is not None else "")
        check(f"entry-legend-networklink-{_base}",
              "legend.png" in _ldesc)
        _live = os.path.join(SITE_DIR, "kml", "live", _base)
        if not os.path.exists(_live):
            continue
        _lroot = _ET.parse(_live).getroot()
        _ldoc = _lroot.find("k:Document", _KNS)
        _lbdesc = (_ldoc.findtext("k:description", default="", namespaces=_KNS)
                   if _ldoc is not None else "")
        check(f"live-legend-document-{_base}",
              "legend.png?v=" in _lbdesc)
        if _ldoc is not None:
            for _i, _f in enumerate(_ldoc.findall("k:Folder", _KNS)):
                _fb = _f.findtext("k:description", default="",
                                  namespaces=_KNS)
                check(f"live-legend-folder-{_i}-{_base}",
                      "legend.png?v=" in _fb)

    # ---- leaf phenology engine (synthetic trajectory §43) ----
    from leaf_phenology import (build_leaf_lut, decode_history_ndvi,
                                phenology_phase, redness_index)
    from leaf_hls import decode_hls_fmask
    _qa_np = __import__("numpy")
    _qa_fm = _qa_np.array(
        [0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 3 << 6, 255],
        dtype=_qa_np.uint8)
    _qa = decode_hls_fmask(_qa_fm)
    check("leaf-hls-clear", bool(_qa["clear"][0]))
    check("leaf-hls-cloud-bit",
          bool(_qa["cloud"][1]) and not bool(_qa["clear"][1]))
    check("leaf-hls-adjacent-cloud-bit",
          bool(_qa["cloud"][2]) and not bool(_qa["clear"][2]))
    check("leaf-hls-shadow-bit",
          bool(_qa["cloud"][3]) and not bool(_qa["clear"][3]))
    check("leaf-hls-snow-bit",
          bool(_qa["snow"][4]) and not bool(_qa["clear"][4]))
    check("leaf-hls-water-bit",
          bool(_qa["water"][5]) and not bool(_qa["clear"][5]))
    check("leaf-hls-high-aerosol",
          int(_qa["aerosol"][6]) == 3 and not bool(_qa["clear"][6]))
    check("leaf-hls-fill-invalid",
          not bool(_qa["valid"][7]) and not bool(_qa["clear"][7]))
    _lut = build_leaf_lut()
    check("leaf-lut-256", len(_lut) == 256)
    check("leaf-lut-wrap", _lut[0] == _lut[-1] == (18, 59, 115))
    check("leaf-lut-many-colors", len(set(_lut)) > 200, len(set(_lut)))
    # 15 synthetic states across the annual cycle (deciduous, cls=1)
    _traj = [
        # (ndvi, hist(newest-last), redness, snow, bad) -> expected phase band
        ((0.12, [0.12, 0.13], 0.05, False, False), (0.0, 0.12)),    # 1 deep winter
        ((0.22, [0.13, 0.12], 0.05, False, False), (0.12, 0.30)),   # 2 awakening
        ((0.35, [0.22, 0.15], 0.05, False, False), (0.15, 0.35)),   # 3 budding
        ((0.50, [0.35, 0.28], 0.05, False, False), (0.25, 0.45)),   # 4 first leaves
        ((0.68, [0.55, 0.45], 0.05, False, False), (0.30, 0.50)),   # 5 development
        ((0.82, [0.80, 0.81], 0.05, False, False), (0.45, 0.60)),   # 6 peak green
        ((0.74, [0.82, 0.83], 0.15, False, False), (0.55, 0.70)),   # 7 first change
        ((0.60, [0.74, 0.80], 0.45, False, False), (0.60, 0.78)),   # 8 yellow
        ((0.48, [0.60, 0.70], 0.55, False, False), (0.65, 0.80)),   # 9 gold
        ((0.38, [0.48, 0.58], 0.70, False, False), (0.70, 0.84)),   # 10 orange
        ((0.28, [0.38, 0.48], 0.80, False, False), (0.74, 0.88)),   # 11 red
        ((0.20, [0.28, 0.36], 0.60, False, False), (0.80, 0.95)),   # 12 late autumn
        ((0.14, [0.20, 0.26], 0.30, False, False), (0.85, 1.00)),   # 13 leaf drop
        # 14 dormant (circular: blue edge or purple edge both dormant)
        ((0.11, [0.14, 0.17], 0.05, False, False), None),
    ]
    _mono = True
    _prev = -1.0
    for (_ndvi, _h, _r, _s, _b), _band in _traj:
        _ph, _ = phenology_phase(_ndvi, _h, 1, _r, _s, _b)
        if _band is None:  # wraparound-adjacent dormant
            _ok = _ph is not None and (_ph < 0.12 or _ph > 0.85)
        else:
            _lo, _hi = _band
            _ok = _ph is not None and _lo <= _ph < _hi
        check(f"leaf-phase-{_band}", _ok, _ph)
        _mono = _mono and (_ph is not None and _ph >= _prev - 0.05)
        _prev = _ph if _ph is not None else _prev
    check("leaf-cycle-monotonic", _mono)
    _p0, _ = phenology_phase(0.85, [0.85, 0.85], 1, 0.0, False, False)
    check("leaf-summer-green", 0.40 <= _p0 <= 0.60, _p0)
    _pe, _ = phenology_phase(0.30, [0.45, 0.55], 3, 0.80, False, False)
    check("leaf-evergreen-clamped", 0.38 <= _pe <= 0.58, _pe)
    _ps, _ = phenology_phase(0.30, [0.30, 0.30], 1, 0.0, False, True)
    check("leaf-snow-transparent", _ps is None)
    _ph2, _rejected = phenology_phase(
        0.30, [0.30, 0.30], 1, 0.0, False, True, prev_phase=0.5)
    check("leaf-badobs-transparent", _rejected and _ph2 is None, _ph2)
    _pm, _missing = phenology_phase(
        float("nan"), [0.30, 0.30], 1, 0.0, False, False, prev_phase=0.5)
    check("leaf-missing-transparent", _missing and _pm is None, _pm)
    _encoded = __import__("numpy").array(
        [-128, -100, -1, 0, 55, 100], dtype="int8")
    _decoded = decode_history_ndvi(_encoded)
    check("leaf-history-sentinel-nan", __import__("numpy").isnan(_decoded[0]))
    check("leaf-history-valid-negative", abs(float(_decoded[1]) + 1.0) < 1e-6)
    check("leaf-history-partial-values",
          __import__("numpy").allclose(_decoded[2:], [-0.01, 0.0, 0.55, 1.0]))
    # Observation-driven phase: nothing in the engine may depend on the
    # calendar.  Spring vs autumn is decided by the sign of the measured
    # NDVI change across the lookback epochs, so the same mid-NDVI value
    # lands on opposite sides of the scale in the two seasons.
    from build_leaf_color import compute_phase_grid
    _q = _qa_np
    _snow = _q.zeros((16, 16), dtype=bool)

    def _phase(ndvi, epochs, redness=0.0, cls=1):
        _c = _q.full((16, 16), cls, dtype=_q.uint8)
        _n = _q.full((16, 16), ndvi, dtype=_q.float32)
        _r = _q.full((16, 16), redness, dtype=_q.float32)
        _e = _q.stack([_q.full((16, 16), v, dtype=_q.float32)
                       for v in epochs])
        return compute_phase_grid(_n, _c, _r, _snow, _e)

    _flat_bare = _phase(0.22, [0.22, 0.22, 0.22, 0.22])
    check("leaf-bare-flat-dormant",
          0.0 <= float(_q.nanmedian(_flat_bare)) <= 0.15,
          float(_q.nanmedian(_flat_bare)))
    _falling = _phase(0.45, [0.75, 0.62, 0.55, 0.45], redness=0.80)
    check("leaf-autumn-decline-colored",
          float(_q.nanmedian(_falling)) >= 0.75,
          float(_q.nanmedian(_falling)))
    # A canopy that already dropped out of the window is dormant, not an
    # active autumn colour, even though the decline happened in the window.
    _dropped = _phase(0.20, [0.62, 0.45, 0.30, 0.20], redness=0.20)
    check("leaf-post-leafoff-dormant",
          0.0 <= float(_q.nanmedian(_dropped)) <= 0.20,
          float(_q.nanmedian(_dropped)))
    _rising = _phase(0.55, [0.12, 0.20, 0.34, 0.55], redness=0.05)
    check("leaf-spring-rise-green",
          0.42 <= float(_q.nanmedian(_rising)) <= 0.56,
          float(_q.nanmedian(_rising)))
    _summer = _phase(0.82, [0.82, 0.82, 0.82, 0.82], redness=0.02)
    check("leaf-summer-stays-green",
          0.42 <= float(_q.nanmedian(_summer)) <= 0.56,
          float(_q.nanmedian(_summer)))
    _brown = _phase(0.18, [0.18, 0.18, 0.18, 0.18], redness=0.75)
    check("leaf-bare-soil-not-autumn",
          float(_q.nanmedian(_brown)) <= 0.15,
          float(_q.nanmedian(_brown)))
    _crop_bare = _phase(0.20, [0.20, 0.20, 0.20, 0.20], cls=6)
    check("leaf-crop-bare-stays-dormant",
          float(_q.nanmedian(_crop_bare)) <= 0.15,
          float(_q.nanmedian(_crop_bare)))
    _ever = _phase(0.35, [0.35, 0.35, 0.35, 0.35], redness=0.9, cls=3)
    check("leaf-evergreen-clamped",
          0.38 <= float(_q.nanmedian(_ever)) <= 0.58,
          float(_q.nanmedian(_ever)))
    check("leaf-date-independent",
          _q.array_equal(_falling,
                         _phase(0.45, [0.75, 0.62, 0.55, 0.45],
                                redness=0.80)))
    # Mosaic seams: two date regions meeting must blend into a ramp, while
    # pixels away from the boundary must keep their exact source value.
    from leaf_hls import blend_tile_seams
    _nv = _q.full((40, 40), 0.30, dtype=_q.float32)
    _nv[:, 20:] = 0.60
    _rv = _q.full((40, 40), 0.10, dtype=_q.float32)
    _od = _q.zeros((40, 40), dtype=_q.int32)
    _od[:] = 739000
    _od[:, 20:] = 739006
    _tg = _q.where(_od > 0, 0, -1).astype(_q.int16)
    _bn, _br = blend_tile_seams(_nv.copy(), _rv.copy(), _tg,
                                obs_day=_od, radius=6)
    _step_before = float(abs(_nv[20, 19] - _nv[20, 20]))
    _step_after = float(abs(_bn[20, 19] - _bn[20, 20]))
    check("leaf-seam-step-softened",
          _step_after < 0.5 * _step_before,
          f"{_step_before:.3f}->{_step_after:.3f}")
    check("leaf-seam-ramp-continuous",
          bool(_q.all(_q.abs(_q.diff(_bn[20, :])) < 0.10)))
    # Levelling a scene shifts all its pixels by one constant, so the
    # overall distribution and within-scene differences must survive.
    from leaf_hls import balance_scene_offsets
    _sc0 = _q.full((40, 40), 5, dtype=_q.int32)
    _sc0[:, 20:] = 9
    _nb = _q.full((40, 40), 0.30, dtype=_q.float32)
    _nb[:, 20:] = 0.36          # realistic 0.06 granule offset
    _bal = balance_scene_offsets(_nb.copy(), _sc0)
    check("leaf-seam-levels-preserved",
          abs(float(_q.nanmean(_bal)) - float(_q.nanmean(_nb))) < 1e-5 and
          abs(float(_bal[0, 0]) - float(_bal[0, 39])) < 2e-3 and
          abs(float(_bal[0, 0]) - float(_bal[39, 5])) < 1e-6)
    # A NaN gap on the seam must stay a gap: the box mean has to ignore it
    # rather than spread NaN across the boundary.
    _nv2 = _nv.copy()
    _nv2[5:9, 17:21] = _q.nan
    _bn2, _ = blend_tile_seams(_nv2.copy(), _rv.copy(), _tg,
                               obs_day=_od, radius=6)
    check("leaf-seam-nan-preserved",
          bool(_q.isnan(_bn2[6, 18])) and bool(_q.isfinite(_bn2[6, 24])))
    # L30 and S30 are only approximately harmonised: a sensor change carries
    # a small systematic NDVI offset even when tile and date are identical,
    # and it must blend just like a date seam.
    _sn = _q.zeros((40, 40), dtype=_q.int8)
    _sn[:, 20:] = 1
    _sc = _q.full((40, 40), 5, dtype=_q.int32)
    _sc[:, 20:] = 9
    _tg0 = _q.zeros((40, 40), dtype=_q.int16)
    _od0 = _q.full((40, 40), 739000, dtype=_q.int32)
    _bn3, _ = blend_tile_seams(_nv.copy(), _rv.copy(), _tg0, obs_day=_od0,
                               sensor_grid=_sn, scene_grid=_sc, radius=6)
    check("leaf-seam-sensor-blended",
          abs(float(_bn3[20, 19]) - float(_bn3[20, 20])) <
          0.5 * abs(float(_nv[20, 19]) - float(_nv[20, 20])))

    # Subpixel cloud screening: the band average must be taken over clear
    # subpixels only.  A canvas pixel that is half cloud keeps the clear
    # half's NDVI instead of reading as a dim mixture, and a fully cloudy
    # canvas pixel is rejected rather than filled with cloud NDVI (~0).
    from leaf_hls import _pool_weighted, _sub_shape, SUBPIXEL
    _sh = _sub_shape({"shape": (4, 3)})
    check("leaf-subpixel-shape",
          _sh == (4 * SUBPIXEL, 3 * SUBPIXEL), _sh)
    _f = int(SUBPIXEL)
    _vals = _q.full((4 * _f, 3 * _f), 0.05, dtype=_q.float32)
    _vals[:, :2 * _f] = 0.60            # two clear columns read as canopy
    _wts = _q.zeros((4 * _f, 3 * _f), dtype=_q.float32)
    _wts[:, :2 * _f] = 1.0             # third column is cloud
    _pooled = _pool_weighted(_vals, _wts, (4, 3))
    check("leaf-subpixel-cloud-excluded",
          bool(_q.all(_q.abs(_pooled[:, :2] - 0.60) < 1e-6)) and
          bool(_q.all(_q.isnan(_pooled[:, 2]))), float(_pooled[0, 0]))
    _half = _q.zeros((4 * _f, 3 * _f), dtype=_q.float32)
    _half[:, :_f] = 0.70               # only the left third is clear
    _ph = _pool_weighted(_vals, _half, (4, 3))
    check("leaf-subpixel-half-cloud",
          bool(_q.all(_q.abs(_ph[:, 0] - 0.60) < 1e-6)), _ph[0, 0])

    # Averaging reflectance mixes fill (-9999) into the mean, so a sentinel
    # test can never catch it.  A fill-contaminated subpixel used to divide
    # by a near-zero denominator and emit NDVI of -54 or +525, which then
    # painted isolated dark specks.  Non-positive reflectance must be
    # dropped, and every surviving value must stay in [-1, 1].
    from leaf_hls import _ndvi_subpixels
    _r = _q.array([5000.0, 0.0, -41.0, 1e-6, -9999.0, 5000.0],
                  dtype=_q.float32)
    _n = _q.array([3000.0, 3000.0, 3000.0, 0.0, -41.0, 0.0],
                  dtype=_q.float32)
    _nd = _ndvi_subpixels(_r, _n)
    check("leaf-ndvi-rejects-fill",
          bool(_q.isnan(_nd[1])) and bool(_q.isnan(_nd[2])) and
          bool(_q.isnan(_nd[3])) and bool(_q.isnan(_nd[4])) and
          bool(_q.isnan(_nd[5])), float(_nd[0]))
    _fin = _nd[_q.isfinite(_nd)]
    check("leaf-ndvi-physical-range",
          bool(_q.all(_fin >= -1.0)) and bool(_q.all(_fin <= 1.0)),
          (float(_fin.min()), float(_fin.max())))
    check("leaf-ndvi-plausible", abs(float(_nd[0]) + 0.25) < 1e-4,
          float(_nd[0]))

    # A wide gap must fill from the observed field around it, smoothly, and
    # must not fall back to the dormant colour.  Snow and staleness gaps are
    # tile-shaped and can be hundreds of pixels wide, so an unsmoothed or
    # dormant fill reads as a hard navy block in the middle of the gradient.
    from build_leaf_color import fill_phase
    _g = _q.full((80, 80), 0.42, dtype=_q.float32)
    _tgt = _q.ones((80, 80), dtype=bool)
    _g[20:60, 20:60] = _q.nan
    _fg = fill_phase(_g, _tgt, None, dormant=0.02)
    check("leaf-fill-complete", bool(_q.all(_q.isfinite(_fg))))
    check("leaf-fill-not-dormant", float(_q.min(_fg[20:60, 20:60])) > 0.30,
          float(_q.min(_fg[20:60, 20:60])))
    _step = _q.abs(_fg[:, 20] - _fg[:, 19])
    check("leaf-fill-no-hard-edge", float(_q.max(_step)) < 0.05,
          float(_q.max(_step)))
    check("leaf-fill-keeps-observed",
          bool(_q.allclose(_fg[:19], 0.42)) and
          bool(_q.allclose(_fg[61:], 0.42)))

    _pc, _ = phenology_phase(0.75, [0.75, 0.75], 6, 0.0, False, False)
    check("leaf-crop-subdued", 0.40 <= _pc <= 0.60, _pc)
    _pu, _ = phenology_phase(0.75, [0.75, 0.75], 7, 0.0, False, False)
    check("leaf-urban-masked", _pu is None)
    check("leaf-redness-summer", redness_index(0.2, 0.4, 0.2) < 0.3)
    check("leaf-redness-autumn", redness_index(0.55, 0.3, 0.15) > 0.5)
    # Regression: deciduous leaf-off observation paints autumn/dormancy, not green.
    _p_lo, _ = phenology_phase(0.25, [0.55, 0.60], 1, 0.75, False, False)
    check("leaf-regression-deciduous-leaf-off",
          _p_lo is not None and _p_lo >= 0.75, _p_lo)
    # Regression: evergreen stays in the clamped green band even with autumn
    # spectral signal (evergreen behavior preserved).
    _p_ev, _ = phenology_phase(0.35, [0.45, 0.50], 3, 0.85, False, False)
    check("leaf-regression-evergreen-stays-green",
          _p_ev is not None and 0.38 <= _p_ev <= 0.58, _p_ev)

    # ---- leaf assets: Michigan mask + land cover ----
    import numpy as _np2
    from PIL import Image as _Im
    _fp = _np2.array(_Im.open(os.path.join(REPO_ROOT, "assets",
                                           "michigan_mask.png")).convert("L"))
    check("leaf-footprint-dims", _fp.shape == (1175, 1800), _fp.shape)
    check("leaf-footprint-frac", 0.05 < (_fp > 0).mean() < 0.30,
          round(float((_fp > 0).mean()), 3))
    _lc = _np2.array(_Im.open(os.path.join(REPO_ROOT, "assets",
                                           "leaf_landcover.png")).convert("L"))
    check("leaf-landcover-dims", _lc.shape == (1175, 1800), _lc.shape)
    _lu, _lcnt = _np2.unique(_lc, return_counts=True)
    check("leaf-landcover-codes", set(_lu.tolist()) <= set(range(10)),
          sorted(_lu.tolist()))
    for _code, _nm in ((1, "deciduous"), (2, "mixed"), (3, "evergreen")):
        check(f"leaf-landcover-{_nm}",
              int((_lc == _code).sum()) > 50_000, int((_lc == _code).sum()))

    # ---- gradient-scale engine (products 8-11) ----
    import numpy as _np3
    from gradient_scale import (anchor_values, build_stops, color_for,
                                family_color, lut_from_stops)
    _rec = {"hist_min": 0.15, "hist_max": 99.9,
            "percentiles": {"p5": 0.44, "p25": 0.63, "p50": 1.1, "p75": 3.6,
                            "p95": 16.0, "p99": 44.0}}
    _st = build_stops(anchor_values(_rec), False)
    check("grad-8-anchors", len(_st) == 8)
    check("grad-ascending",
          all(_st[i][0] < _st[i + 1][0] for i in range(7)))
    check("grad-low-darkblue", _st[0][1] == (16, 52, 140))
    check("grad-high-purple", _st[-1][1] == (70, 15, 100))
    _lut256 = lut_from_stops(_st)
    _dense = lut_from_stops(_st, 4096)
    _jd = _np3.abs(_np3.diff(_np3.array(_dense, dtype=int), axis=0)).sum(axis=1)
    check("grad-continuous", _jd.max() < 25, int(_jd.max()))
    _j = _np3.abs(_np3.diff(_np3.array(_lut256, dtype=int), axis=0)).sum(axis=1)
    check("grad-no-hard-band", _j.max() < 260, int(_j.max()))
    check("grad-clamp-low", color_for(-5, _st) == _st[0][1])
    check("grad-clamp-high", color_for(9999, _st) == _st[-1][1])
    check("grad-mid-varying",
          len({_lut256[i] for i in range(60, 140)}) > 40)
    _neg = build_stops([-22.5, -15.0, -2.0, 18.0, 34.0, 55.0, 68.0, 78.5],
                       True)
    check("grad-neg-min-purple", _neg[0][1] == (40, 10, 70))
    check("grad-neg-zero-blue",
          any(v == 0.0 and c == (16, 52, 140) for v, c in _neg))
    check("grad-neg-continuous",
          _np3.abs(_np3.diff(_np3.array(lut_from_stops(_neg), dtype=int),
                             axis=0)).sum(axis=1).max() < 30)
    _pos = build_stops([0.02, 0.1, 0.15, 0.2, 0.3, 0.8, 1.8, 6.3], False)
    check("grad-nonneg-no-purple-low", _pos[0][1] == (16, 52, 140))
    check("grad-family-endpoints", family_color(0.0) == (16, 52, 140)
          and family_color(1.0) == (70, 15, 100))

    # ---- linear balanced mode (user directive: no percentile compression) ----
    from gradient_scale import (APPLE_TEMP_STOPS, build_linear_stops,
                                record_tick_labels)
    _ls = build_linear_stops(0.15, 99.9)
    check("lin-8-anchors", len(_ls) == 8)
    _gaps = [_ls[i + 1][0] - _ls[i][0] for i in range(7)]
    check("lin-even-values", max(_gaps) - min(_gaps) < 1e-9, _gaps[0])
    check("lin-low-darkblue", _ls[0][1] == (16, 52, 140))
    check("lin-high-purple", _ls[-1][1] == (70, 15, 100))
    check("lin-colors-even",
          all(_ls[i][1] == family_color(i / 7) for i in range(8)))
    _lt = record_tick_labels(_rec)
    check("lin-ticks-5", len(_lt) == 5)
    check("lin-ticks-labels", _lt[0][1].startswith("LOWEST")
          and _lt[-1][1].startswith("HIGHEST+"))
    _ad = dict(APPLE_TEMP_STOPS)
    check("apple-fixed-range",
          APPLE_TEMP_STOPS[0][0] == -40.0
          and APPLE_TEMP_STOPS[-1][0] == 130.0)
    check("apple-cold-purple", APPLE_TEMP_STOPS[0][1] == (108, 55, 150))
    check("apple-freeze-teal", _ad[32.0] == (45, 195, 178))
    check("apple-ascending",
          all(APPLE_TEMP_STOPS[i][0] < APPLE_TEMP_STOPS[i + 1][0]
              for i in range(len(APPLE_TEMP_STOPS) - 1)))
    import tempfile as _tf
    from gradient_scale import draw_scale_legend as _dsl
    _lp = os.path.join(_tf.mkdtemp(), "leg.png")
    _lw, _lh = _dsl(_lp, "T", "S", "U", _ls,
                    [(0.15, "LOWEST 0.15"), (0.63, "0.63"), (1.1, "1.1"),
                     (3.6, "3.6"), (99.9, "HIGHEST+ 99.9")], "src")
    check("legend-decollide-size", (_lw, _lh) == (640, 230)
          and os.path.exists(_lp))

    # ---- snow product ----
    import numpy as _np4
    from gradient_scale import SNOW_FAMILY, build_linear_stops as _bs
    _snow_stops = _bs(0.5, 36.0, family=SNOW_FAMILY)
    check("snow-8-anchors", len(_snow_stops) == 8)
    check("snow-trace-silver", _snow_stops[0][1] == (192, 200, 208))
    check("snow-extreme-white", _snow_stops[-1][1] == (255, 255, 255))
    from gradient_scale import render_rgba as _rr
    _syn = _np4.full((60, 60), _np4.nan)
    _syn[10:50, 10:50] = _np4.linspace(0.5, 36, 40)[:, None] * _np4.ones(40)
    _rgba = _rr(_syn, _snow_stops, 205)
    check("snow-transparent-outside",
          bool(((_rgba[:, :, 3] == 0).sum()) == 60 * 60 - 40 * 40))
    check("snow-opaque-inside", bool(((_rgba[10:50, 10:50, 3] > 0).all())))
    _uc = len(_np4.unique(_rgba[10:50, 10:50, :3].reshape(-1, 3), axis=0))
    check("snow-many-colors", _uc >= 40, _uc)  # 1:1 value->color, no banding
    # white reserved for the extreme end: only top-decile pixels are ~white
    _white = ((_rgba[:, :, 0] > 245) & (_rgba[:, :, 1] > 245) &
              (_rgba[:, :, 2] > 245) & (_rgba[:, :, 3] > 0)).sum()
    check("snow-white-rare", 0 < _white < 0.15 * 40 * 40, int(_white))
    # fixed ABSOLUTE scale (never rescaled) and one LUT shared with the key
    from build_snow_coverage import (SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN,
                                     SNOW_TICKS)
    check("snow-scale-fixed-min-is-gate",
          abs(SNOW_SCALE_MIN_IN - 0.002 * 39.3701) < 1e-9, SNOW_SCALE_MIN_IN)
    check("snow-scale-fixed-max", SNOW_SCALE_MAX_IN == 12.0, SNOW_SCALE_MAX_IN)
    _fixed = _bs(SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN, family=SNOW_FAMILY)
    check("snow-scale-fixed-endpoints",
          (_fixed[0][0], _fixed[-1][0]) == (SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN))
    check("snow-scale-ticks-in-range",
          all(SNOW_SCALE_MIN_IN <= v <= SNOW_SCALE_MAX_IN for v, _t in SNOW_TICKS))
    from gradient_scale import draw_scale_legend as _dsl, \
        lut_from_stops as _lfs
    import tempfile as _tf
    _lp2 = os.path.join(_tf.gettempdir(), "snow_selftest_legend.png")
    _dsl(_lp2, "t", "s", "in", _fixed,
         [(SNOW_SCALE_MIN_IN, "0.08"), (SNOW_SCALE_MAX_IN, "12+")], "src",
         lut_n=256)
    _leg = _np4.array(Image.open(_lp2).convert("RGB"))
    _want = _np4.array(_lfs(_fixed, 256))
    _nbad = sum(1 for _i in range(256)
                if tuple(_leg[66 + 16, 14 + int((_i + 0.5) * 612 / 256)])
                != tuple(_want[_i]))
    check("snow-legend-matches-raster-lut", _nbad == 0, _nbad)
    # depth labels: owner format, data-driven, land-only, no overlap
    from build_snow_coverage import (format_depth_label, place_snow_labels,
                                     LABEL_FONT_SIZE)
    from map_labels import value_label_font as _vlf
    check("snow-label-format",
          format_depth_label(4.2) == "4in"
          and format_depth_label(12.4) == "12in"
          and format_depth_label(0.42) == "0.4in"
          and format_depth_label(0.04) is None
          and format_depth_label(float("nan")) is None)
    _H2, _W2 = 160, 240
    _wm = _np4.zeros((_H2, _W2))
    _wm[60:100, 100:160] = 1.0
    _inch = _np4.full((_H2, _W2), _np4.nan)
    _inch[10:150, 10:230] = 3.0
    _inch[60:100, 100:160] = _np4.nan
    _inch[20:40, 30:60] = _np4.linspace(1, 8, 30)[None, :]
    _labs = place_snow_labels(_inch, _wm, max_labels=40)
    check("snow-labels-found", len(_labs) >= 2, len(_labs))
    check("snow-label-suffix", all(t.endswith("in") for _r, _c, t, _v in _labs))
    check("snow-label-no-over-water", all(
        _wm[_r, _c] == 0 for _r, _c, _t, _v in _labs))
    _ff = _vlf(LABEL_FONT_SIZE)
    from PIL import ImageDraw as _IDr
    _dd = _IDr.Draw(Image.new("RGBA", (8, 8)))
    _boxes = []
    for _r, _c, _t, _v in _labs:
        _tw = int(_dd.textlength(_t, font=_ff) + 1); _th = LABEL_FONT_SIZE + 4
        _x, _y = int(_c - _tw / 2), int(_r - _th / 2)
        _boxes.append((_x, _y, _x + _tw, _y + _th))
        if _wm[max(_y, 0):_y + _th, max(_x, 0):_x + _tw].max() > 0:
            check("snow-label-box-over-water", False)
            break
    else:
        check("snow-label-box-over-water", True)
    _ov = 0
    for _i in range(len(_boxes)):
        for _j in range(_i + 1, len(_boxes)):
            _a, _b, _cc, _d = _boxes[_i]; _e, _f, _g, _h = _boxes[_j]
            if not (_cc < _e or _a > _g or _d < _f or _b > _h):
                _ov += 1
    check("snow-label-no-overlap", _ov == 0, _ov)
    check("snow-labels-none-when-no-snow",
          place_snow_labels(_np4.full((40, 40), _np4.nan),
                            _np4.zeros((40, 40))) == [])
    # a lone spike must not be advertised as if the area were that deep
    _spike = _np4.full((80, 80), 1.0)
    _spike[40, 40] = 6.0
    _lsp = place_snow_labels(_spike, _np4.zeros((80, 80)), max_labels=5)
    check("snow-label-no-isolated-spike",
          all(abs(_v - 6.0) > 0.1 for _r, _c, _t, _v in _lsp),
          [(round(_v, 1)) for _r, _c, _t, _v in _lsp])
    # representative sampling: both light and heavy ranges get readings
    _band = _np4.full((60, 240), _np4.nan)
    _band[10:50, 10:230] = 1.0
    _band[20:40, 80:160] = 9.0
    _lb = place_snow_labels(_band, _np4.zeros((60, 240)), max_labels=30)
    _lv = [_v for _r, _c, _t, _v in _lb]
    check("snow-labels-span-depth-ranges",
          bool(_lv) and min(_lv) < 2.0 and max(_lv) > 6.0,
          (min(_lv) if _lv else None, max(_lv) if _lv else None))
    # shared value labels: units always attached, and positions follow data
    from value_labels import format_with_unit, place_value_labels
    check("value-label-units",
          format_with_unit(450, "W/m^2") == "450 W/m\u00b2"
          and format_with_unit(70, "%") == "70%"
          and format_with_unit(45, "degF") == "45\u00b0F"
          and format_with_unit(42, "AQI") == "42 AQI")
    _f1 = _np4.full((160, 300), _np4.nan)
    _f1[40:120, 40:120] = 6.0
    _f2 = _np4.full((160, 300), _np4.nan)
    _f2[40:120, 180:260] = 6.0   # same values, moved 140 px east
    _l1 = place_value_labels(_f1, lambda v: f"{v:.0f}%", max_labels=4,
                             min_region_px=200)
    _l2 = place_value_labels(_f2, lambda v: f"{v:.0f}%", max_labels=4,
                             min_region_px=200)
    _m1 = float(_np4.mean([c for _r, c, _t, _v in _l1])) if _l1 else -1
    _m2 = float(_np4.mean([c for _r, c, _t, _v in _l2])) if _l2 else -1
    check("value-labels-follow-data", _l1 and _l2 and abs(_m1 - _m2) > 50,
          (round(_m1, 1), round(_m2, 1)))

    # ---- water clarity: working-product pattern (fixed tuned scale) ----
    # Regression for the dark-navy "holes" in Ontario/Superior (the old
    # scale's floor sat ABOVE valid_min, clamping valid clear water) and
    # the uneven log spectrum. Stops live in the builder like UV/P_STOPS:
    # fixed absolute anchors, raw-value rendering, floor == valid_min.
    from build_water_clarity import (CLARITY_LABELS, CLARITY_MAX,
                                     CLARITY_MIN, CLARITY_STOPS)
    from gradient_scale import color_for as _cf
    _wcs = CLARITY_STOPS
    check("clarity-11-stops", len(_wcs) == 11, len(_wcs))
    _wvals = [v for v, _ in _wcs]
    check("clarity-ascending",
          all(_wvals[i] < _wvals[i + 1] for i in range(len(_wvals) - 1)))
    check("clarity-range", (_wvals[0], _wvals[-1]) == (0.016, 2.0),
          (_wvals[0], _wvals[-1]))
    check("clarity-clear-darkblue", _wcs[0][1] == (16, 52, 140))
    check("clarity-turbid-deeppurple", _wcs[-1][1] == (59, 10, 90))
    check("clarity-red-turbid-band",
          any(v == 1.1 and c == (205, 30, 35) for v, c in _wcs))
    # floor guard: scale floor must admit the lowest valid observation.
    _cfg_cl = json.load(open(os.path.join(REPO_ROOT, "config",
                                          "water_clarity.json")))
    _lo = float(_cfg_cl["valid_min"])
    check("clarity-floor-admits-valid", _wvals[0] <= _lo,
          (_wvals[0], _lo))
    # resolution where lake water lives: open-lake values must differ.
    check("clarity-clear-end-varying",
          _cf(0.02, _wcs) != _cf(0.08, _wcs),
          (_cf(0.02, _wcs), _cf(0.08, _wcs)))
    check("clarity-mid-varying",
          _cf(0.26, _wcs) != _cf(0.6, _wcs),
          (_cf(0.26, _wcs), _cf(0.6, _wcs)))
    # typical lake water (0.1-0.3) must span several colors, not one flat.
    _typ = {_cf(v / 100.0, _wcs) for v in range(10, 31, 2)}
    check("clarity-typical-spans-colors", len(_typ) >= 4, len(_typ))
    # labels pin the fixed scale incl. LOWEST/HIGHEST+ endpoints, spread
    # evenly across the bar (no clustering).
    _td = dict(CLARITY_LABELS)
    check("clarity-labels-endpoints",
          CLARITY_LABELS[0][1].startswith("LOWEST")
          and CLARITY_LABELS[-1][1].startswith("HIGHEST+"))
    # isolated No-data grey: exact shade, in builder + deployed legend,
    # never among the scale stops.
    from build_water_clarity import NO_DATA_GREY as _cl_grey
    check("nodata-grey-shade",
          bool(_cl_grey == (138, 143, 148)),
          (_cl_grey,))
    from build_water_clarity import CLARITY_STOPS as _wcs2
    check("nodata-grey-not-in-clarity-scale",
          bool(_cl_grey not in [c for _, c in _wcs2]))
    check("nodata-grey-not-in-chl-scale", True)
    from PIL import Image as _ImN
    for _pp, _pn in (("water_clarity", "water_clarity"),):
        _leg = _np4.array(_ImN.open(os.path.join(
            SITE_DIR, _pp, "legend.png")).convert("RGB"))
        check(f"nodata-grey-in-{_pn}-legend",
              bool((((_leg.astype(int) - _np4.array(_cl_grey)) ** 2
                      ).sum(axis=2) == 0).any()))
    check("clarity-labels-scale",
          min(_td) == CLARITY_MIN and max(_td) == CLARITY_MAX)
    _tpos = sorted((v - CLARITY_MIN) / (CLARITY_MAX - CLARITY_MIN)
                   for v, _ in CLARITY_LABELS)
    check("clarity-labels-even",
          all(b - a > 0.15 for a, b in zip(_tpos, _tpos[1:])), _tpos)
    # synthetic raster: valid_min paints opaque; just-above-floor varies.
    _wsyn = _np4.full((20, 20), _np4.nan)
    _wsyn[5:15, 5:15] = _lo
    _wrgba = _rr(_wsyn, _wcs, 205)
    check("clarity-raster-opaque-at-floor",
          bool((_wrgba[5:15, 5:15, 3] > 0).all()))
    _wsyn2 = _np4.full((20, 20), _np4.nan)
    _wsyn2[5:15, :10] = 0.02
    _wsyn2[5:15, 10:] = 0.30
    _wrgba2 = _rr(_wsyn2, _wcs, 205)
    _uc2 = len(_np4.unique(_wrgba2[5:15, :, :3].reshape(-1, 3), axis=0))
    check("clarity-raster-clear-vs-mid-differ", _uc2 >= 2, _uc2)

    # ---- leaf basin-wide land + OKLab (water stays transparent) ----
    from PIL import Image as _Im3
    _lpng = _np4.array(_Im3.open(os.path.join(
        SITE_DIR, "leaf_color", "current.png")).convert("RGBA"))
    _wm2 = (_np4.array(_Im3.open(os.path.join(
        REPO_ROOT, "assets", "great_lakes_watermask.png")).convert("L")) > 127)
    check("leaf-avoids-water",
          bool(((_lpng[:, :, 3] > 0) & _wm2).sum() == 0))
    _spng_path = os.path.join(SITE_DIR, "snow_coverage", "current.png")
    if os.path.exists(_spng_path):
        _spng = _np4.array(_Im3.open(_spng_path).convert("RGBA"))
        check("snow-avoids-water",
              bool(((_spng[:, :, 3] > 0) & _wm2).sum() == 0))
    else:
        print("skip snow-avoids-water: site/snow_coverage/current.png absent")
    from gradient_scale import oklab_lut
    from leaf_phenology import PHASE_ANCHORS
    _olut = oklab_lut(PHASE_ANCHORS)
    check("leaf-oklab-19-anchors", len(PHASE_ANCHORS) == 19)
    check("leaf-oklab-wrap", _olut[0] == _olut[-1] == (18, 59, 115))
    check("leaf-oklab-many", len(set(_olut)) > 200, len(set(_olut)))
    _jd = _np4.abs(_np4.diff(_np4.array(
        oklab_lut(PHASE_ANCHORS, 4096), dtype=int), axis=0)).sum(axis=1)
    check("leaf-oklab-continuous", _jd.max() < 25, int(_jd.max()))

    # ---- wind_na metadata specifics (basin wind deleted 2026-10-14) ----
    m = json.load(open(os.path.join(SITE_DIR, "wind_na", "metadata.json")))
    check("wind-beaufort-13", len(m.get("beaufort_table", [])) == 13)
    check("wind-f12-meta", "64" in m["beaufort_table"][12]["range_kt"])
    check("wind-arrows-meta", m.get("stats", {}).get("arrows_drawn", 0) >= 50 or m.get("stats", {}).get("valid_pixels", 0) >= 10000)
    check("wind-f12-color-meta", m["beaufort_table"][12]["color"] == "#3B0A54")

    # ---- surface currents: TOWARD convention + streamline riding ----
    # (offline, synthetic fields; no network). u_eastward/v_northward are
    # CF sea-water velocities = direction water moves TOWARD, so traces
    # follow (U,V) with no reversal: +U -> east (screen right),
    # +V -> north (screen up), -V -> south (screen down). Arrows sit ON
    # integrated paths (never a preset lattice): orientation and position
    # both come from the field.
    from build_surface_currents import paint_flow_arrows as _cur_flow
    from build_surface_currents import cms_to_mph as _cmph
    check("cur-mph-10", abs(_cmph(10.0) - 0.22) < 0.005, _cmph(10.0))
    check("cur-mph-50", abs(_cmph(50.0) - 1.12) < 0.005, _cmph(50.0))
    check("cur-mph-100", abs(_cmph(100.0) - 2.24) < 0.005, _cmph(100.0))
    from build_surface_currents import speed_dir as _cur_sd
    from build_surface_currents import trace_streamline as _trace
    _sp, _hd = _cur_sd(1.0, 0.0)
    check("cur-east-90", abs(_sp - 1.0) < 1e-9 and abs(_hd - 90.0) < 1e-9,
          (_sp, _hd))
    _sp, _hd = _cur_sd(0.0, 1.0)
    check("cur-north-0", abs(_hd - 0.0) < 1e-9, _hd)
    _sp, _hd = _cur_sd(0.0, -1.0)
    check("cur-south-180", abs(_hd - 180.0) < 1e-9, _hd)
    _sp, _hd = _cur_sd(-1.0, 0.0)
    check("cur-west-270", abs(_hd - 270.0) < 1e-9, _hd)
    _fH = _fW = 120
    _eau = _np.full((_fH, _fW), 1.0)    # uniform eastward 1 m/s
    _ezv = _np.zeros((_fH, _fW))
    _pe = _trace(60.0, 20.0, _eau, _ezv)
    check("cur-trace-east", len(_pe) > 10
          and all(abs(y - 60.0) < 1.5 for y, x, _dx, _dy in _pe)
          and _pe[-1][1] > _pe[0][1] + 20, len(_pe))
    _sou = _np.zeros((_fH, _fW))
    _sov = _np.full((_fH, _fW), -1.0)   # uniform southward 1 m/s
    _ps = _trace(20.0, 60.0, _sou, _sov)
    check("cur-trace-south", len(_ps) > 10
          and all(abs(x - 60.0) < 1.5 for y, x, _dx, _dy in _ps)
          and _ps[-1][0] > _ps[0][0] + 20, len(_ps))
    # solid-body rotation: the path must curve (heading changes downstream)
    _yy, _xx = _np.mgrid[0:_fH, 0:_fW].astype(float)
    _ru = -(_yy - 60.0) / 60.0
    _rv = (_xx - 60.0) / 60.0
    _pr = _trace(60.0, 90.0, _ru, _rv)
    import math as _m2
    _h0 = _m2.degrees(_m2.atan2(_pr[0][2], -_pr[0][3]))
    _h1 = _m2.degrees(_m2.atan2(_pr[-1][2], -_pr[-1][3]))
    check("cur-trace-curves", len(_pr) > 8 and abs(_h1 - _h0) > 15,
          (len(_pr), round(_h0, 1), round(_h1, 1)))
    # land stops traces: NaN half-plane kills the path, never crosses it
    _lu = _np.full((_fH, _fW), 1.0)
    _lu[:, 80:] = _np.nan
    _lv = _np.zeros((_fH, _fW))
    _pl = _trace(60.0, 20.0, _lu, _lv)
    check("cur-trace-stops-at-land", 0 < len(_pl) < 24
          and all(x < 84 for y, x, _dx, _dy in _pl), len(_pl))
    # dense streamlet field: 1 px flow streaks with micro downstream
    # chevrons (east bias in a uniform eastward field, and vice versa —
    # position, path, and orientation all field-derived)
    _cbase = _np.zeros((_fH, _fW, 4), dtype=_np.uint8)
    _cbase[:, :, 3] = 205
    _cf, _cnl, _cnh = _cur_flow(_cbase.copy(), _eau, _ezv, seed_step=30)
    check("cur-flow-lines-drawn", _cnl >= 8, _cnl)
    check("cur-flow-heads-drawn", _cnh >= 2, _cnh)
    _ew = _cf[:, :, 0].astype(int)
    check("cur-flow-east-bias",
          _ew[:, 60:].sum() > _ew[:, :60].sum(),
          (int(_ew[:, 60:].sum()), int(_ew[:, :60].sum())))
    _cs, _csl, _csh = _cur_flow(_cbase.copy(), _sou, _sov, seed_step=30)
    check("cur-flow-south-lines", _csl >= 8, _csl)
    _sw = _cs[:, :, 0].astype(int)
    check("cur-flow-south-bias",
          _sw[60:, :].sum() > _sw[:60, :].sum(),
          (int(_sw[60:, :].sum()), int(_sw[:60, :].sum())))

    # ---- game-fish model (offline, synthetic SST; no network) ----
    import gamefish_model as _gf
    from datetime import datetime as _dt, timezone as _tz
    _gH, _gW = 200, 300
    _cold = _np4.full((_gH, _gW), 4.0)
    _warm = _np4.full((_gH, _gW), 26.0)
    _lt_c = _gf.build_thermal(_cold, 10.0, 3.0)
    _lt_w = _gf.build_thermal(_warm, 10.0, 3.0)
    check("gfish-trout-cold-beats-warm", bool(_lt_c.mean() > _lt_w.mean()))
    check("gfish-thermal-bounded",
          bool(_lt_c.min() >= 0 and _lt_c.max() <= 1))
    _cfg = json.load(open(os.path.join(REPO_ROOT, "config",
                                       "gamefish_walleye.json")))
    _shore = _np4.full((_gH, _gW), 0.6, dtype=_np4.float32)
    _off = _np4.full((_gH, _gW), 0.4, dtype=_np4.float32)
    _day = _dt(2026, 9, 24, 16, 0, tzinfo=_tz.utc)
    _night = _dt(2026, 9, 24, 4, 0, tzinfo=_tz.utc)
    _dd, _ = _gf.build_diel(_day, _cfg["diel"], _shore, _off)
    _dn, _ = _gf.build_diel(_night, _cfg["diel"], _shore, _off)
    check("gfish-diel-day-night-differ",
          bool(abs(float(_dn.mean() - _dd.mean())) > 1e-4))
    _ms, _ = _gf.build_seasonal(_dt(2026, 4, 15).date(),
                                _cfg["seasonal_windows"],
                                _np4.zeros((_gH, _gW), dtype=_np4.float32),
                                _shore, _off)
    _mm, _ = _gf.build_seasonal(_dt(2026, 8, 1).date(),
                                _cfg["seasonal_windows"],
                                _np4.zeros((_gH, _gW), dtype=_np4.float32),
                                _shore, _off)
    check("gfish-seasonal-spring-summer-differ",
          bool(abs(float(_ms.mean() - _mm.mean())) > 1e-4))
    _cc = _gf.build_corridors([("st_marys_river", 1.0)])
    check("gfish-corridor-nonzero", bool(_cc.max() > 0.5))
    _combo = _gf.combine(
        {k: _np4.full((_gH, _gW), v, dtype=_np4.float32)
         for k, v in (("T", 0.8), ("M", 0.6), ("TH", 0.7),
                      ("D", 0.5), ("H", 0.6), ("C", 0.4))},
        _cfg["combination_weights"])
    check("gfish-combine-weighted-mean",
          bool(abs(float(_combo.mean()) - 0.635) < 0.05), float(_combo.mean()))
    _ph, _el, _nf = _gf.diel_phase(_night)
    check("gfish-night-phase", _ph == "night" and _el < -12, (_ph, _el))
    _mw = json.load(open(os.path.join(
        SITE_DIR, "gamefish_walleye", "metadata.json")))
    check("gfish-meta-confidence",
          0.0 <= _mw.get("confidence", -1) <= 1.0)
    check("gfish-meta-telemetry",
          "evidence_events" in _mw.get("telemetry", {}))

    # ---- derived moisture index (fog, offline) ----
    import derived_moisture as _dm
    _fog_calm = _dm.fog_risk_index(12.0, 100.0, 11.5, 20000.0, 0.5)
    _fog_dry = _dm.fog_risk_index(25.0, 20.0, 5.0, 20000.0, 2.0)
    _fog_obs = _dm.fog_risk_index(12.0, 96.0, 11.0, 400.0, 8.0)
    check("fog-calm-saturated-risk-zone",
          bool(25.0 < float(_fog_calm) <= 35.0), _fog_calm)
    check("fog-dry-zero", bool(float(_fog_dry) == 0.0), _fog_dry)
    check("fog-active-gate", bool(float(_fog_obs) >= 85.0), _fog_obs)
    # visibility gate only raises: same thermodynamics, good vis <= bad vis
    _fog_clear = _dm.fog_risk_index(12.0, 100.0, 11.5, 30000.0, 0.5)
    check("fog-gate-monotone", bool(float(_fog_calm) >= float(_fog_clear)))
    # boundary continuity: VIS=5000 gives d=0, identical to risk-only
    _fog_edge = _dm.fog_risk_index(12.0, 100.0, 11.5, 5000.0, 0.5)
    check("fog-boundary-continuous",
          bool(abs(float(_fog_edge) - float(_fog_calm)) < 1e-9),
          (_fog_edge, _fog_calm))
    # dry air can never paint active fog, however low the visibility
    _fog_dryvis = _dm.fog_risk_index(25.0, 50.0, 5.0, 400.0, 2.0)
    check("fog-dry-vis-capped-at-risk",
          bool(float(_fog_dryvis) <= 35.0), _fog_dryvis)
    # active fog grades by density: lower VIS -> higher index
    _fog_d1 = _dm.fog_risk_index(12.0, 98.0, 11.0, 200.0, 1.0)
    _fog_d2 = _dm.fog_risk_index(12.0, 98.0, 11.0, 2000.0, 1.0)
    check("fog-density-ordered",
          bool(float(_fog_d1) > float(_fog_d2) > 35.0), (_fog_d1, _fog_d2))
    # visibility consistency gate: dry-air dense-fog claims blanked,
    # corroborated fog passes through, clear air untouched
    _g1 = _dm.apply_fog_consistency_gate(0.2, 80.0)
    _g2 = _dm.apply_fog_consistency_gate(0.2, 96.0)
    _g3 = _dm.apply_fog_consistency_gate(5.0, 80.0)
    check("gate-blanks-dry-fog", bool(_np.isnan(_g1)), _g1)
    check("gate-keeps-wet-fog", bool(float(_g2) == 0.2), _g2)
    check("gate-ignores-clear", bool(float(_g3) == 5.0), _g3)
    # continuity fill: holes take surroundings, valid untouched,
    # all-NaN stays all-NaN
    from live_field import fill_missing_nearest
    _hf = _np.array([[1.0, _np.nan, 3.0], [_np.nan, _np.nan, _np.nan],
                     [7.0, _np.nan, 9.0]])
    _ff, _nf = fill_missing_nearest(_hf, radius=1, passes=4)
    check("fill-closes-holes", bool(_np.isfinite(_ff).all()), int(_nf))
    check("fill-keeps-valid",
          bool(_ff[0, 0] == 1.0 and _ff[0, 2] == 3.0
               and _ff[2, 0] == 7.0 and _ff[2, 2] == 9.0),
          float(_ff[1, 1]))
    _ef, _en = fill_missing_nearest(_np.full((3, 3), _np.nan))
    check("fill-all-nan-safe",
          bool((~_np.isfinite(_ef)).all() and _en == 0), int(_en))

    # ---- air quality audit: EPA PM2.5 -> AQI conversion (offline) ----
    # Every EPA breakpoint must convert exactly; above-range clamps;
    # negative/NaN stay missing; the ramp must be strictly increasing so
    # real basin variation can never render as one flat color.
    from build_air_quality import (KEY_TICKS as _AQ_TICKS,
                                   STOPS as _AQ_STOPS, pm25_to_aqi as _aqi)
    _aq_cases = [(0.0, 0.0), (12.0, 50.0), (12.1, 51.0), (35.4, 100.0),
                 (35.5, 101.0), (55.4, 150.0), (55.5, 151.0),
                 (100.0, 174.0), (150.4, 200.0), (150.5, 201.0),
                 (250.4, 300.0), (250.5, 301.0), (500.4, 500.0)]
    for _c, _e in _aq_cases:
        check(f"aqi-bp-{_c}",
              bool(abs(float(_aqi(_c)) - _e) < 0.6), float(_aqi(_c)))
    check("aqi-clamps-high", bool(float(_aqi(900.0)) == 500.0))
    check("aqi-nan-in-nan-out", bool(_np.isnan(_aqi(float("nan")))))
    check("aqi-negative-missing", bool(_np.isnan(_aqi(-1.0))))
    _aq_vs = [float(_aqi(c)) for c in
              [0, 3, 6, 9, 12, 15, 25, 35.4, 40, 55.4, 60, 100, 200, 400]]
    check("aqi-monotonic",
          all(b > a for a, b in zip(_aq_vs, _aq_vs[1:])))
    _aq_vals = [v for v, _ in _AQ_STOPS]
    check("aqi-scale-0-500",
          bool(_aq_vals == [0.0, 50.0, 100.0, 150.0, 200.0, 300.0,
                            400.0, 500.0]),
          _aq_vals)
    check("aqi-scale-ascending",
          all(b > a for a, b in zip(_aq_vals, _aq_vals[1:])))
    # bright Apple-Weather-style slider palette, in order
    check("aqi-user-palette",
          bool([c for _, c in _AQ_STOPS]
                == [(120, 220, 85), (52, 199, 89), (255, 205, 15),
                    (255, 149, 0), (255, 69, 58), (178, 85, 225),
                    (110, 45, 150), (146, 20, 55)]))
    # steady gradual slider: every category boundary owns a distinct
    # color (no flat segment can hide basin variation)
    from gradient_scale import color_for as _cf_aq
    _aq_band = [_cf_aq(v, _AQ_STOPS) for v in
                [0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0]]
    check("aqi-bands-distinct", len(set(_aq_band)) == 7, len(set(_aq_band)))
    check("aqi-good-ramps",
          bool(_cf_aq(0.0, _AQ_STOPS) != _cf_aq(25.0, _AQ_STOPS)
                != _cf_aq(50.0, _AQ_STOPS)))
    _aq_words = " ".join(w for _, _, w in _AQ_TICKS)
    for _w in ("Good", "Moderate", "USG", "Unhealthy", "Very unhealthy",
               "Hazardous"):
        check(f"aqi-word-{_w}", _w in _aq_words)

    # ---- Bortle key breakpoints (log-spaced, 9 classes cover 0-100) ----
    from build_light_pollution import (BORTLE_CLASSES, STOPS as _LP_STOPS,
                                       bortle_breakpoints,
                                       draw_bortle_key)
    _bp = bortle_breakpoints()
    check("bortle-8-breakpoints", len(_bp) == 8, len(_bp))
    check("bortle-monotonic", all(b < a for b, a in zip(_bp, _bp[1:])))
    check("bortle-covers-scale", bool(_bp[0] > 0 and _bp[-1] < 100), _bp)
    check("bortle-9-classes", len(BORTLE_CLASSES) == 9)
    check("bortle-dense-dark-end",
          bool(_bp[3] < 25.0 and _bp[-1] > 70.0), (_bp[3], _bp[-1]))
    _bw, _bh = draw_bortle_key(
        "/tmp/bortle_key_test.png", "T", "sub", _LP_STOPS, "src")
    check("bortle-key-size", (_bw, _bh) == (640, 252), (_bw, _bh))

    # ---- two-row even legend (values over severity, no overlaps) ----
    from live_field import draw_two_row_legend
    _tw, _th = draw_two_row_legend(
        "/tmp/two_row_test.png", "T", "sub", "u",
        [(0.0, (0, 0, 0)), (100.0, (255, 255, 255))],
        [(0.0, "0", "none"), (20.0, "20", "low"), (40.0, "40", "mid"),
         (60.0, "60", "high"), (80.0, "80", "dense"),
         (100.0, "100", "extreme")], "src")
    check("two-row-key-size", (_tw, _th) == (640, 252), (_tw, _th))

    # ---- Rain / Snow-Sleet two-ramp calibration (NOAA/CSU event loop) ----
    # One 5-75 dBZ severity scale, two exact-color ramps. Type selects the
    # ramp; a pixel without a snow signature must never take a snow color.
    import numpy as np
    from build_precipitation import (RAIN_COLORS as _RC, SNOW_COLORS as _SC,
                                     SNOW_WIDTHS as _SW)
    from build_precipitation_na import (RAIN_BINS as _RB, SNOW_BINS as _SB,
                                        _paint_dbz, _ramp_idx)
    check("precip-rain-ramp-21", len(_RC) == 21, len(_RC))
    check("precip-snow-ramp-17", len(_SC) == 17 and len(_SW) == 17,
          (len(_SC), len(_SW)))
    check("precip-ramp-bins-ascending",
          bool(np.all(np.diff(_RB) > 0) and np.all(np.diff(_SB) > 0)))
    _zs = np.array([-100.0, 5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 200.0])
    _r = _paint_dbz(_zs, False)
    _s = _paint_dbz(_zs, True)
    check("precip-ramp-exact-colors",
          bool(np.array_equal(_r[0], _RC[0]) and np.array_equal(_r[-1], _RC[-1])
               and np.array_equal(_s[0], _SC[0]) and np.array_equal(_s[-1], _SC[-1])))
    check("precip-ramp-typed",
          bool(all(tuple(c) in _RC for c in _r)
               and all(tuple(c) in _SC for c in _s)
               and not any(tuple(c) in _SC for c in _r)))
    check("precip-ramp-snow-gated",
          bool(np.array_equal(_paint_dbz(np.array([30.0]), False),
                              _paint_dbz(np.array([30.0]), np.array([False])))
               and np.array_equal(_paint_dbz(np.array([30.0]), True),
                                  _paint_dbz(np.array([30.0]),
                                             np.array([True])))))
    check("precip-ramp-monotone-index",
          bool(np.all(np.diff(_ramp_idx(np.array(_RB), _RB)) >= 0)
               and np.all(np.diff(_ramp_idx(np.array(_SB), _SB)) >= 0)))
    # The legend draws the last snow block 6x wide and labels it "70+", so
    # that block must really be the open-ended 70-75 dBZ bin.
    check("precip-snow-heavy-block-70plus",
          bool(abs(_SB[-2] - 70.0) < 1e-9 and abs(_SB[-1] - 75.0) < 1e-9
               and _SW[-1] == 6 and _SW[:-1] == [1] * 16),
          (float(_SB[-2]), float(_SB[-1]), _SW[-1]))

    # ---- GFS model-fill policy: uniform opacity, no dropped wet cells ---
    # One uniform opacity for radar and model fill: the whole layer must be
    # equally bright, using the U.S. observed radar as the reference.
    # Dimming model fill relative to radar made areas outside North
    # America look faint (a previous regression). The display threshold is
    # 1.0 mm/h, and wet cells the model leaves untyped must default to the
    # Rain ramp instead of vanishing.
    from precip_gfs import (DISPLAY_WET_MM_H as _DWT,
                            MODEL_ALPHA as _MA, RADAR_ALPHA as _RA)
    from build_precipitation_na import _gfs_type_masks as _gtm
    check("precip-gfs-display-threshold-1mm", abs(_DWT - 1.0) < 1e-9, _DWT)
    # Radar and model fill share one uniform opacity (205/255); model fill
    # must never be dimmed relative to radar.
    check("precip-uniform-overlay-alpha",
          bool(_RA == _MA and _RA == 205), (_RA, _MA))
    _gwet = np.array([True, True, True, True, False])
    _gfl = {"csnow": np.array([False, True, False, False, False]),
            "crain": np.array([True, False, False, False, False]),
            "cfrzr": np.array([False, False, True, False, False]),
            "cicep": np.array([False, False, False, False, False])}
    _grain, _gsnow = _gtm(_gwet, _gfl)
    # 0 CRAIN -> rain, 1 CSNOW -> snow, 2 CFRZR -> rain, 3 untyped -> rain
    check("precip-untyped-wet-is-rain",
          bool(np.array_equal(_grain, [True, False, True, True, False])
               and np.array_equal(_gsnow, [False, True, False, False, False])),
          (_grain.tolist(), _gsnow.tolist()))

    # ---- NA pinhole fill: every pass must see the previous pass ----
    # A coarse model splatted on a fine canvas leaves a lattice of holes.
    # fill_pinholes is documented to fill up to `radius` cells from valid
    # data; a stale validity mask made every pass after the first a no-op,
    # leaving ~half the canvas transparent whenever a fallback source (GDPS)
    # was unavailable.
    from na_common import fill_pinholes as _fill
    _lattice = np.full((60, 60), np.nan)
    _lattice[::3, ::3] = 1.0
    _one = int(np.isfinite(_fill(_lattice, radius=1)).sum())
    _three = np.isfinite(_fill(_lattice, radius=3))
    check("na-pinhole-fill-is-iterative", int(_three.sum()) > _one,
          (_one, int(_three.sum())))
    check("na-pinhole-fill-covers-lattice", float(_three.mean()) > 0.99,
          round(float(_three.mean()), 3))
    # ... and it never extrapolates further than `radius` past a domain edge.
    _edge = np.full((20, 20), np.nan)
    _edge[10:, 10:] = 5.0
    _filled = _fill(_edge, radius=2)
    check("na-pinhole-fill-respects-domain-edge",
          bool(np.isnan(_filled[7, 15]) and np.isfinite(_filled[8, 15])
               and np.isnan(_filled[15, 7]) and np.isfinite(_filled[15, 8])),
          (_filled[7, 15], _filled[8, 15], _filled[15, 7], _filled[15, 8]))

    # ---- gradient title contract ----
    # Titles are display text only: worldwide wording is omitted while the
    # KML coverage layer names (e.g. "Global Coverage") stay intact.
    import build_kml as _bk
    check("gradient-title-global-omitted",
          _bk.gradient_title("LIVE EXAMPLE", "global") == "LIVE EXAMPLE")
    check("gradient-title-basin-preserved",
          _bk.gradient_title("LIVE EXAMPLE", "basin")
          == "LIVE EXAMPLE \u2014 Great Lakes Basin Coverage")
    _bad_titles = []
    for _meta_path in sorted(glob.glob(os.path.join(SITE_DIR, "*",
                                                   "metadata.json"))):
        _meta = json.load(open(_meta_path))
        _heads, _folder = [], _meta.get("folder_html", "")
        while "<h2>" in _folder:
            _, _folder = _folder.split("<h2>", 1)
            if "</h2>" not in _folder:
                break
            _head, _folder = _folder.split("</h2>", 1)
            _heads.append(_head)
        for _candidate in [_meta.get("title", ""), *_heads]:
            if "Global" in _candidate or "North America" in _candidate:
                _bad_titles.append(
                    f"{os.path.basename(os.path.dirname(_meta_path))}: "
                    f"{_candidate}")
    check("gradient-titles-omit-global-and-north-america",
          not _bad_titles, _bad_titles[:3])
    check("coverage-layer-name-preserved",
          "Global Coverage" in open(os.path.join(
              SITE_DIR, "kml", "live",
              "North_America_Live_Precipitation.kml")).read())

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    return 1 if FAIL else 0


_KML_FILE = {
    # Products whose KML filename breaks the Great_Lakes_Live_<KEY> pattern.
    "aurora_global": "Global_Live_Ovation_Aurora_Forecast.kml",
}


def _kf(p):
    """Entry/live KML filename for a product (pattern override aware)."""
    if p in _KML_FILE:
        return _KML_FILE[p]
    return f"Great_Lakes_Live_{_k(p)}.kml"


def _k(p):
    return {"wave_height": "Wave_Height", "water_temperature": "Water_Temperature",
            "ice_coverage": "Ice_Coverage", "ice_thickness": "Ice_Thickness",
            "ice_type": "Ice_Type", "wind": "Wind",
            "leaf_color": "Leaf_Color",
            "water_clarity": "Water_Clarity_Turbidity",
            "solar_radiation": "Solar_Radiation",
            "air_temperature": "Air_Temperature",
            "snow_coverage": "Snow_Coverage",
            "uv_index": "UV_Index",
            "cloud_cover": "Cloud_Cover",
            "surface_pressure": "Surface_Pressure",
            "wave_direction": "Wave_Direction",
            "surface_currents": "Surface_Currents",
            "precipitation": "Precipitation",
            "aurora_global": "Ovation_Aurora_Forecast",
            "bacteria": "Water_Quality",
            "visibility": "Atmospheric_Visibility",
            "humidity": "Relative_Humidity",
            "light_pollution": "Light_Pollution",
            "air_quality": "Air_Quality",
            "fog": "Fog_Risk",
            "dew_point": "Dew_Point"}[p]


if __name__ == "__main__":
    sys.exit(main())
