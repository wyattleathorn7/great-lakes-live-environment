"""Pipeline L — LIVE SNOW COVERAGE (independent, basin-wide).

NOAA/NCEP HRRR 3 km snow analysis (hourly cycles): SNOD snow depth (m)
gated by SNOWC snow-cover % — COLOR means CONFIRMED SNOW ON THE GROUND
anywhere in the Great Lakes basin rectangle (lon -93..-73.5, lat
40.5..49.5). Falling snow, forecasts, precipitation, radar, clouds, and
uncertain or invalid observations are transparent, as are no-snow land
and open lake water (no ground-snow signal exists on water). Masks:
shared shoreline mask (land kept, open water cut). Continuous OKLab-friendly gradient (silver to
white), historical LOWEST/HIGHEST+ scale, Folder KML, no ScreenOverlay.

Depth in inches is a direct unit conversion of the source metres (no
depth source beyond HRRR analysis is operable without credentials; see
DATA_SOURCES.md). Exit codes: 0 updated (or skipped); 2 failure (previous
kept); 1 unexpected error.
"""

import json
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_kml import (assert_no_vector_geometry, build_entry_kml, build_kml,
                       description_html, entry_description_html, legend_block,
                       live_out_dirs, refresh_kml_base_url)
from geospatial_utils import (RENDER_VERSION, REPO_ROOT, SITE_DIR,
                              apply_shoreline_mask,
                              base_metadata, bin_to_canvas, canvas_indices,
                              grib_stamp_to_det, load_bounds, load_watermask,
                              now_det_str,
                              promote_stage, read_state, save_png,
                              source_token, stage_dir, utcnow_iso,
                              write_metadata, write_state,
                              bleed_rgb_into_transparent)
from gradient_scale import (SNOW_FAMILY, build_linear_stops,
                            draw_scale_legend, fmt_val, load_record,
                            record_tick_labels, render_rgba, save_record,
                            update_record)
from value_labels import (LABEL_FONT_SIZE, draw_value_labels,
                          place_value_labels)
from hrrr import fetch_messages, latest_cycle, read_messages

PRODUCT = "snow_coverage"
CONFIG = json.load(open(os.path.join(REPO_ROOT, "config", f"{PRODUCT}.json")))
RAW_DIR = os.path.join(REPO_ROOT, "output", "raw")
KML_FILE = "Great_Lakes_Live_Snow_Coverage.kml"
OVERLAY_NAME = "\U00002744\uFE0F LIVE SNOW COVERAGE"
SKIP_NOTE = "Turn on/off independently of all other layers."
M_TO_IN = 39.3701
# Fixed absolute color scale (inches) -- NEVER rescaled to the day's data or
# to historical percentiles, so one color always means one snow depth in
# both current.png and legend.png. MIN is the source gate (SNOD > 0.002 m =
# 0.0787 in): nothing shallower is drawn, so the legend's low end is exactly
# the smallest value the layer can show. MAX: the committed historical
# reservoir (output/state/snow_coverage/reservoir.npy) has p99.9 = 10.0 in
# and max = 12.85 in, so 12 in covers all but the extreme tail while keeping
# ordinary depths (median ~1.4 in) readable in the low half of the ramp.
# Values above MAX clamp to the white extreme.
SNOW_SCALE_MIN_IN = 0.002 * M_TO_IN
SNOW_SCALE_MAX_IN = 12.0
SNOW_TICKS = [(SNOW_SCALE_MIN_IN, "0.08"), (1.0, "1"), (2.0, "2"),
              (4.0, "4"), (6.0, "6"), (8.0, "8"), (10.0, "10"),
              (SNOW_SCALE_MAX_IN, "12+")]
# A HRRR analysis is about 1 h behind real time. Any older cycle means
# NOMADS is lagging badly: fail loudly instead of rendering it as current.
MAX_CYCLE_AGE_HOURS = 3
# Snow-depth text printed on the raster. Same face/size/halo as the water
# temperature numbers (shared value_labels module); positions come from data.
LABEL_MIN_REGION_PX = 1200   # a snow region this big can hold a label
LABEL_SPACING_PX = 60        # minimum center distance between labels
LABEL_MAX = 132             # moderate density: ~125-135 across the basin
LABEL_ALGO_VERSION = 2      # bump when placement logic changes
# Derived from every render-relevant constant: any ramp, scale or label
# change automatically forces a rebuild in the skip-if-unchanged path
# (a hand-maintained tag was missed once and served an old raster).
import hashlib as _hashlib
SNOW_RENDER_TAG = "r-" + _hashlib.sha1(repr((
    SNOW_FAMILY, SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN, LABEL_FONT_SIZE,
    LABEL_MIN_REGION_PX, LABEL_SPACING_PX, LABEL_ALGO_VERSION)).encode()).hexdigest()[:12]
LEGEND_TEXT = ("Shows snow currently on the ground. Falling snow, clouds, "
               "precipitation without confirmed ground snow, and uncertain "
               "observations are transparent.")


def main():
    try:
        return run()
    except SystemExit as e:
        raise
    except Exception:
        traceback.print_exc()
        return 1


def cycle_age_hours(datestr, cycle):
    """Hours since the HRRR cycle valid time (UTC)."""
    from datetime import datetime, timezone
    stamp = datetime.strptime(
        datestr.split(".")[-1] + str(cycle).zfill(2),
        "%Y%m%d%H").replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - stamp).total_seconds() / 3600.0


def format_depth_label(v_in):
    """Owner format: whole inches + 'in' (4in, 12in); one decimal under 1 in
    (0.4in); None when the value rounds to 0.0in or is not finite."""
    if not np.isfinite(v_in) or v_in <= 0:
        return None
    if v_in < 1.0:
        r = round(float(v_in), 1)
        return None if r <= 0.0 else f"{r:.1f}in"
    return f"{int(round(float(v_in)))}in"


def place_snow_labels(inches, watermask, max_labels=LABEL_MAX):
    """Snow-specific wrapper over the shared data-driven label placement."""
    return place_value_labels(
        inches, format_depth_label, watermask, land_only=True,
        max_labels=max_labels, spacing_px=LABEL_SPACING_PX,
        min_region_px=LABEL_MIN_REGION_PX, support_tol=1.0)


def draw_snow_labels(rgba, labels):
    """Paint labels with the shared font/halo."""
    return draw_value_labels(rgba, labels)


def run():
    try:
        base, datestr, cycle = latest_cycle(30)
    except Exception as e:
        print(f"[{PRODUCT}] DOWNLOAD FAILED: {e}")
        return 2
    age_h = cycle_age_hours(datestr, cycle)
    if age_h > MAX_CYCLE_AGE_HOURS:
        print(f"[{PRODUCT}] STALE SOURCE: newest HRRR analysis "
              f"({datestr} t{cycle}z) is {age_h:.1f} h old "
              f"(> {MAX_CYCLE_AGE_HOURS} h); refusing to render it as current.")
        return 2
    prev = read_state(PRODUCT)
    meta_ready = False
    try:
        with open(os.path.join(SITE_DIR, PRODUCT, "metadata.json")) as _mf:
            _m = json.load(_mf)
        meta_ready = (isinstance(_m.get("stats", {}).get("depth_labels"), int)
                      and bool(_m.get("data_valid_utc")))
    except (OSError, ValueError):
        meta_ready = False
    if prev.get("model_cycle") == f"{datestr} t{cycle}z" \
            and prev.get("render_version") == RENDER_VERSION \
            and prev.get("snow_render_tag") == SNOW_RENDER_TAG \
            and meta_ready \
            and os.path.exists(os.path.join(SITE_DIR, PRODUCT, "current.png")):
        print(f"[{PRODUCT}] model cycle unchanged ({datestr} t{cycle}z) and "
              f"render current; keeping.")
        return _refresh_kml()
    print(f"[{PRODUCT}] rebuild required (cycle {datestr} t{cycle}z, "
          f"tag {prev.get('snow_render_tag')!r} -> {SNOW_RENDER_TAG!r}, "
          f"metadata ready {meta_ready}).")
    try:
        return _build(base, datestr, cycle)
    except Exception as e:
        traceback.print_exc()
        print(f"[{PRODUCT}] VALIDATION FAILED: {type(e).__name__}: {e}. "
              f"Keeping previous.")
        return 2


def _refresh_kml():
    try:
        refresh_kml_base_url(PRODUCT, KML_FILE, OVERLAY_NAME,
                             CONFIG["title"], SKIP_NOTE,
                             CONFIG["refresh_interval_seconds"])
        print(f"[{PRODUCT}] KML base URLs refreshed.")
    except Exception as e:
        print(f"[{PRODUCT}] WARNING: KML refresh failed: {e}")
    return 0


def _build(base, datestr, cycle):
    bounds = load_bounds()
    stage = stage_dir(PRODUCT)
    stage_prod = os.path.join(stage, "site", PRODUCT)
    W, H = bounds["canvas_width"], bounds["canvas_height"]
    raw_path = os.path.join(RAW_DIR, "hrrr_snow_current.grib2")
    fetch_messages(base, raw_path, [("SNOD", "surface"), ("SNOWC", "surface")])
    msgs = read_messages(raw_path, {"SNOD": 1, "SNOWC": 1})
    (sd, lats, lons, data_date, data_time) = msgs["SNOD"]
    (sc, _l, _o, _d, _t) = msgs["SNOWC"]
    data_time_utc = grib_stamp_to_det(data_date, data_time)
    lf, lo_n = np.asarray(lats).ravel(), np.asarray(lons).ravel()
    inside = (np.isfinite(lf) & np.isfinite(lo_n)
              & (lf >= bounds["lat_min"]) & (lf <= bounds["lat_max"])
              & (lo_n >= bounds["lon_min"]) & (lo_n <= bounds["lon_max"]))
    rows, cols, _v = canvas_indices(lf, lo_n, bounds)
    ok_src = inside & np.isfinite(sd) & np.isfinite(sc)
    fld_d, _c = bin_to_canvas(rows, cols, np.asarray(sd).ravel(), ok_src,
                              (H, W), splat_radius=2)
    fld_c, _c = bin_to_canvas(rows, cols, np.asarray(sc).ravel(), ok_src,
                              (H, W), splat_radius=2)
    gate = (np.isfinite(fld_d) & np.isfinite(fld_c)
            & (fld_d > CONFIG["gate_depth_m"]) & (fld_c > CONFIG["gate_cover_pct"])
            & (fld_d <= CONFIG["valid_max_m"]))
    n_snow = int(gate.sum())
    print(f"[{PRODUCT}] {datestr} t{cycle}z: snow pixels={n_snow}")
    inches = np.where(gate, fld_d * M_TO_IN, np.nan)

    rec, res = load_record(PRODUCT)
    if n_snow:
        sample = inches[gate][::max(1, n_snow // 20000)][:20000]
        rec, res = update_record(rec, res, sample)
    if rec is None:
        print(f"[{PRODUCT}] no snow observed yet: provisional empty output.")
        return _build_empty(stage, stage_prod, bounds, W, H, data_time_utc,
                            datestr, cycle)
    stops = build_linear_stops(SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN,
                               family=SNOW_FAMILY)
    rgba = render_rgba(inches, stops, bounds["overlay_alpha"])
    rgba = apply_shoreline_mask(rgba, invert=True, hard_cut=True)  # keep land snow; open lake water stays transparent
    labels = place_snow_labels(inches, load_watermask())
    if labels:
        rgba = draw_snow_labels(rgba, labels)
    print(f"[{PRODUCT}] depth labels drawn: {len(labels)}")
    save_png(rgba, os.path.join(stage_prod, "current.png"))

    p = rec["percentiles"]
    unit = CONFIG["display_units"]
    n_labels = len(labels)
    tick_labels = SNOW_TICKS
    subtitle = (f"Snow depth on the ground ({unit})  |  latest HRRR "
                f"analysis  |  {data_time_utc}")
    lw, lh = draw_scale_legend(
        os.path.join(stage_prod, "legend.png"), CONFIG["title"], subtitle,
        unit, stops, tick_labels,
        f"HRRR {datestr.replace('hrrr.', '')} t{cycle}z analysis "
        f"(~1 h behind real time)  |  {now_det_str()}",
        note="NO SNOW — TRANSPARENT. White = 12+ in extreme.",
        lut_n=256)
    return _finish(stage, stage_prod, bounds, W, H, rec, res, stops,
                   (lw, lh), subtitle, data_time_utc, datestr, cycle,
                   n_snow, inches, n_labels)


def _build_empty(stage, stage_prod, bounds, W, H, data_time_utc, datestr,
                 cycle):
    """Valid-empty output (no snow anywhere): transparent raster, provisional
    legend clearly marked, honest metadata. NOT a failure."""
    stops = build_linear_stops(SNOW_SCALE_MIN_IN, SNOW_SCALE_MAX_IN,
                               family=SNOW_FAMILY)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba = bleed_rgb_into_transparent(rgba)
    save_png(rgba, os.path.join(stage_prod, "current.png"))
    unit = CONFIG["display_units"]
    subtitle = (f"Snow depth on the ground ({unit})  |  latest HRRR "
                f"analysis  |  {data_time_utc}  |  no snow in the basin")
    lw, lh = draw_scale_legend(
        os.path.join(stage_prod, "legend.png"), CONFIG["title"], subtitle,
        unit, stops, SNOW_TICKS,
        f"HRRR {datestr.replace('hrrr.', '')} t{cycle}z analysis "
        f"(~1 h behind real time)  |  {now_det_str()}",
        note="NO SNOW — TRANSPARENT. White = 12+ in extreme.",
        lut_n=256)
    rec = {"hist_min": SNOW_SCALE_MIN_IN, "hist_max": SNOW_SCALE_MAX_IN,
           "provisional": True,
           "percentiles": {"p5": SNOW_SCALE_MIN_IN, "p25": SNOW_SCALE_MIN_IN,
                           "p50": SNOW_SCALE_MIN_IN, "p75": SNOW_SCALE_MIN_IN,
                           "p95": SNOW_SCALE_MIN_IN, "p99": SNOW_SCALE_MIN_IN},
           "n_obs": 0, "extends": []}
    res = np.array([], dtype=float)
    return _finish(stage, stage_prod, bounds, W, H, rec, res, stops,
                   (lw, lh), subtitle, data_time_utc, datestr, cycle,
                   0, np.full((H, W), np.nan))


def _finish(stage, stage_prod, bounds, W, H, rec, res, stops, legend_wh,
            subtitle, data_time_utc, datestr, cycle, n_snow, inches,
            n_labels=0):
    import math
    lw, lh = legend_wh
    p = rec["percentiles"]
    unit = CONFIG["display_units"]
    vmax = rec["hist_max"]
    scale_html = (f"Snow depth on the ground ({unit}), fixed absolute scale: "
                  f"<b>{fmt_val(SNOW_SCALE_MIN_IN)}</b> (silver-gray, source "
                  f"gate) → <b>{fmt_val(SNOW_SCALE_MAX_IN)}+</b> (white "
                  f"extreme). A given color always means the same depth. "
                  f"{LEGEND_TEXT}")
    meta = base_metadata(
        PRODUCT, CONFIG["title"], CONFIG["freshness_label"],
        CONFIG["source_name"], CONFIG["source_url"],
        CONFIG["variable"] + f"; {datestr} t{cycle}z",
        data_time_utc=data_time_utc,
        source_last_modified_utc="n/a (NOMADS)",
        units=f"{unit} (display); source m",
        source_resolution="~3 km HRRR Lambert grid (1799x1059)",
        color_min=SNOW_SCALE_MIN_IN, color_max=SNOW_SCALE_MAX_IN,
        color_units=unit,
         missing_data_treatment=("only SNOD>0.002 m with SNOWC>0 admitted, "
                                 "anywhere in the basin; no-snow/cloud/invalid/"
                                 "open-water transparent; never interpolated."))
    meta["legend_size"] = [lw, lh]
    meta["legend_scale_html"] = scale_html
    meta["model_cycle"] = f"{datestr} t{cycle}z"
    from datetime import datetime
    meta["data_valid_utc"] = datetime.strptime(
        datestr.split(".")[-1] + str(cycle).zfill(2),
        "%Y%m%d%H").strftime("%Y-%m-%dT%H:%MZ")
    meta["freshness_note"] = ("latest HRRR analysis, about 1 hour behind "
                              "real time")
    source_id = f"hrrr-{datestr}-t{cycle}z-r{RENDER_VERSION}"
    meta["source_id"] = source_id
    meta["source_version"] = source_token(source_id)
    meta["historical"] = {"low": rec["hist_min"], "high": vmax,
                          "percentiles": p, "n_obs": rec["n_obs"],
                          "provisional": rec.get("provisional", False),
                          "extends": rec.get("extends", [])}
    with np.errstate(invalid="ignore"):
        mx = float(np.nanmax(inches)) if n_snow else 0.0
        mn = float(np.nanmin(inches)) if n_snow else 0.0
    meta["stats"] = {"snow_pixels": n_snow, "current_min": mn,
                     "current_max": mx, "depth_labels": n_labels}
    token = meta["source_version"]
    folder_html = (
        f"<h2>{CONFIG['title']}</h2>"
        f"<p>{LEGEND_TEXT}</p>"
        f"<p><img src=\"{legend_block_src(PRODUCT, token)}\" width=\"600\" "
        f"alt=\"key\"></p>"
        f"<p>{scale_html}</p>"
        f"<p><b>Units:</b> {unit} (source metres)<br/>"
        f"<b>Source:</b> {CONFIG['source_name']}<br/>"
        f"<b>Update:</b> hourly analysis cycles<br/>"
        f"<b>Data time:</b> {data_time_utc} ({meta['data_valid_utc']})<br/>"
        f"<b>Analysis:</b> latest HRRR, ~1 h behind real time<br/>"
        f"<b>Processed:</b> {meta['processing_time_utc']}<br/>"
        f"<b>Provenance:</b> <a href=\"{CONFIG['source_url']}\">NOMADS HRRR</a></p>")
    meta["folder_html"] = folder_html
    write_metadata(stage_prod, meta)
    block = legend_block(f"{PRODUCT}/legend.png", token, scale_html)
    kml_text = build_kml(
        PRODUCT, KML_FILE, OVERLAY_NAME,
        f"{PRODUCT}/current.png", f"{PRODUCT}/legend.png",
        description_html(CONFIG["title"], meta, SKIP_NOTE, block),
        CONFIG["refresh_interval_seconds"], token,
        folder=(CONFIG["title"], folder_html),
        out_dirs=live_out_dirs(stage, KML_FILE)["live"],
        meta=meta)
    assert_no_vector_geometry(kml_text)
    build_entry_kml(
        PRODUCT, KML_FILE, OVERLAY_NAME,
        entry_description_html(CONFIG["title"], meta, SKIP_NOTE),
        CONFIG["refresh_interval_seconds"],
        out_dirs=live_out_dirs(stage, KML_FILE)["entry"])

    save_record(PRODUCT, rec, res)
    promoted = promote_stage(PRODUCT)
    write_state(PRODUCT, {"model_cycle": meta["model_cycle"],
                          "source_id": source_id,
                          "render_version": RENDER_VERSION,
                          "snow_render_tag": SNOW_RENDER_TAG,
                          "processing_time_utc": meta["processing_time_utc"]})
    print(f"[{PRODUCT}] UPDATED OK ({len(promoted)} files promoted).")
    return 0


def legend_block_src(product, token=None):
    from build_kml import pages_base
    base = pages_base()
    v = f"?v={token}" if token else ""
    return f"{base}/{product}/legend.png{v}"


if __name__ == "__main__":
    sys.exit(main())
