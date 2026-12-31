"""Pipeline I — LIVE WATER CLARITY / TURBIDITY (independent).

NOAA CoastWatch S-NPP VIIRS Kd(PAR) diffuse attenuation (Near Real-Time,
Global 4 km, Daily; ERDDAP nesdisVHNkdparDaily; kd_par, m^-1, NOAA MECB
algorithm, product status Experimental) -> validate -> newest-valid mosaic
of the latest 7 daily composites (daily ocean color is cloud-sparse:
clouds and orbit gaps leave most water pixels empty on any single day,
so each pixel shows its newest valid observation within the window) ->
clip to Great Lakes -> fixed absolute KdPAR scale (same pattern as the
other working products: tuned anchors where lake water lives, raw values
render directly, no transforms) ->
transparent PNG (water only, shared shoreline
mask) -> key image + metadata -> Folder KML.

The source variable IS diffuse attenuation: larger values mean MORE turbid
water (more light attenuation); clearer water sits at the blue/cyan end.
Source values are never altered for color convenience. Exit codes:
0 updated (or skipped); 2 source/validation failure (previous kept);
1 unexpected error.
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
from erddap_coastwatch import BASE_CENTRAL, fetch_csv, time_values
from geospatial_utils import (REPO_ROOT, SITE_DIR, apply_shoreline_mask,
                              base_metadata, load_bounds, load_watermask,
                              promote_stage,
                              RENDER_VERSION, iso_to_det, read_state, save_png, source_token, stage_dir,
                              now_det_str, utcnow_iso, write_metadata, write_state)
from gradient_scale import (draw_scale_legend, load_record, render_rgba,
                            save_record, update_record)

PRODUCT = "water_clarity"
CONFIG = json.load(open(os.path.join(REPO_ROOT, "config", f"{PRODUCT}.json")))
# Isolated No-data grey (standalone swatch + missing-water paint; NEVER
# a scale stop). Only water clarity carries it.
NO_DATA_GREY = (138, 143, 148)  # #8A8F94
# Live source candidates (verified 2026-12-31): the legacy S-NPP VIIRS
# global 4 km products (nesdisVHNkdparDaily / nesdisVHNSQkdparDaily) ended
# at S-NPP end-of-mission and are frozen at 2026-11-19. The active CoastWatch
# products are the NOAA-20 and NOAA-21 VIIRS 750 m Sector US00 daily
# Kd(PAR) (NIR-SWIR, MSL12 v1.8+) merges, current daily (newest observed
# 2026-12-29) on CoastWatch Central. Selection is newest-wins per calendar
# day across both sensors, never fixed priority.
DATASETS = ["noaacwN20VIIRSkdparNSWUSDaily", "noaacwN21VIIRSkdparNSWUSDaily"]
VAR = "kd_par"
# Sector US00 is 750 m; stride 4 (~3 km) keeps the 7-day mosaic requests
# bounded while preserving the ~4 km effective resolution of the old product.
DATASET_STRIDE = {ds: 4 for ds in DATASETS}


def _fetch_kdpar(dataset, time_iso, bounds):
    """Fetch one daily KdPAR grid from CoastWatch Central."""
    return fetch_csv(dataset, VAR, time_iso,
                     bounds["lat_min"], bounds["lat_max"],
                     bounds["lon_min"], bounds["lon_max"],
                     base=BASE_CENTRAL,
                     stride=DATASET_STRIDE.get(dataset, 1))
# NOTE (2026-10-03): a MODIS Aqua Kd490 NRT daily fallback lived here briefly.
# Removed: Kd490 (attenuation at 490 nm) reads numerically LOWER than KdPAR
# (broadband PAR) for the same water, so mixed mosaics pinned whole lakes
# to the scale floor (dark navy) and drew visible square seams between the
# variables. One variable, one scale: KdPAR only, even when that means an
# older newest-day during KdPAR stalls. Honest staleness beats false color.
KML_FILE = "Great_Lakes_Live_Water_Clarity_Turbidity.kml"
OVERLAY_NAME = "\U0001F30A LIVE WATER CLARITY / TURBIDITY"
SKIP_NOTE = "Turn on/off independently of all other layers."
MOSAIC_DAYS = 7
# Normal daily Kd(PAR) production lag is 1-2 days. Older than this is an
# upstream stall and is reported loudly while the previous valid raster stays.
STALE_SOURCE_WARN_DAYS = 7

# Fixed absolute KdPAR scale, built the same way as the other working
# products (cf. UV_STOPS, P_STOPS): hand-placed anchors in the master
# blue->purple family, tuned to where lake water actually lives. The domain
# covers the plausible lake range 0.016-2.0 so the legend distributes
# EVENLY (labels at 0/24/50/75/100% of the bar); rarer >2.0 extremes clamp
# honestly into deep purple. Open-lake water owns blue through yellow,
# plumes own orange/red. Same value -> same color, always. Raw values
# render directly: no log transform, no smoothing.
# The floor EQUALS valid_min (0.016), so no valid observation can ever
# clamp into the floor color (the old above-valid floor painted valid
# clear water as dark-navy "holes" in Ontario/Superior).
CLARITY_STOPS = [
    (0.016, (16, 52, 140)),    # clearest: dark blue
    (0.080, (20, 110, 200)),   # blue
    (0.160, (20, 190, 200)),   # cyan
    (0.260, (90, 190, 80)),    # green
    (0.400, (180, 200, 60)),   # green-yellow
    (0.600, (245, 215, 50)),   # yellow
    (0.850, (240, 130, 25)),   # orange
    (1.100, (205, 30, 35)),    # red: turbid
    (1.400, (150, 25, 110)),   # red-violet
    (1.700, (90, 40, 160)),    # violet
    (2.000, (59, 10, 90)),     # HIGHEST+ deep purple (2+ clamps here)
]
CLARITY_MIN = 0.016
CLARITY_MAX = 2.0
CLARITY_LABELS = [
    (0.016, "LOWEST 0.016"),
    (0.500, "0.5"),
    (1.000, "1.0 turbid"),
    (1.500, "1.5"),
    (2.000, "HIGHEST+ 2"),
]
# Never-again floor guard (mirrors the validate_outputs fixed-scale check):
# the scale floor must admit the lowest valid observation.
assert CLARITY_STOPS[0][0] <= float(CONFIG["valid_min"]), \
    "clarity floor above valid_min would re-create floor-color holes"
assert all(CLARITY_STOPS[i][0] < CLARITY_STOPS[i + 1][0]
           for i in range(len(CLARITY_STOPS) - 1)), \
    "clarity stops must strictly increase"


def draw_clarity_legend(path, title, subtitle, unit, stops, labels,
                        source_line, note=None):
    """Standard scale-bar legend plus an isolated No-data grey swatch row
    underneath (standalone — never a scale stop). Returns (W, H)."""
    from PIL import Image, ImageDraw
    from geospatial_utils import _legend_font
    tmp = path + ".bar.tmp.png"
    lw, lh = draw_scale_legend(tmp, title, subtitle, unit,
                               stops, labels, source_line, note=None)
    bar = Image.open(tmp).convert("RGBA")
    W, H = bar.size
    extra = 40
    img = Image.new("RGBA", (W, H + extra), (255, 255, 255, 235))
    img.paste(bar, (0, 0))
    d = ImageDraw.Draw(img)
    f_body, f_small = _legend_font(15), _legend_font(13)
    d.rectangle([0, 0, W - 1, H + extra - 1], outline=(60, 60, 60), width=2)
    d.rectangle([14, H + 6, 44, H + 30], fill=NO_DATA_GREY + (255,),
                outline=(40, 40, 40))
    d.text((54, H + 8), "No data — cloud gaps with no observation",
           font=f_body, fill=(10, 10, 10))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return W, H + extra


def main():
    try:
        return run()
    except SystemExit as e:
        raise
    except Exception:
        traceback.print_exc()
        return 1


def recent_times(n):
    """Newest n calendar-day mosaic slots across the sensor datasets.

    Sector daily files carry irregular per-day timestamps (not a fixed
    12:00Z axis), so each slot keeps the newest timestamp available per
    dataset for that date. Newest-wins per day across NOAA-20/NOAA-21;
    unreachable datasets are skipped and _build falls back across sensors.
    Returns (slots, times, anchor_ts, anchor_dataset): slots newest-first
    as (date, {dataset: time_iso}); times = representative (newest) ISO
    timestamp per day; anchor = newest timestamp and its owning dataset.
    """
    by_date = {}
    errors = []
    for cand in DATASETS:
        try:
            vals = time_values(cand, base=BASE_CENTRAL)
        except Exception as e:
            print(f"[{PRODUCT}] dataset {cand} time-axis probe failed: "
                  f"{str(e)[:100]}")
            errors.append(e)
            continue
        for ts in vals[-max(n * 3, 21):]:
            date = ts[:10]
            slot = by_date.setdefault(date, {})
            if cand not in slot or ts > slot[cand]:
                slot[cand] = ts
    if not by_date:
        raise errors[0] if errors else RuntimeError("no KdPAR dataset reachable")
    slots = [(date, by_date[date])
             for date in sorted(by_date, reverse=True)[:n]]
    times = [max(tmap.values()) for _, tmap in slots]
    anchor_ts = times[0]
    anchor_ds = max(slots[0][1], key=lambda ds: slots[0][1][ds])
    print(f"[{PRODUCT}] freshest KdPAR: {anchor_ds} ({anchor_ts}); "
          f"mosaic days {slots[-1][0]}..{slots[0][0]}")
    return slots, times, anchor_ts, anchor_ds


def run():
    bounds = load_bounds()
    try:
        slots, times, anchor_ts, anchor = recent_times(MOSAIC_DAYS)
    except Exception as e:
        print(f"[{PRODUCT}] DOWNLOAD FAILED (keeping previous): {e}")
        return 2
    # Make an upstream stall visible instead of silently keeping an old
    # mosaic: the newest available Kd(PAR) day is the honest data time, and
    # when it falls outside the normal daily production lag this emits a
    # GitHub warning annotation (the pipeline itself is working).
    try:
        import datetime as _dt
        _anchor_dt = _dt.datetime.fromisoformat(anchor_ts.replace("Z", "+00:00"))
        _age_days = (_dt.datetime.now(_dt.timezone.utc) - _anchor_dt).days
        if _age_days > STALE_SOURCE_WARN_DAYS:
            print(f"::warning::[{PRODUCT}] upstream Kd(PAR) source is "
                  f"stalled: newest day {anchor_ts} is {_age_days} days old. "
                  f"Previous valid raster is kept; this is an upstream "
                  f"outage, not a pipeline defect.")
    except Exception:
        pass
    prev = read_state(PRODUCT)
    # Skip only when the anchor window is unchanged AND the previous mosaic
    # covered the whole window: transient per-day gaps (503s, missing
    # publication) are retried on the next hourly run instead of freezing
    # in. The final source_id (newest day actually present) is decided in
    # _build; comparing it here would rebuild every run.
    if prev.get("anchor") == anchor \
            and prev.get("render_version") == RENDER_VERSION \
            and prev.get("data_times") == times \
            and set(prev.get("mosaic_sources", {})) >= set(times) \
            and os.path.exists(os.path.join(SITE_DIR, PRODUCT, "current.png")) \
            and os.path.exists(os.path.join(
                SITE_DIR, "kml", "live", KML_FILE)):
        print(f"[{PRODUCT}] source unchanged ({anchor} {times[0]}); "
              f"keeping current raster.")
        return _refresh_kml()
    try:
        return _build(bounds, slots, times, anchor)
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


def _bin_grid(lats1d, lons1d, grid, bounds, W, H):
    from geospatial_utils import resample_gridded
    la = np.asarray(lats1d, dtype=float)
    lo = np.asarray(lons1d, dtype=float)
    g = np.asarray(grid, dtype=float)
    if g.shape != (la.size, lo.size):
        raise ValueError(f"ERDDAP grid shape {g.shape} != "
                         f"(lats {la.size}, lons {lo.size})")
    LO, LA = np.meshgrid(lo, la)
    return resample_gridded(g, LA, LO, bounds, (H, W))


def _build(bounds, slots, times, dataset):
    stage = stage_dir(PRODUCT)
    stage_prod = os.path.join(stage, "site", PRODUCT)
    W, H = bounds["canvas_width"], bounds["canvas_height"]
    lo, hi = CONFIG["valid_min"], CONFIG["valid_max"]
    acc = None
    grids = {}
    day_sources = {}
    day_vars = {}
    # Per-day source order: anchor dataset first, then the other sensor,
    # but within a day the newest available observation wins first. One
    # variable only (see note at DATASETS): days missing on both sensors
    # stay transparent rather than borrowing a different variable.
    kdpar_order = ([dataset] + [d for d in DATASETS if d != dataset]
                   if dataset in DATASETS else list(DATASETS))
    for date, tmap in slots:
        rep = max(tmap.values())
        order = sorted((ds for ds in kdpar_order if ds in tmap),
                       key=lambda ds: tmap[ds], reverse=True)
        g = None
        for ds in order:
            try:
                la, lo_n, g = _fetch_kdpar(ds, tmap[ds], bounds)
                day_sources[rep] = ds
                day_vars[rep] = VAR
                if ds != order[0]:
                    print(f"[{PRODUCT}] {date} filled from fallback {ds}")
                break
            except Exception as e:
                print(f"[{PRODUCT}] WARNING: {date} on {ds} unavailable: "
                      f"{str(e)[:120]}")
        vmin, vmax = lo, hi
        if g is None:
            continue
        v = np.where((g >= vmin) & (g <= vmax), g, np.nan)
    # Resample each day to the canvas BEFORE mosaicking: sources have
    # different native grids that cannot be combined raw. Newest-valid-wins
    # then runs on canvas.
        try:
            fday = _bin_grid(la, lo_n, v, bounds, W, H)
        except Exception as e:
            print(f"[{PRODUCT}] WARNING: {date} resample failed: "
                  f"{str(e)[:120]}")
            continue
        acc = fday if acc is None else np.where(np.isfinite(acc), acc, fday)
        grids[rep] = True
    if acc is None:
        print(f"[{PRODUCT}] VALIDATION FAILED: no daily files. Keeping previous.")
        return 2
    # Honest newest: the anchor date may hold no data on any source.
    # All stamps below use
    # the newest day actually present in the mosaic, and the source id
    # tracks that day's owner — so the id only advances when real data does.
    eff_newest = max(day_sources)
    eff_owner = day_sources[eff_newest]
    # acc is already on-canvas (per-day resample, see above).
    field = acc
    _la, _lo = None, None
    n_valid = int(np.isfinite(field).sum())
    print(f"[{PRODUCT}] mosaic {eff_newest[:10]}..{times[-1][:10]} "
          f"(requested {times[0][:10]}..{times[-1][:10]}): "
          f"canvas-valid={n_valid}")
    if n_valid < 500:
        print(f"[{PRODUCT}] VALIDATION FAILED: too few valid cells. Keeping previous.")
        return 2

    vals = field[np.isfinite(field)]
    cur_min, cur_max = float(vals.min()), float(vals.max())
    print(f"[{PRODUCT}] current range=[{cur_min:.4g},{cur_max:.4g}]")

    rec, res = load_record(PRODUCT)
    if rec is None:
        print(f"[{PRODUCT}] cold start: seeding history from this mosaic.")
    sample = vals[::max(1, vals.size // 20000)][:20000]
    rec, res = update_record(rec, res, sample)
    if not (lo <= rec["hist_min"] and rec["hist_max"] <= hi):
        raise ValueError("record extrema outside source valid range")
    # Fixed absolute scale (same pattern as UV/pressure/cloud/aurora):
    # raw KdPAR values render directly through CLARITY_STOPS — no log
    # transform, no smoothing. Record stats are still tracked below for QC.
    stops = CLARITY_STOPS
    rgba = render_rgba(field, stops, bounds["overlay_alpha"])
    # Hard shoreline clip: majority-land pixels go fully transparent so no
    # fringe blocks sit on shore at high zoom (water-only product).
    rgba = apply_shoreline_mask(rgba, hard_cut=True)  # water-only product
    n_data = int((rgba[:, :, 3] > 0).sum())
    # No-data water (water pixels with no valid observation on any mosaic
    # day — cloud gaps) paints isolated No-data grey. Land stays
    # transparent. Grey is standalone, never in the KdPAR scale.
    _water = load_watermask() >= 0.5
    _nogrey = _water & (rgba[:, :, 3] == 0)
    if _nogrey.any():
        rgba[_nogrey, 0:3] = NO_DATA_GREY
        rgba[_nogrey, 3] = bounds["overlay_alpha"]
        print(f"[{PRODUCT}] no-data water cells: {int(_nogrey.sum())}")
    save_png(rgba, os.path.join(stage_prod, "current.png"))
    if n_data < 100:
        print(f"[{PRODUCT}] VALIDATION FAILED: empty raster. Keeping previous.")
        return 2

    p = rec["percentiles"]
    unit = CONFIG["display_units"]
    labels = CLARITY_LABELS
    subtitle = (f"Kd(PAR) ({unit}) — larger = more turbid  |  "
                f"{eff_newest[:10]} (+{MOSAIC_DAYS - 1}d mosaic)")
    lw, lh = draw_clarity_legend(
        os.path.join(stage_prod, "legend.png"), CONFIG["title"], subtitle,
        unit, stops, labels,
        f"Source: NOAA CoastWatch NOAA-20/21 VIIRS KdPAR",
        note="Grey = no observation (cloud gaps); transparent = land.")
    scale_html = (f"Diffuse attenuation coefficient for PAR ({unit}), "
                  f"FIXED absolute scale <b>LOWEST 0.016</b> "
                  f"clearest (dark blue) → 0.5 → <b>1.0</b> turbid (red) → 1.5 → "
                  f"<b>HIGHEST+ 2</b> most turbid (deep purple), plus an "
                  f"isolated grey No-data swatch for cloud gaps. "
                  f"Larger values always mean murkier water; "
                  f"source values are never altered.")
    meta = base_metadata(
        PRODUCT, CONFIG["title"], CONFIG["freshness_label"],
        CONFIG["source_name"], CONFIG["source_url"],
        CONFIG["variable"] + f"; mosaic {eff_newest[:10]}..{times[-1][:10]}",
        data_time_utc=f"{iso_to_det(eff_newest)} (newest of {MOSAIC_DAYS}-day mosaic)",
        source_last_modified_utc="n/a (ERDDAP)",
        units=f"{unit} (display); source m^-1",
        source_resolution="NOAA-20/21 VIIRS 750 m Sector US00 daily, "
                          "stride-4 (~3 km) bilinear-resampled to canvas",
        color_min=CLARITY_MIN, color_max=CLARITY_MAX, color_units=unit,
        missing_data_treatment=("water missing on all mosaic days paints "
                                "isolated No-data grey #8A8F94; land "
                                "transparent; only "
                                f"[{lo},{hi}] values admitted; never interpolated."))
    meta["legend_size"] = [lw, lh]
    meta["legend_scale_html"] = scale_html
    meta["historical"] = {"low": rec["hist_min"], "high": rec["hist_max"],
                          "percentiles": p, "n_obs": rec["n_obs"],
                          "extends": rec.get("extends", [])}
    meta["stats"] = {"valid_cells": n_valid, "current_min": cur_min,
                     "current_max": cur_max}
    meta["dataset"] = eff_owner
    meta["mosaic_sources"] = day_sources
    meta["mosaic_variables"] = day_vars
    # v7 = isolated No-data grey (missing-water paint + legend swatch).
    # One-time rotation; afterwards the id tracks the newest real-data
    # day and its owner only.
    # The id tracks the newest day ACTUALLY present and its owner, so it
    # advances exactly when real data does (never on empty anchor days).
    source_id = f"{eff_owner}-v7-{eff_newest[:10]}-r{RENDER_VERSION}"
    meta["source_id"] = source_id
    meta["source_version"] = source_token(source_id)
    token = meta["source_version"]
    folder_html = (
        f"<p><b>Legend</b><br>"
        f"<img src=\"{legend_block_src(PRODUCT, token)}\" width=\"600\" "
        f"alt=\"legend\"><br>{scale_html}</p>"
        f"<p>{CONFIG['what']}</p>"
        f"<p><b>Exact variable:</b> {CONFIG['variable']}<br/>"
        f"<b>Units:</b> {unit}<br/><b>Source:</b> {CONFIG['source_name']}<br/>"
        f"<b>Update:</b> daily composites<br/>"
        f"<b>Why turbid water turns red/purple:</b> {CONFIG['why_extreme']}<br/>"
        f"<b>Provenance:</b> <a href=\"{CONFIG['source_url']}\">ERDDAP dataset</a></p>")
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
    write_state(PRODUCT, {"data_times": times,
                          "anchor": dataset,
                          "dataset": eff_owner,
                          "mosaic_sources": day_sources,
                          "source_id": source_id,
                          "render_version": RENDER_VERSION,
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
