# NOAA Data Sources — research findings (verified live 2026-09-21)

All endpoints below were probed live with HTTP requests before any download
code was written. Only authoritative NOAA / NCEP / USNIC sources are used.

## Common geography

| Item | Value |
|---|---|
| CRS | WGS84 (EPSG:4326), equirectangular canvas |
| Render bounds (all layers, identical) | lon −93.0 … −73.5, lat 40.5 … 49.5 |
| Canvas | 1800 × 1175 px PNG (RGBA) |
| Shoreline | ONE shared mask pair (`assets/great_lakes_watermask.png` 1800×1175 + `assets/great_lakes_watermask_4x.png` 7200×4700, 8-bit alpha), built from the **NOAA Medium-Resolution Digital Vector Shoreline** (NOAA/NOS, compiled from nautical charts, mean-high-water datum; the "Great Lakes Medium-resolution Shoreline" linked from NOAA GLERL's data page, NOAA Tech. Memo ERL GLERL-104; NAD83 degrees kept at native precision). Pipeline (`python scripts/build_watermask.py --shoreline <us_medium_shoreline base>`): snap open arc endpoints ≤0.02° (chart digitizing gaps only; interiors untouched) → node → polygonize → water = faces containing the 5 lake + St. Clair seeds (connecting channels kept where charted) minus originally-closed island rings (Isle Royale, Beaver, Manitoulin verified as holes) plus inland closed rings. Validated: 6/6 seeds water, 3/3 islands holes, ~194k shoreline vertices, total water ≈ 251,000 km². Assessed and rejected: CUSP/ENC/ESI (line data behind viewer-gated services, no bulk polygons), GLERL-104 FTP (offline). Every product multiplies overlay alpha by this mask and bleeds edge RGB into transparent pixels (anti-fringe for bilinear clients), so all layers share one shoreline. |
| Land/missing handling | alpha = 0 (fully transparent) outside valid water data |
| Lake mask (legacy cross-check) | NOAA-GLERL `1024_lake_ids.txt` (0=land, 1=Superior, 2=Michigan, 3=Huron, 4=Erie, 5=Ontario, 6=St Clair) from `coords.zip` (`https://www.glerl.noaa.gov/data/ice/glicd/grids/coords.zip`), plus per-cell WGS84 LUTs `1024_latgrid.txt` / `1024_longrid.txt` |

Because every layer is nearest-neighbour binned onto the same canvas from
its own WGS84-mapped source grid AND cut by the same shoreline mask, the
overlays line up exactly in Google Earth while remaining technically
independent.

## KML compatibility note (ScreenOverlay removed)

The Google Earth client used for testing reports `Unsupported element:
"ScreenOverlay"`, so no KML in this repository contains ScreenOverlay.
Legends are delivered inside each KML Document description as HTML (the
legend PNG via absolute URL plus an explicit scale/category text block);
standalone `legend.png` files remain published for the web index and for
automated pixel-exact validation. KMLs contain one GroundOverlay + one
self-refresh NetworkLink and zero vector geometry.

---

## 1. Water temperature — NOAA/GLERL CoastWatch GLSEA (daily)

- **Product:** Great Lakes Surface Environmental Analysis (GLSEA),
  produced daily at NOAA GLERL (Ann Arbor, MI) via the NOAA CoastWatch program.
- **Type:** Satellite-derived (NOAA AVHRR + VIIRS S-NPP + VIIRS NOAA-20),
  cloud-free previous-day imagery composited over a ±10-day window with
  smoothing fallback. Operational/daily (not experimental).
- **Download (verified 200, ~8 MB, Last-Modified daily ~02:50 UTC):**
  `https://apps.glerl.noaa.gov/coastwatch/webdata/glsea/cur/glsea_cur.asc`
  (directory listing also exposes `glsea_cur.dat`, `glsea_cur.png`,
  and ACSPO-era `glsea_cur_3.*` variants)
- **Format:** ESRI ASCII grid, 1024 cols × 1024 rows, cellsize 1800 m,
  `xllcorner -10288921.955`, `yllcorner 4676874.158`, `NODATA_value -9999.0`.
- **Encoding (verified by sampling):** lake-cell values are **°C directly**
  (e.g. 14–22 °C across the lakes on 2026-09-21, physically correct for
  September); `255.0` = land mask; `-9999` = no-data.
- **Update interval:** daily. Freshness wording: **"CURRENT DAILY"**.
- **Data timestamp used:** HTTP `Last-Modified` of the `.asc` file.
- **Units:** source °C; legend displayed in **°F** (conversion `F = C×9/5+32`).
- **Resolution documented:** source ~1.8 km; rendered 1800×1175 canvas over
  bounds above (no fake precision claimed).
- **Docs:** `https://coastwatch.glerl.noaa.gov/satellite-data-products/great-lakes-surface-environmental-analysis-glsea`
- **Restrictions:** none for public download; attribution required
  (no NOAA endorsement claimed).

### 1b. Water temperature world coverages — MUR lakes + blended oceans (same file, three coverages)

- **Continental Lake source (integrated):** JPL GHRSST Level 4 MUR Global
  Foundation SST Analysis v4.1, `analysed_sst` (°C) + `mask`, 1 km daily,
  CoastWatch PFEG ERDDAP `jplMURSST41` (griddap CSV, stride 20 =
  0.2° fetch, bilinear to the 0.10° global canvas). Lake gating:
  `mask == 5` (open_lake; verified live 2026-10-16: Victoria, Baikal,
  Tanganyika, Malawi, Great Bear, Great Slave, Ladoga, Caspian and
  Superior lake cells read 5; seas read 1; shores read 2), admitted
  −3…40 °C, fill −7.768 excluded. Newest analysis auto-discovered via
  the ERDDAP time axis (typically ~2-day latency; observed
  2026-10-14T09:00:00Z on 2026-10-16). Open access, attribution
  required. Interpolated L4 analysis (documented as analyzed, not
  direct observation); sub-sampling-scale lakes, frozen lakes outside
  the open-lake mask state, and rivers stay transparent (never filled).
  The builder probes CoastWatch Central ERDDAP first and PFEG second
  for both MUR and blended SST time axes and grids. These world-coverage
  inputs are optional to the Great Lakes basin gradient: if unavailable,
  the last valid continental/global variants are retained while a new
  valid GLSEA basin raster can still publish.
- **Extended Oceanic source (integrated):** NOAA CoastWatch Geo-Polar
  Blended SST Analysis” (Day+Night), GHRSST NRT Global 5 km Daily,
  `analysed_sst` (°C, admitted −2…40, fill excluded), CoastWatch Central
  ERDDAP `noaacwBLENDEDsstDLDaily` (stride 5 = 0.25° fetch, bilinear to
  canvas). Newest analysis auto-discovered (typically ~3-day latency;
  observed 2026-10-13T12:00:00Z). Land arrives as NaN (verified: only
  true water carries values). Interpolated analysis, documented as such.
- **Evaluated and NOT used for lakes:** blended SST alone marks true
  inland lakes as land at source resolution (verified 0/~1700 valid
  cells over Victoria, Baikal, Tanganyika, Malawi, Great Bear/Slave,
  Ladoga; only enclosed seas Caspian/Black/Baltic read water) — it
  supplies oceans/seas only. NOAA OISST v2.1 (NCEI ERDDAP) probed but
  rejected for operations: NCEI ERDDAP griddap returned HTTP 400 for
  all constraint styles on 2026-10-16 and its time axis lagged 17 days
  (2026-09-29). Copernicus CLMS LSWT NRT 1 km 10-daily investigated
  (global, Sentinel-3 SLSTR, full/open/free via CDSE) but not
  integrated: no anonymous-CI CDSE access path, 10-day synthesis
  latency vs the daily refresh contract, lake inventory unverified —
  documented upgrade path for sub-sampling-scale lakes.
- **Precedence (one owner per cell, never double-counted):** GLSEA
  (Great Lakes rectangle, where valid) > MUR open-lake cells (inland
  water worldwide) > blended SST (all remaining valid water).
  Percentile populations: basin = GLSEA Great Lakes cells;
  continental = MUR lake + GLSEA cells; global = all three combined.
  Endpoints per coverage use the same rule as the original basin layer
  (1st/99th percentiles of that coverage's valid °F, floored/ceiled,
  clamped 32–86 °F, linear mapping between them through the unchanged
  gradient) with one exception: Extended Oceanic leaves the low end
  unclamped (floor of p1, observed 28 °F) so valid Arctic/Antarctic water
  (~28.4 °F, admitted by the −2 °C source filter, confirmed present in
  live polar fetches) is not hidden below a 32 °F legend floor; its high
  end keeps the 86 °F clamp (p99 binds by <1 °F). Labels show actual °F. Timestamps differ per source and
  are stated per coverage in metadata/KML (never claimed synchronous).

## 2b. Ice thickness & ice type — USNIC NAIS daily SIGRID-3 shapefile

- **Product:** NAIS daily Great Lakes ice analysis, GIS shapefile
  (`POLY_TYPE IN('W','I')`, WGS84 Lambert Conformal Conic, metres).
- **Download (verified 200):**
  `https://usicecenter.gov/File/DownloadCurrent?pId=35`
  (sister files: `pId=45` KMZ, `pId=125` GRIB).
- **Why this source:** it is the only machine-readable *authoritative*
  Great Lakes product carrying per-polygon ice stage (type) from which
  thickness can be honestly derived. Alternatives rejected: USCG District 9
  thickness charts (raster PNGs, twice-weekly in season only — not
  machine-readable); GLCFS modelled ice thickness (experimental, THREDDS
  endpoints bot-walled); NIC ASCII grids (concentration only).
- **Attributes used:** `CT` (total concentration, tenths), `CA/CB/CC`
  (partial concentrations of 1st/2nd/3rd thickest ice), `SA/SB/SC`
  (their WMO stages of development), `POLY_TYPE` (`W` water / `I` ice).
  `SO/SD` extras ignored (documented). No `Last-Modified` header is sent;
  the analysis date is parsed from the member filename (`GLYYMMDD`).
- **Stage semantics:** WMO SIGRID-3 Table A-3 (via NSIDC G10013 user guide,
  based on WMO 2010): 55 ice-free, 70 brash, 80 unstaged, 81 new <10 cm,
  82 nilas <10 cm, 83 young 10–<30 cm, 84 grey 10–<15 cm, 85 grey-white
  15–<30 cm, 86 first-year ≥30–200 cm, 87 thin FY 30–<70 cm, 88 S1 30–<50 cm,
  89 S2 50–<70 cm, 91 medium FY 70–<120 cm, 93 thick FY ≥120 cm (open-ended),
  95/96/97 old/second-year/multi-year (no WMO thickness), 98 glacier,
  99/−9 unknown. All 17 ice-bearing stages appear in the Ice Type key.
- **Ice Type product:** predominant stage = highest partial concentration
  (ties → thickest-listed); 17 fixed key colors + Unknown (#2B2D42);
  open water (CT<1) transparent; pixel alpha scaled by CT/10.
- **Ice Thickness product (DERIVED, labelled as such):** per polygon,
  `Σ(conc_i × stage_midpoint_i)/Σ(conc_i)` over stages with authoritative
  ranges, cm→inches; stages 70/80/95/96/97/98/unknown excluded (no
  authoritative thickness — never guessed); open water transparent; alpha
  scaled by CT/10; continuous light-blue→purple gradient, adaptive max
  `ceil(p99.5)` clamped to [6, 40] in.
- **Off-season:** the current file is the last spring analysis (a single
  ice-free `CT=00` polygon); transparent rasters with full legends and
  explicit metadata notes are VALID output, not failure.
- **Update interval:** daily in season. Freshness: **"LATEST AVAILABLE"**.

## 2. Ice coverage — U.S. National Ice Center (NAIS) daily Great Lakes analysis

- **Product:** NAIS (USNIC + Canadian Ice Service) **daily Great Lakes ice
  analysis**, total ice concentration grids. Charts are daily during the ice
  season; off-season the current grid is still published with 0 % over water.
- **Type:** Analysis of satellite imagery (operational). GLERL adds the same
  NIC ice field to GLSEA.
- **Download (verified 200, ~3 MB):**
  `https://usicecenter.gov/File/DownloadCurrent?pId=38` — "GRID 1800"
  (sister resolutions: `pId=37` = 1275 m, `pId=39` = 2550 m;
  `pId=125` = GRIB, `pId=35` = shapefile, `pId=45` = KMZ).
- **Format:** ESRI ASCII grid, 1024×1024, cellsize 1800 m
  (`xllcorner -10288021.9553`, `yllcorner 4675974.1582`, `NODATA_value -9999`).
- **Encoding (verified + per NOAA-GLERL `icegridresampling` sample reader
  `read_ice.py`: "ice cover 1024x1024 grid (unit: %)"):** **percent 0–100**;
  `-1` = land/off-water; values `< -1` (e.g. `-9999`) = no-data and are
  **never** interpreted as 0 % ice. September file contains only `-1`/`0`
  (correct: ice-free), which is *valid* data, not corruption.
- **Update interval:** daily during ice season; file `Last-Modified` used as
  data timestamp. Freshness wording: **"LATEST AVAILABLE (daily analysis,
  seasonal product)"** — never "real-time".
- **Resolution documented:** source 1.8 km; rendered on common canvas.
- **Docs:** `https://usicecenter.gov/Products/GreatLakesData`,
  `https://www.glerl.noaa.gov/data/ice`, concentration "in tenths" on charts
  ≡ percent/10 (grids themselves are percent).

## 3. Wave height — NCEP operational Great Lakes Wave Unstructured v2.1 (GLWU)

- **Product:** NOAA/NCEP operational Great Lakes Wave (WAVEWATCH III,
  unstructured mesh GLWUv2.1, Abdolali et al. 2024, GMD). **Operational**
  (preferred over the experimental GLERL WW3 page, which runs 2×/day and is
  explicitly research-grade).
- **Type:** Numerical wave model, 6-hourly cycles, analysis + forecast hours.
- **Access (verified live):** NOMADS grib-filter index
  `https://nomads.ncep.noaa.gov/cgi-bin/filter_glwu.pl`
  → daily dirs (`glwu.YYYYMMDD`) → full-domain file
  `glwu.grlc_2p5km.tCCz.grib2` (CC = 01/07/13/19 — t19z verified live
  2026-09-23 as the 18Z-run file; hourly `_sr`/`500m` variants ignored).
  Direct HTTPS download works:
  `https://nomads.ncep.noaa.gov/pub/data/nccf/com/glwu/prod/glwu.YYYYMMDD/glwu.grlc_2p5km.tCCz.grib2`
  (directory listing is 403 but file + `.idx` fetches are 200).
  Cycle detection (verified 2026-09-23): the `.idx` carries the analysis
  stamp (`d=YYYYMMDDHH`) on `:anl:` lines, so the newest AVAILABLE cycle
  is found with KB probes — no 66 MB download to discover staleness, no
  assumption that the schedule equals a posted cycle.
- **Grid (decoded live with ecCodes):** Lambert conformal 581×361
  (~2.5 km), lat 40.52…49.20, lon −92.64…−74.25 — covers all five lakes.
  (`_lc` suffix files are Lake Champlain sub-grids — **not** used.)
- **Variable:** `HTSGW` (significant height of combined wind waves and
  swell), **analysis step (`step=0`)**, units **metres**; missing = 9999.
  Verified 2026-09-21 t13z analysis range 0–2.66 m (0–8.7 ft), physical.
- **Update interval:** 6-hourly cycles. Freshness wording:
  **"LIVE / CURRENT MODEL (analysis)"** with exact `dataDate/dataTime` stamp.
- **Decoding:** `eccodes` (pip wheel, no system deps) reading only the
  `HTSGW/step=0` message; per-cell WGS84 via GRIB lat/lon arrays.
- **Visualization:** fixed scientific scale 0–30 ft as ONE continuous
  piecewise-linear anchor gradient (anchors at 0/1/2/3/5/6/9/10/12/13/15/16/
  20/21/23/24/26/27/30 ft: dark blue → blue/cyan → green → yellow →
  yellow-orange → orange → red → red-violet → violet → purple → dark purple,
  compressed toward the top; legend ticks 0/2/5/9/12/15/20/23/26/30+ ft;
  values above 30 ft clamp into dark purple, never transparent).
- **Resolution documented:** source ~2.5 km; rendered on common canvas.
- **Validation buoys (NDBC `realtime2`, verified live):**
  `45001` (Superior), `45002` (N. Michigan), `45132` (Erie), `45012` (Ontario),
  `45005` (W. Erie) — `WVHT`/`WTMP`/`WSPD` used as QC reference only, never
  as the rendering source.
- **Docs:** `https://polar.ncep.noaa.gov/waves/download2.shtml`,
  `https://www.glerl.noaa.gov/emf/waves/WW3` (experimental cousin, not used).

## 4. Wind — NCEP GLWU UGRD/VGRD (same operational files as wave height)

- **Product:** same `glwu.grlc_2p5km.tCCz.grib2` NOMADS files (§3), variables
  `UGRD` + `VGRD`, surface, analysis step. Operational, 6-hourly.
- **Method:** speed = √(U²+V²) m/s ×1.94384 → knots → unmodified WMO Beaufort
  Force 0–12 (0:<1, 1:1–3, 2:4–6, 3:7–10, 4:11–16, 5:17–21, 6:22–27, 7:28–33,
  8:34–40, 9:41–47, 10:48–55, 11:56–63, 12:≥64 kt). Colors blue→…→red→dark
  purple, dark purple reserved for Force 12. Arrows follow the (U,V)
  movement vector (GRIB components point where air moves TOWARD, so no
  meteorological FROM→TOWARD reversal); calm (<0.5 m/s) gets no arrow;
  arrows are rasterized into the PNG (no KML placemarks).
- Freshness wording: **"LIVE / CURRENT MODEL (analysis)"**.

## Single-overlay delivery (Google Earth Web limits)

Each product publishes exactly one overview PNG referenced by its KML.
Google Earth Web enforces a max-external-image limit per document and does
not support Region, so multi-image tile pyramids are deliberately avoided:
they produce fetch failures, not sharper shores. Shoreline crispness comes
from the full-precision NOAA vector mask plus edge RGB bleed, in one image.

## 5. Leaf color — NASA HLS v2.0 Landsat 8/9 + Sentinel-2 via Planetary Computer (basin-wide land)

- **Products:** `hls2-l30` (HLSL30 v2.0) and `hls2-s30` (HLSS30 v2.0),
  NASA's harmonized 30 m surface-reflectance collections on the common
  MGRS/UTM grid. Both are queried over the full basin through the
  Planetary Computer STAC API with anonymous SAS (`planetary-computer`
  SDK `sign()` flow — verified working; hand-rolled token URLs 403, so
  the SDK flow is mandatory). COGs are range-read with rasterio
  `WarpedVRT` into the shared 1800x1175 EPSG:4326 canvas (average
  surface reflectance, nearest Fmask); no bulk downloads.
- **Why HLS:** the previous MODIS engine stitched three independently
  generated tiles. HLS puts Landsat 8/9 OLI and Sentinel-2A/B/C MSI on
  one radiometrically harmonized 30 m grid, so every scene is composited
  into ONE basin field before phenology is computed. There are no
  per-tile, per-lake or per-state gradients; the Google Earth output is a
  single GroundOverlay covering the full basin rectangle.
- **Cadence + freshness:** the leaf job rides the existing weekly
  dispatch (`product=weekly`, which already includes `leaf_color`; no
  second schedule is added). The newest clear observation wins at each
  vegetated land pixel inside a 45-day rolling window, but an
  observation older than 21 days is not allowed to paint the current map:
  it becomes a gap and fills from this week's neighbours. Up to six
  usable scenes per MGRS tile are kept — the two newest from each
  platform plus date-spread picks — so cloud holes fill from slightly
  older observations instead of leaving seams. NASA HLS latency is about
  1.7 days, so every weekly run uses the newest available scenes.
- **QA:** HLS v2 Fmask bits: 1 cloud, 2 adjacent to cloud/shadow,
  3 cloud shadow, 4 snow/ice, 5 water, 6-7 aerosol level. Surface
  reflectance is int16 scaled by 0.0001 with fill -9999. Snow-covered
  vegetation renders as dormant winter deep blue; clouds, water, urban
  and barren pixels are never painted as foliage. Narrow MGRS tile
  boundary bands get a 3-px nan-aware blend so zipper steps vanish while
  every other pixel keeps its exact source value.
- **Despiking:** the newest-clear composite is lightly median-filtered
  (two 3x3 NaN-aware passes) before the phase is derived. This removes
  single-pixel reflectance speckle and the thin striping left where
  adjacent pixels came from different overpass dates, without inventing
  values or blurring real land-cover edges.
- **Full coverage:** current HLS observation -> nearest-valid
  interpolation from this week's field -> previous published phase ->
  dormant winter blue backstop. Nearest-valid comes before the previous
  phase so a stale color from an older run cannot leak into this week's
  gaps. Every vegetated land pixel is painted, so the Google Earth layer
  has no tile/cloud holes. Open Great Lakes water, cities, bare ground
  and other non-vegetated classes stay transparent because leaves do not
  grow there.
- **Land cover (static ancillary):** US side USGS NLCD 2021 + Canada side
  NRCan 2020 Land Cover of Canada (the two national inputs NALCMS
  harmonizes), mosaicked once to `assets/leaf_landcover.png`
  (deciduous/mixed/evergreen/shrub/grass/crop/urban/barren/water;
  wetlands→shrub behavior). `scripts/build_leaf_landcover.py` reproduces it.
- **Phenology + key (unchanged):** observed HLS NDVI + red chromaticity ->
  circular phase 0..1 -> class modulation (deciduous full, mixed 0.55,
  evergreen clamped green, shrub/grass 0.45 capped, crop 0.35 capped,
  urban/barren/nodata/water transparent) -> the same continuous
  19-anchor circular OKLab LUT (deep-blue dormant -> cyan spring ->
  green summer -> yellow/orange/red autumn -> purple leaf drop ->
  deep-blue). Scale remains 0..1 phase.
- **Observed trajectory (no calendar):** the phase is derived entirely from
  what HLS measured in the rolling lookback window. The newest-clear NDVI
  sets how much canopy is present relative to the pixel's own potential,
  the change across the four lookback epochs sets the direction (rising
  NDVI = spring green-up, falling NDVI = autumn decline), and red
  chromaticity adds autumn color only while canopy remains. There is no
  day-of-year or other seasonal clock, so the map shows the observed state
  of the vegetation at the composite date. A pixel that finished dropping
  its leaves weeks ago reads a flat, low NDVI and renders dormant blue
  instead of being painted as an active autumn. A bare-soil pixel with a
  reddish surface stays dormant because red only counts where canopy is
  still present. The formula is continuous everywhere, so adjacent pixels
  cannot jump between green and red (no rise/fall branches, no block
  artifacts). The four HLS epoch slices are also stored in
  `output/state/leaf_color/hist_ndvi_hls.npy` for provenance/diagnostics.
  No MODIS-era NDVI history is mixed into the 30 m HLS phase.
- **Freshness cap:** an observation older than
  `config/leaf_color.json:max_obs_age_days` (21 days) is not allowed to
  paint the current map; that pixel becomes a gap and fills from this
  week's neighbours, so an October canopy cannot appear over a November
  landscape.
- Freshness wording: **"LATEST AVAILABLE COMPOSITE"** (+ age, + STALE flag).

## 6. Water clarity — NOAA CoastWatch S-NPP VIIRS Kd(PAR) (SQ, daily)

- **Product (verified live 2026-09-28):** KdPAR, S-NPP VIIRS, Global 4 km,
  Daily, newest-wins across `nesdisVHNkdparDaily` (NRT, newest 2026-09-21)
  and `nesdisVHNSQkdparDaily` (Science Quality, newest 2026-09-18, ~10 d
  production latency), with per-day fallback across both ids: every
  candidate time axis is probed and the freshest end date owns the mosaic
  (a fixed priority order previously stranded the mosaic on SQ 09-18 while
  NRT had 09-21; the NRT id 404'd on 2026-09-23 but is back online).
  Retired 2026-10-03: a MODIS Aqua Kd490 NRT per-day fallback mixed a
  DIFFERENT variable (attenuation at 490 nm, numerically lower than PAR
  broadband for the same water) into the KdPAR scale — whole lakes pinned
  to the floor navy with square seams at the variable boundaries. One
  variable, one scale since: missing days stay transparent. Variable `kd_par` = Diffuse
  Attenuation Coefficient for PAR (NOAA MECB algorithm; product status
  Experimental — stated in metadata), m⁻¹, valid 0.016–32. Larger values
  mean MORE turbid water (clear water naturally sits blue). The legacy
  `nesdisVHNkdparDaily` id is kept as fallback but returned 404 on its
  time axis on 2026-09-23 (intermittent/gone). The builder tries
  CoastWatch Central ERDDAP first, then the regional PFEG ERDDAP host, for
  both the daily time-axis probe and grid fetch. No NRT KdPAR dataset exists
  on ERDDAP (re-searched 2026-09-25: SQ newest 2026-09-15,
  ~10 d production latency; no NRT/gapfilled KdPAR id exists). The GLERL
  clarity-turbidity ERDDAP was assessed but is bot-walled, so KdPAR stays
  the operational source; the description names the exact variable.
- Freshness wording: **"LATEST AVAILABLE (daily composite)"**.
- **Display scale (v6):** FIXED absolute 0.016–2 m⁻¹, built like the
  other working products (UV/pressure style): hand-placed anchors tuned
  to where lake water lives, raw values rendered directly with no
  transforms. The 0.016–2 domain keeps the legend labels evenly spread
  (0/24/50/75/100% of the bar). The floor equals valid_min, so no valid
  observation can clamp into the floor color (retires the old scale's
  dark-navy "holes" in ultra-clear water). Values shown exactly as
  observed; 2+ clamps into deep purple as honest extremes.
- **Cadence:** source probed hourly (workflow) with a 7-day newest-valid
  mosaic, so any new ERDDAP publication rebuilds within the hour.

## 8. Solar — NOAA/NCEP GFS DSWRF f000 analysis (6-hourly); Air temperature — HRRR (hourly)

- **Solar product (RAP, verified live 2026-09-25):** NOAA/NCEP Rapid
  Refresh (RAP) hourly surface DSWRF via NOMADS
  (`.../rap/prod/rap.YYYYMMDD/rap.tCCz.awp252bgrbfHH.grib2`, 13 km native
  grid, DSWRF message byte-ranged via `.idx`). The newest cycle whose
  DSWRF field is valid for the current hour is used (analysis step when
  present, else the shortest forecast lead; cycle, valid time, units, and
  lead are all recorded in metadata). Variable `sdswrf` = Surface
  downward short-wave radiation flux, W m⁻² — modeled incoming sunlight
  energy at the surface (broadband: ultraviolet + visible +
  near-infrared). This is not a UV Index and not a visible-light meter
  reading; it is an hourly weather-model estimate, not a ground sensor
  measurement at every location.
  native 13 km Lambert grid is mean-binned onto the canvas (same approach
  as the HRRR products) plus NaN-aware blur smoothing for a steady
  gradient (resampling pinholes between the coarse cells filled; true
  domain edge left missing; stats stay on raw values); a flood-fill
  interior-hole guard over watermask water fails the run instead of
  shipping artefacts. Rendered at alpha 160 (softer than the shared
  205) so the base map reads through. Nighttime zero is
  VALID data (near-black), never NoData.
  FIXED absolute sequential scale 0–1000+ W/m² (near-black night →
  navy → blue → cyan → green → yellow → orange → red → near-white
  extreme; same flux always shows the same color; numeric W/m² ticks
  only, no UV-level categories).
- **Air temperature product:** HRRR CONUS `wrfsfcf00` analysis via NOMADS
  (direct HTTPS + `.idx` byte ranges, TMP2m only). Variable `TMP` 2 m
  above ground (K → °F). Lambert 1799×1059, per-cell WGS84 via ecCodes.
  FIXED brightened banded 5 °F key (-60..150 °F): blue-white extreme
  cold → gray-blue subfreezing → royal-blue freezing wall (30–40) →
  frigid turquoise/blues (40–55) → lime/teal transition (55–70) →
  mellow yellows (70–85) → orange/gold warming (85–100) → scorching
  pink/reds past 100 (dark maroons lifted so no band renders dark);
  the historical record still tracks LOWEST/HIGHEST+ as values in the
  description.
- Both paint the FULL basin rectangle (no shoreline cut; only missing
  data transparent). Freshness wording: **"LIVE / CURRENT MODEL
  (analysis)"** with cycle stamp.

## 12. UV Index — NOAA/NCEP CPC Global UV (operational GRIB2, 12Z run)

- **Product (verified live 2026-09-23):** daily dirs
  `https://nomads.ncep.noaa.gov/pub/data/nccf/com/uvi/prod/uvi.YYYYMMDD/`
  (note the `uvi.` prefix), files `uv.t12z.grbfHH.grib2` (HH = 01..120,
  all present for 20260922). GRIB2 parameter verified by decoding:
  `shortName=uvi`, `name=UV index`, grid `regular_ll` 1440×721
  (~0.25°), values 0–0.366 = erythemally weighted flux in W/m², so
  **UV Index = filed value × 40, applied exactly once** (guard: values
  already > 2 are NOT scaled again). The displayed raster is the
  forecast hour nearest the current time from the newest available 12Z
  run (a FORECAST field, not hourly satellite observations); the hour
  advances as time passes and a new raster publishes per (run, hour).
  Fixed absolute EPA-style 0–11+ scale. Metadata records source run,
  forecast hour, valid time, and processing time separately.
- Freshness wording: **"LIVE / CURRENT FORECAST (12Z run)"**.

## 10. Gradient scales — balanced LINEAR + LOWEST / HIGHEST+ (products 8–11)

`scripts/gradient_scale.py`: each product keeps `{hist_min, hist_max,
percentiles, reservoir≤20k}` in `output/state/<product>/`, seeded from
real observed distributions and extended only by validated in-bounds
records. Color mapping is LINEAR and balanced: anchor colors are spread
evenly across the value range so every part of the scale owns an equal
share of color resolution (no compression of any value region). Record
percentiles are drawn as tick labels at true linear positions. Air
temperature instead uses a FIXED brightened banded 5 °F key
(-60..150 °F, flat bands); its record LOWEST/HIGHEST+ values ride in
the description text. One mapping
function paints raster + legend identically; crowded middle ticks are
de-collided (endpoints always kept).

## 11. Snow — HRRR SNOD/SNOWC analysis + VIIRS/MODIS access findings

- **Snow product source:** NOAA/NCEP HRRR 3 km `SNOD` snow depth (m) gated
  by `SNOWC` snow cover % (analysis step, hourly cycles, NOMADS ranged
  GRIB2). Gate: SNOD > 0.002 m AND SNOWC > 0 anywhere in the basin
  (open lake water stays transparent — no ground-snow signal exists on
  water); everything else transparent. Depth displayed in inches
  (direct conversion). Assessed and rejected for operability: SNODAS
  (all endpoints dead/retired: NOMADS paths 403/404, NSIDC mirror stale
  at 2023, NOHRSC reorganized to overview pages); MOD10A1/MYD10A1 on
  Planetary Computer (updates end June 2025); VIIRS VNP09GA/VJ109GA +
  LANCE NRT (require Earthdata Bearer tokens — verified 401/404 patterns,
  no anonymous bulk path; GIBS serves pictures, not data; PC has no
  daily-reflectance collection); GlobSnow/CMC/ERA5 (coarse or account
  walls); ECCC datamart CaLDAS path unverifiable. Because no
  depth-in-inches satellite source is operable without credentials, the
  product states this explicitly and uses HRRR analysis state (never
  precipitation/forecast variables) with an upgrade path recorded.
- **Leaf rebuild source decision:** the leaf product now uses NASA HLS
  v2.0 (Landsat 8/9 + Sentinel-2) via Planetary Computer, not MODIS.
  HLS provides one harmonized 30 m MGRS grid, so the three independently
  generated MODIS tile gradients are replaced by one basin-wide mosaic.
  The weekly cadence uses the newest available HLS scenes; no Earthdata
  credential is required for this Planetary Computer flow.
- Freshness wording: snow **"LIVE / CURRENT MODEL (analysis)"**.

`scripts/gradient_scale.py`: snow uses the same balanced LINEAR mapping
over its historical record (family: silver→blue→purple→magenta→pink→
white at the extreme end only); the no-snow provisional legend is linear
0..24 in. Leaf color is unaffected (uniform circular phenology phase —
never value-compressed). One mapping function paints raster + legend
identically.

## Cache / refresh design (Google Earth) — source-aware entry/live split

GitHub Pages cannot set custom cache headers, so cache-busting is done
with **deterministic source-version query strings**: the live overlay
file `site/kml/live/<Name>.kml` points at
`<product>/current.png?v=<SOURCE_VERSION>`, where the version changes
if and only if the underlying source observation/cycle changes (model
cycle, observation date, or content hash — never a processing timestamp
or random value). Users add the stable entry file `kml/<Name>.kml`
once: it contains exactly one `NetworkLink` (no imagery) with
`refreshMode=onInterval` at the product's discovery interval (fastest
practical: wind, wave height, solar at 900 s on the hourly workflow;
other hourly sources at 3600 s; daily and slower sources at 21600 s), so Google Earth
re-fetches the live KML on schedule and the new `?v=` forces the new
PNG past CDN and client caches. The live file holds exactly one
`GroundOverlay` (Icon `onInterval`), zero `NetworkLink`s (no
self-reference loops), zero vector geometry, zero `ScreenOverlay`.
Every clickable level carries legend + description, so the key is never
buried in a submenu: the entry `Document` (the first clickable folder),
the entry `NetworkLink` (the row Google Earth treats as the layer item),
the live `Document` and the live coverage `Folder` each lead with the
legend image (versioned in the live file, unversioned in the entry so
that file stays byte-stable) followed by the scale text. `build_kml()`
enforces this with `ensure_legend()`, which prepends the standard block
to any description that lacks one — multi-scale products such as water
temperature supply their own labelled block covering all three scales.
Every builder detects its newest available source id first and skips
the rebuild (exit 0, deterministic KML rewrite) when the source is
unchanged — including cheap pre-checks (GLWU `.idx` stamp probes,
ERDDAP time-axis probes) that avoid bulk downloads.

Verified live 2026-09-23: Planetary Computer hosts NO VIIRS collections
(MODIS only), so VJ209GA_NRT requires NASA Earthdata credentials that
anonymous CI cannot provide — MODIS Aqua stays the documented
operational stream. PC's `modis-13A1-061` newest tile composite was
A2026217 (2026-08-05) on 2026-09-23 (upstream lag, correctly held with
a STALE flag past 75 d, not fabricated).

## Failure semantics

Per-product independence: a failed download/validation aborts **only that
product's** update (exit status recorded, previous `site/` assets untouched);
the other products and the Pages publish proceed normally.

## 14. Cloud cover — multi-satellite white infrared imagery (live observation)

- **What it is:** natural-looking white/light-gray cloud systems on a
  transparent globe, from thermal infrared window channels (day + night).
  Brightness temperature maps to display brightness + transparency; it is
  NOT a cloud-cover percentage and no % legend is shipped.
- **Sources (all verified live 2026-10-16, anonymous HTTPS, no keys):**
  1. GOES-19 + GOES-18 ABI L2 CMIPF Band-13 (10.3 um) full-disk NetCDF,
     `s3://noaa-goes19/` + `s3://noaa-goes18/ABI-L2-CMIPF/YYYY/DDD/HH/`,
     direct BT decode with per-file calibration, `DQF==0` gate, BT
     150–330 K gate, fixed-grid → WGS84 via pyproj with each file's own
     subpoint/height. 10-min FD scans. Covers the Americas, Atlantic,
     E/C Pacific.
  2. Himawari-9 AHI Band-13 (10.3 um) via NASA GIBS WMTS
     `Himawari_AHI_Band13_Clean_Infrared` GetMap (10-min). Server-rendered
     through NASA's documented 1-degC colormap, inverted at runtime
     (nearest-bin, ±1 C quantization incl. resampling; halo colors far
     from every bin stay transparent). Direct ISatSS download (88 tiles,
     ~26 MB/scan for Ch13) was evaluated and rejected for the 5-minute
     budget. Covers Asia + W/C Pacific.
  3. Meteosat FES (0° prime) + IODC (Meteosat-9, 45.5° E) SEVIRI IR10.8
     L1.5 via EUMETSAT EUMETView WMS `msg_fes:ir108` + `msg_iodc:ir108`
     GetMap (15-min, anonymous). No anonymous WCS offers these layers and
     the Data Store API needs a key, so the grayscale rendering is used
     as DOCUMENTED IMAGERY (bright = cold, verified live) through its own
     transfer — never presented as calibrated BT. Covers Europe, Africa,
     Indian Ocean.
  4. Suomi NPP VIIRS Band I5 Day/Night via NASA GIBS WMTS (same
     LUT-inversion treatment), DAILY cadence, used ONLY where no
     geostationary source is valid (poles, seams). Documented as a daily
     supplement, never 5-minute fresh.
- **Mosaic policy (`scripts/sat_ir.py`):** GEO preferred over VIIRS-daily;
  fresher GEO scan wins overlaps; skew ≤ 15 min gets a 12-px cross-fade,
  larger skews resolve hard (never coldest-wins, never blind averaging);
  antimeridian blended; per-pixel provenance raster (`provenance.png`:
  red = G19, orange = G18, blue = Himawari, green = FES, purple = IODC,
  gray = VIIRS, transparent = honestly uncovered).
- **Rendering:** BT(K) → bright = (288−BT)×4, alpha = (282−BT)×4.5 (cap
  215, <3 transparent); Meteosat grayscale → bright = gray,
  alpha = (gray−20)×1.2. Disk edges dissolve over 12 px (never extended).
  Warm surfaces read as faint veil/transparent; snow/ice vs low cloud
  cannot be perfectly separated from IR alone (documented limitation);
  geostationary limbs degrade toward disk edges; poles depend on daily
  VIIRS and keep honest gaps.
- **Coverages (one scan set, three canvases, single KML radioFolder):**
  basin = Great Lakes lon −93…−73.5 / lat 40.5…49.5 (1800×1175);
  continental = North America lon −180…−15 / lat 5…85 (3300×1600, oceans
  included); global = worldwide (3600×1800). Every LatLonBox matches its
  raster; validity alone drives transparency (no land/ocean masks).
- **Freshness:** `source_id` derives from actual scan times
  (`cloudIR-<sat>@<scan>…-vN`); `observation_time_utc` = newest GEO scan
  with per-source times in `source_observations`; processing/publication
  times separate; `image_age_seconds` + `update_status`
  (current/degraded/stale-retained) published. Unchanged scans skip the
  rebuild (no new observation time, stable `?v=`). The 5-minute
  cron-job.org → `update_fast_live.yml` cadence is a check-for-new-data,
  not a new-observation guarantee. Failures keep the last valid raster
  with its original observation time (exit 2, stays green).
- **Cadence and overlap safety:** precipitation is rebuilt on each 5-minute
  fast dispatch; the larger multi-satellite cloud mosaic is scheduled at
  UTC minutes :00, :20 and :40 because a complete mosaic takes roughly
  16–20 minutes. A small independent cadence job skips cloud builds before
  they acquire their concurrency slot, so off-cycle precipitation updates
  can publish without waiting behind a cloud build. Product jobs have
  separate non-cancelling queues; Pages deployments share one lock with the
  main publisher. The fast publisher synchronizes any skipped fast layer
  from the current Pages version before deploying, so a precipitation-only
  publish cannot roll cloud cover backwards. Builders stage under
  `output/stage/` and promote only on full success; `fast_publish`
  re-validates the whole site before deploying.
- **Retired:** v1 HRRR `TCDC` analysis (rectangular assimilation
  footprints in raw GRIB2); v2 GOES-East CONUS clear-sky-mask %
  gradient + RRFS/GDPS model fill (dormant code retained in
  `build_cloud_cover_na._build`, never selected); v3 GOES-only
  realistic IR via the precipitation shared helper (Americas-only,
  mislabeled coverages, wall-clock timestamps).

## 15. Surface pressure — NOAA/NCEP HRRR MSLMA (hourly analysis)

- **Product:** same HRRR `wrfsfcf00` files, `MSLMA` / `mean sea level`
  message (shortName `mslma`, step 0).
- **Variable:** filed Pa ÷ 100 = **hPa** (the only conversion);
  admitted [900, 1100]. Displayed on a FIXED 980–1040 hPa spectrum with
  the standard atmosphere **1013.25 hPa in the middle (yellow)** — lows
  run dark-blue → green left, highs run orange → dark-purple right
  (labels LOWEST 980 / 1000 / AVERAGE 1013.25 / 1025 / HIGHEST+ 1040).
- **Coverage:** full basin rectangle (no shoreline cut); only missing
  data transparent.
- **Update:** hourly cycles. Freshness: **"LIVE / CURRENT MODEL (hourly
  HRRR cycle)"**.

## 16. Wave period & direction — NCEP GLWU PERPW + WVDIR (6-hourly analysis)

- **Product:** same operational `glwu.grlc_2p5km.tCCz.grib2` NOMADS files
  as wave height/wind (§3–4); `.idx` byte-ranges fetch the `PERPW` and
  `WVDIR` `surface` / `:anl:` messages (both verified live in the same
  files — no new source needed).
- **Gradient:** `PERPW` peak (primary) wave period, filed **seconds**,
  used as-is (no conversion). Admitted [0, 20], implausible >15 s
  rejected. FIXED absolute 0–12 s spectrum (dark-blue flat → blue →
  cyan → green → yellow → orange → red → magenta → violet →
  dark-purple long swell; labels LOWEST 0s / 2 / 4 / 6 / 8 / 10 /
  HIGHEST+ 12s; above 12 s clamps dark-purple).
- **Arrows:** `WVDIR` filed compass degrees drive white-shaft
  toward-travel arrows only (filed FROM + 180°, standard oceanographic
  handling) — direction never colors the map.
- **Coverage:** lake water only via the shared NOAA shoreline mask.
- **Buoy QC (reference only):** NDBC dominant period (DPD) vs nearest
  grid cell, tolerance 2.5 s (verified 4/4 reporting buoys OK on
  2026-09-25).
- **Update:** 6-hourly cycles. Freshness: **"LIVE / CURRENT MODEL
  (analysis), 6-hourly cycles"**.

## 17. Precipitation — IEM NEXRAD N0Q base reflectivity (live radar, 5-minute mosaic)

> **Superseded 2026-10-20:** the live precipitation product (all three
> coverage modes) now uses NOAA/NSSL MRMS SeamlessHSR — see §23. This
> section remains as the record of the legacy basin builder
> (`scripts/build_precipitation.py`, still IEM-WMS-based, no longer the
> published pipeline).

- **Product (verified live 2026-09-27):** Iowa Environmental Mesonet
  (Iowa State University) CONUS NEXRAD N0Q Base Reflectivity mosaic,
  built from the NOAA NWS WSR-88D Level-III network and rebuilt every
  5 minutes. WMS endpoint
  `https://mesonet.agron.iastate.edu/cgi-bin/wms/nexrad/n0q.cgi?`
  (layer `nexrad-n0q-900913`, verified via GetCapabilities + GetMap).
  Professional + credible: Iowa State archives the operational NWS feed
  (same data that drives NWS warnings) and serves it as an OGC WMS.
  Docs: `https://mesonet.agron.iastate.edu/current/radar.phtml`,
  `https://mesonet.agron.iastate.edu/docs/nexrad_composites/`.
- **Access:** WMS GetMap for the exact common canvas
  (SRS EPSG:4326, BBOX lon −93,lat 40.5,lon −73.5,lat 49.5,
  WIDTH 1800 HEIGHT 1175, FORMAT image/png, TRANSPARENT=TRUE).
  The WMS renders the N0Q palette itself, so the live gradient in
  Google Earth IS the source's real-time gradient — never a recolor.
  Verified live 2026-09-27: 1800×1175 RGBA, ~5% opaque (light rain over
  the basin), remainder alpha 0.
- **Variable:** N0Q base reflectivity, dBZ (decibels of reflectivity):
  raw radar echo strength. FIXED absolute 5–75 dBZ key matching the
  reference image: Very Light cyan/blue (~5–20: drizzle, mist) →
  Light greens (~20–30: light rain/snow) → Moderate dark green
  (~30–40: steady rain/snow) → Heavy yellow/orange (~40–50) →
  Severe red (~50–60: hail possible) → Intense magenta/purple (~60–70:
  large hail, flash flooding) → Extreme white (70+: destructive).
- **All seasons / all types:** base reflectivity is echo strength from
  any hydrometeor — spring/summer/fall rain, winter snow and
  lake-effect bands, thunderstorms + hail whenever convection fires.
  Reflectivity does not classify type; it shows intensity, so one scale
  covers rain, snow, and thunderstorms all year.
- **Transparency:** no echo (no precipitation) is fully transparent
  (alpha 0) — kept exactly as the source returns it, never zero-filled.
  Full basin rectangle (no shoreline cut: precipitation falls on land
  and water alike). A dry-over-the-basin run is a VALID transparent
  raster, not a failure (same semantics as a clear-sky cloud run).
- **Refresh (fastest possible, GitHub Actions — no Mac execution):**
  the external cron-job.org trigger dispatches `update_fast_live.yml`
  every 5 minutes. Precipitation rebuilds each dispatch; cloud cover is
  intentionally rebuilt only at UTC minutes :00, :20 and :40 to match its
  longer full-mosaic runtime. The fast workflow publishes with a lean
  validate + deploy (no commit), and both KML refreshIntervals (entry
  NetworkLink + live Icon) are 300 s so clients can pick up newly published
  scans without excessive polling. The dedicated fast workflow is the
  scheduled owner of these two products; routine half-hourly main-workflow
  runs no longer duplicate their cloud/precipitation builders. Full
  `all`/`environmental` and explicit single-product dispatches still include
  both. The primary external trigger is separate from the native daily
  fallback in `update_environment.yml`.
  Overlay only (GroundOverlay) — Google Earth has no live-video
  primitive. Freshness wording: **"LIVE / CURRENT OBSERVATION
  (NEXRAD 5-min mosaic)"**.

## 18. Ovation Aurora Forecast — NOAA/SWPC OVATION Prime (live forecast, hourly check)

- **Product (verified live 2026-10-04):** OVATION Prime real-time auroral
  grid `https://services.swpc.noaa.gov/json/ovation_aurora_latest.json`
  (`[Longitude, Latitude, Aurora]` 1-degree global grid + Observation /
  Forecast Time; the machine-readable source behind the
  `aurora-viewline-tonight-and-tomorrow-night-experimental` Viewline
  product — the webpage image is never scraped). Run context from
  `https://services.swpc.noaa.gov/text/ovation_latest_aurora_n.txt`
  (hemispheric power in GW, forecast Kp); Kp history/context from
  `https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json`.
- **What it is:** OVATION converts upstream solar-wind energy into maps of
  auroral particle precipitation (Newell et al.; real-time implementation
  Machol/Redmon NCEI, Viereck SWPC). Intensity = model output in OVATION
  units (observed range 0–64+), not a naked-eye brightness meter.
- **Footprint:** the exact LIVE LEAF COLOR rectangle
  (lon −93…−73.5, lat 40.5…49.5, 1800×1175, WGS84), full basin rectangle
  with no shoreline cut (atmospheric layer, like solar/air-temperature).
  LEAF files untouched. Below the detection floor (2.0) the canvas stays
  transparent — a quiet-oval interval is VALID output (same semantics as
  a clear-sky cloud run), and color appears automatically on the next
  hourly rebuild when a storm arrives.
- **Scale:** FIXED absolute 0–30+ (faint green 3 → oval green 6 → yellow
  10 → orange 14 → red 18 → magenta 23 → violet 30+ clamp).
- **Viewline:** southernmost northern-hemisphere latitude in the basin
  longitude band reaching intensity 5+, computed from the GLOBAL grid
  (not canvas-limited) — the product's true visibility boundary even
  when the oval sits poleward of the rectangle. Reported in
  legend/metadata/folder text; no KML line is drawn (raster-only rule).
  Meaning: southernmost region from which aurora may be visible low on
  the northern horizon under dark/clear conditions — an opportunity
  boundary, never a sighting guarantee.
- **Refresh:** source checked hourly (entry NetworkLink + live Icon
  `refreshInterval` 3600 s); rebuilds only when Observation/Forecast
  time changes (source-versioned `?v=`).
- Freshness wording: **"LIVE / CURRENT FORECAST (OVATION Prime, hourly check)"**.

## 19. Water quality — fecal-indicator bacteria (EPA RWQC + USGS WQP + BEACON, hourly check)

- **Terminology:** FECAL-INDICATOR BACTERIA (E. coli + enterococci + fecal
  coliform) for primary-contact recreational water — the complete EPA
  swim-water bacterial panel (EPA ECHO Water Quality Indicators program:
  2012 RWQC for E. coli/enterococci, 1976 Red Book for fecal coliform).
  Not pathogen detections; types not distinguished visually: one
  human-health concern spectrum. Total coliform deliberately excluded
  (drinking-water-oriented group, no recreational criterion).
- **Thresholds (EPA 2012 RWQC, 36/1000 illness rate):** E. coli GM 126 /
  STV 410; enterococci GM 35 / STV 130 (32/1000 rate: 100/320, 30/110);
  Beach Action Value E. coli 235 / enterococci 70. The 13-step log scale
  (10 dark-blue floor → 126 GM → 235 BAV → 320/410 STVs → 5000+ dark
  purple clamp) anchors every transition at these values; 700/1000/2000/
  5000 are documented order-of-magnitude extensions, not EPA criteria.
  Enterococci ×3.6 (= 126/35 GM ratio) → E.coli-equivalent; MPN ≈ CFU
  for display. Full per-color value/unit/threshold/source/rationale table
  in `site/bacteria/metadata.json` (`thresholds`).
- **Live data:** WQX 3.0 `/wqx3/Result/search` (fullPhysChem profile)
  is queried first for the 7-day Great Lakes bounding box, E. coli,
  enterococci, and fecal coliform, from NWIS and STORET providers. This
  profile provides result measurements and monitoring-location identifiers.
  Coordinates and station names are resolved separately through the WQX 3.0
  `/wqx3/Station/search` Site Data Only service, using only identifiers
  present in the current result window and a persistent local station cache
  (`output/state/bacteria_stations.json`). If WQX3 station lookup is
  unavailable, the legacy WQX 2.2 Station service is attempted; the legacy
  `/data/Result/search` service is also retained as a results fallback.
  Newest sample per station wins; non-detects are retained as censored upper
  bounds (quantitation limit or floor 10, flagged); halo radius 14 px on lake
  water only (no interpolation, no modeled fill). Conversions: enterococci
  ×3.6 (EPA GM ratio), fecal coliform ×0.63 (criterion-anchored: Red Book
  200 → E. coli GM 126), MPN/CCE ≈ CFU (as EPA WQI does). The query is
  geographically bounded, not a guarantee of Canadian sample coverage;
  Canadian anchor beaches may remain NO DATA pending an ECCC/Ontario live
  feed.
**Coverage:** 100% of all five Great Lakes water surfaces (US +
   Canadian) via the shared shoreline mask; land transparent; unobserved
   water = transparent NO DATA (slate swatch in key; never zero). Canadian anchor beaches listed,
  NO DATA pending an ECCC/Ontario live feed (documented gap).
- **Temporal rule:** SOURCE CHECKED HOURLY (3600 s) ≠ publication
  frequency (agencies sample ~weekly in season); latest valid retained ≤
  7 days, then stale → NO DATA. No measurements invented between samples.
- Freshness wording: **"SOURCE CHECKED HOURLY / LATEST VALID OBSERVATION"**.

## 20. Surface currents — operational NOAA/NOS GLOFS nowcast + GLERL experimental corridor fill

- **Primary (operational, preferred):** NOAA/NOS Great Lakes Operational
  Forecast System (GLOFS) — LSOFS (Superior), LMHOFS (Michigan-Huron),
  LEOFS (Erie), LOOFS (Ontario). FVCOM-based, 6-hourly cycles, hourly
  nowcast hours. Machine-readable NetCDF on the CO-OPS THREDDS server
  (`https://opendap.co-ops.nos.noaa.gov/thredds/catalog/NOAA/<MODEL>/MODELS/...`),
  files `<model>.t<CC>z.<YYYYMMDD>.regulargrid.n<HHH>.nc` (n000–n006 =
  nowcast). Verified live 2026-10-04/05: all four models post current
  cycles; LEOFS grid 313×933 (~0.5 km), LMHOFS 478×837 (~1.1 km), LOOFS
  217×757, LSOFS 529×1555 (~0.55 km).
- **Variables:** `u_eastward` (CF `eastward_sea_water_velocity`) +
  `v_northward` (CF `northward_sea_water_velocity`), filed **m/s**,
  direction of water motion **TOWARD** (no FROM→TOWARD reversal);
  surface layer = Depth index 0 (0.0 m); `_FillValue -99999`, `mask==1`
  = water. Speed = √(U²+V²)×100 → **cm/s** display.
- **Access:** OPeNDAP hyperslab (surface layer of U/V + lat/lon + mask +
  Times only, ~13 MB total per rebuild — never the 75 MB full files;
  THREDDS NCSS returns `Dimension ny does not exist` for these grids, so
  NCSS is not used). Newest source = newest catalog (date, cycle, nowcast
  hour); the file's own `Times` is the data valid time (never fetch time).
- **Corridor supplement (experimental, documented as such):** GLERL
  next-gen GLCFS FVCOM nowcast (`https://apps.glerl.noaa.gov/thredds/...
  /glcfs/<lake>/nowcast/MMDDHH_0001.nc`, 12-hourly, 12 hourly steps,
  current through 2026-10-04): HEC (Huron-Erie Corridor, 36k elements —
  St. Clair River / Lake St. Clair / Detroit River, median channel flow
  40–90 cm/s southward verified) and Michigan-Huron (lower St. Marys
  reach only, bbox-restricted). Surface = siglay 0, last time step,
  `wet_cells==1`. Precedence: operational wins everywhere valid;
  experimental fills ONLY cells with no operational vector (no blending).
- **Source-coverage audit (verified 2026-10-04 from live masks):**
  Superior ✓ LSOFS; Michigan ✓ LMHOFS; Huron ✓ LMHOFS; Erie ✓ LEOFS;
  Ontario ✓ LOOFS; Mackinac ✓ LMHOFS (736 cells); upper St. Marys ✓
  LSOFS (46.42–46.60); lower St. Marys ✓ mih-exp (1214 cells);
  St. Clair River ✓ HEC (operational has ~10 cells — unresolved);
  Lake St. Clair ✓ HEC (operational: 0 cells); Detroit River ✓ HEC
  (+LEOFS mouth); upper Niagara mouth ✓ LEOFS (to 42.905); lower
  Niagara ✓ LOOFS (from 43.23). Gaps with no authoritative vectors:
  St. Marys rapids/locks (~46.35–46.42), Niagara Falls/gorge
  (42.905–43.23), Welland/Trent-Severn/minor canals.
- **Rendering:** FIXED absolute 0–100 cm/s spectrum (anchors at
  0/3/6/10/15/20/30/50/75/100: dark-blue stagnant → blue → cyan →
  teal → yellow-green → yellow → orange → red → red-violet →
  dark-purple jets; above 100 clamps). NO preset arrow lattice:
  deterministic jittered seeds advected downstream along RK2-midpoint
  streamlines (3 px steps, ≤40 steps ≈ 120 px) integrated through the
  filed U/V field with bilinear sampling, drawn as thousands of 2 px
  flow streaks (soft white: full strength would bleach the gradient); streak BRIGHTNESS encodes speed (dim drift, bright
  jets) while the gradient carries the absolute scale; every second
  streak carries a tiny downstream chevron. Separation-aware seeding
  (Jobard-Lefer style) keeps converging flow from piling into blobs;
  traces stop at land/no-data, stagnant water (<1 cm/s), or hairpins.
  Stagnant skipped; ≥1500 streaks + ≥300 chevrons required (typically
  several thousand streaks). Land/no-data transparent under a HARD
  shoreline clip (mask majority or strict channel water: opaque;
  everything else alpha exactly 0 — no feathered fringe on land at
  any zoom). Narrow rivers (St. Clair, Detroit, St. Marys,
  Niagara) read land in the shared open-lake shoreline mask, so river
  alpha is restored product-locally ONLY where a source vector strictly
  lands inside documented RIVER_BOXES (shared mask asset untouched;
  validators permit opaque-outside-mask solely there).
- **Refresh:** source checked hourly (entry NetworkLink + live Icon
  `refreshInterval` 3600 s); GLOFS cycles 6-hourly, GLCFS 12-hourly, so
  most hourly checks are catalog-probe skips. All four operational
  models required per rebuild (a partial basin never ships);
  experimental-fill failure is non-fatal (flagged in metadata).
- Freshness wording: **"LIVE / CURRENT MODEL (nowcast)"**.
- Rejected: S-111 (no basin-wide Great Lakes S-111 service found —
  GLOFS regulargrid NetCDF is the machine-readable equivalent);
  third-party current maps (not authoritative); wind-derived or
  buoy-interpolated vectors (fabrication, forbidden).

## 21. Atmospheric moisture/visibility/particle/light gradients (8 products, same footprint as Leaf Color)

- **Coverage inheritance (Leaf Color analyzed, never edited):** the
  existing LIVE LEAF COLOR footprint is the whole
  lon −93…−73.5 / lat 40.5…49.5 rectangle at 1800×1175 (WGS84), with
  open lake water cut by the shared shoreline mask (land-only signal).
  All eight products below read the SAME single authoritative canvas
  (`config/great_lakes_bounds.json` via `load_bounds()`) and write the
  SAME `LatLonBox` into every KML, so toggling any of them against Leaf
  Color aligns exactly. Atmospheric fields are valid over land AND water
  (like air temperature / pressure / solar / aurora), so they paint the
  FULL basin rectangle with no shoreline cut; only missing source data
  is transparent. No Leaf Color raster, KML, KMZ, bounds, source,
  refresh logic, styling, legend, or folder description was modified.
- **🌤️ Visibility — NCEP HRRR `VIS` surface analysis (m → statute miles),
  hourly cycles.** Direct analysis field on the FAA flight-category
  scale (AIM 7-1-7): 0–0.25 Dense fog (NWS advisory ≤¼ mi), 0.25–1
  LIFR, 1–3 IFR, 3–5 MVFR, 5–30 VFR (10SM METAR reporting cap), stops
  at the exact standard boundaries with a per-category band key.
  NaN-aware 2-pass display smoothing (razor model-grid edges
  render as soft TV-style gradients; single-cell speckles dissolve while
  coherent fog/low-vis areas persist; statistics on raw values).
  Meteorological (human/mariner/pilot) visibility, never
  astronomical seeing. Model-consistency QC: sub-1-mile claims require
  RH >= 90% — dense fog inside dry air is an internally inconsistent
  model fill (uniform 200–500 m values, 68% uncorroborated basin-wide),
  rendered missing instead of maroon; corroborated fog passes through.
  Overlay alpha 165 (slightly transparent, like
  solar). Freshness: LIVE / CURRENT MODEL (analysis).
- **♨️ Relative humidity — NCEP HRRR `RH` 2 m analysis (%), hourly
  cycles.** FIXED 0–100 % spectrum. Near-surface saturation percentage;
  never PWAT or dew point. Freshness: LIVE / CURRENT MODEL (analysis).
- **💡 Light pollution — NASA VIIRS Black Marble annual nighttime-lights
  composite (Suomi NPP DNB, Román et al.) via the public NASA GIBS WMTS
  (`VIIRS_Black_Marble`, currently the 2016 annual; 10 level-6 tiles at
  4.5° each mosaicked to the canvas).** Displayed as a RELATIVE brightness index
  0–100 via a documented three-step monotonic mapping (tile-background
  floor subtraction at the 0.5th percentile, a NaN-aware skyglow bloom
  ~9 km sigma so point-like city cores render as the diffuse metro glow
  every published light-pollution map shows, then a square-root
  perceptual map against the 99.99th percentile) — documented as
  imagery-derived, never fabricated radiance units. Continuous
  environmental surface (no preserve points). Hourly check =
  one probe-tile content hash; rebuilds only when NASA publishes a
  newer composite. Freshness: LATEST AVAILABLE COMPOSITE. Folder text
  distinguishes dominant artificial glow from natural night-sky
  brightness (moonlight/airglow). Rejected: EOG annual downloads
  (login-walled 302), commercial astronomy APIs.
- **🌫️ Air quality — ECMWF CAMS PM2.5 near-surface analysis via the
  Open-Meteo Air Quality API (free, no key), sampled on a 48×30 basin
  grid and bilinearly resampled to the canvas.** Underlying variable
  PM2.5 (µg/m³), converted pixel-wise to the US EPA Air Quality Index
  (AirNow) via EPA PM2.5 breakpoints on a FIXED linear 0–500 scale
  (0–50 Good, 51–100 Moderate, 101–150 USG, 151–200 Unhealthy,
  201–300 Very unhealthy, 301–500 Hazardous) in a muted EPA palette;
  labeled MODELED analysis output everywhere (never station observations, never
  aerosol optical depth). Hourly check (single-point probe); rebuilds
  only on a newer CAMS valid hour. Title stays LIVE AIR QUALITY.
- **💦 Condensation — DERIVED index 0–100 from HRRR TMP+DPT+RH (2 m),
  hourly cycles.** Formula (scripts/derived_moisture.py):
  `100×(0.65×clip((2.5−S)/2.5,0,1)^0.7 + 0.35×clip((RH−60)/40,0,1))`,
  S = TMP−DPT (°C). No wind, no visibility inputs — structurally
  distinct from fog risk, RH, and dew point. Labeled DERIVED.
- **🌫️ Fog risk / active fog — DERIVED index 0–100 v2 from HRRR
  TMP+DPT+RH (2 m) + 10 m wind + VIS, hourly cycles.** Risk owns 0–35
  (`35 × rh_factor × spread_factor × calm_factor`, same factors as v1);
  corroborated observed density owns 35–100
  (`35 + 65 × clip((5000−VIS)/5000,0,1)^0.8`, only where VIS<5000 m AND
  RH≥90 — continuous at the 5000 m boundary). Index = max of the two, so
  observed fog outranks risk but dry-air speckles can never paint active
  fog. NaN-aware display smoothing + raw-value statistics, same contract
  as visibility. Key labels step evenly (No observed fog, Fog risk, then
  Active fog with exact source-visibility equivalents). Labeled DERIVED.
- **🧊 Dew point — NCEP HRRR `DPT` 2 m analysis (K → °F), hourly
  cycles.** Actual dew-point temperature, FIXED −20…90 °F spectrum;
  never depression/spread/probability/RH. Freshness: LIVE / CURRENT
  MODEL (analysis).
- **Refresh/skip contract (all 8):** hourly workflow jobs; deterministic
  source-version `?v=` (HRRR cycle, CAMS hour, Black Marble probe hash);
  skip-and-rewrite-KML when the source is unchanged; exit 2 keeps the
  previous raster. Legends are 640×230 continuous keys painted with the
  SAME stops as the raster; KMLs carry one GroundOverlay + entry
  NetworkLink, zero vector geometry, zero ScreenOverlay (client-rejected;
  legends live in descriptions + `legend.png`, per repo rule).

## 13. Game-fish distribution gradients (16 species, `gamefish_<species>`)


- **What:** live modeled distribution / habitat-likelihood rasters (0..1 index,
  NOT fish counts) for walleye, yellow perch, lake trout, steelhead, brown
  trout, smallmouth bass, northern pike, muskellunge, lake sturgeon, lake
  whitefish, chinook salmon, coho salmon, largemouth bass, burbot,
  cisco (lake herring), sauger — one shared blue(low) to red(high) spectrum
  (model v1.1.0).
- **Telemetry evidence tiers:** strong GLATOS programs (lake whitefish 13
  projects, cisco 10, plus the original nine); NO current telemetry —
  suitability-only at low confidence, flagged in metadata `warnings` (chinook,
  coho, largemouth bass, burbot, sauger). Thermal/migration parameters for all species rest on GLFC
  Sp87-3, USGS/USFWS/agency literature (whitefish: USGS 2023 loggers + Ebener;
  burbot: winter 0.6–1.7 °C spawn, feeding 12–14 °C; sauger: spring river spawn
  ~6–10 °C); decay constants remain labeled MODEL_ASSUMPTIONs.
- **Live inputs:** (1) GLSEA SST from §1 (same URL/cadence; a failed SST fetch
  keeps the previous raster, exit 2); (2) acoustic-telemetry evidence from the
  in-repo vendored snapshot `assets/gamefish_telemetry/` (USGS real-time
  detections + tag-species resolutions + GLATOS deployment priors, slimmed
  receiver coordinates; refresh via `scripts/vendor_telemetry.py`, vintage in
  `vendor_manifest.json`), otherwise the run degrades honestly to
  suitability-only (flagged in metadata `warnings`). Telemetry is behavioral
  evidence only — unresolved tags stay unresolved, historical priors are
  never presented as current counts, and stale evidence fades via the
  model's spatial/temporal decay.
- **Model:** six separate 0..1 components (telemetry with spatial/temporal
  decay; date-aware seasonal windows; Gaussian thermal suitability on live SST;
  solar-elevation diel factor; shore-proximity habitat; named movement-corridor
  boxes incl. St. Marys / St. Clair River / Lake St. Clair / Detroit River)
  combined by per-species weighted mean (`config/gamefish_<species>.json`),
  alpha gated by confidence/support. Thermal backbone GLFC Sp87-3 + USGS/USFWS/
  agency literature (thermal/timing values in configs; decay constants are
  labeled MODEL_ASSUMPTIONs). Known v0.1 limits: surface temperature only, no
  bathymetry/substrate, connecting-channel boxes are coarse at this canvas.
- **Outputs:** `site/gamefish_<species>/{current.png,legend.png,metadata.json}`
  (legend 640×300, `legend_size` recorded), entry `kml/<SPECIES>_LIVE.kml` +
  live `site/kml/live/<SPECIES>_LIVE.kml` (one GroundOverlay, versioned
  `?v=<source_id>`), refreshed on the 4×-daily schedule (source id includes the
  run date so seasonal/diel drift rebuilds). Same stage→promote, exit-2, and
  validation contract as every other product.

---

## 22. North American expansion (2026-10-11) — shared boundary

- **Common NA canvas** (`config/north_america_bounds.json`, read ONLY via
  `scripts/na_bounds.py`): lon −180…−15, lat 5…85, 3300×1600 px (0.05°/px,
  square), EPSG:4326. All four NA layers bin onto this exact canvas.
- **Coverage geometry** (`config/north_america_coverage.geojson`): the bbox
  encloses the 100-statute-mile (160.934 km) geodesic buffer (pyproj.Geod,
  WGS84) around Natural-Earth-class coastline geometry, unioned with
  Alaska, Canadian mainland, Arctic islands, CONUS, Mexico, Central
  America, Caribbean islands, and Greenland. 100 mi = 1.446° latitude;
  longitude equivalent 1.46° (7°N) … 11.9° (83°N). Margins: west
  antimeridian edge covers all buffered Alaska; south +0.5° past buffered
  Panama; east/north edges tight (~1°/0°) and noted in the GeoJSON.
- **What the boundary is not:** it does not claim coastline-following
  offshore precision per-pixel, and it does not imply valid source data
  everywhere — gaps stay transparent, per product below.
- **Archived Great Lakes versions:** `archive/great_lakes_original/`
  (configs + builders + bounds copy + `MANIFEST.json` + restore procedure).
  Disabled flags: `output/state/<product>.disabled`,
  `site/<product>/DISABLED.json`. Workflows: old `wind`,
  `air_temperature`, `cloud_cover`, `precipitation` jobs set `if: false`;
  fast-live workflow now runs `precipitation_na` + `cloud_cover_na`.
  Original `DATA_SOURCES.md` §§ 4/8/14/17 and all original outputs/KMLs
  (bounds −93…−73.5 / 40.5…49.5) retained untouched.

## 23. NA precipitation — MRMS SeamlessHSR (CONUS + AK/HI/CARIB) + ECCC NA composite (verified live 2026-10-20)

- **MRMS:** NOAA/NSSL SeamlessHSR hybrid-scan reflectivity composite from
  the official NCEP operational feed
  `https://mrms.ncep.noaa.gov/data/2D/SeamlessHSR/` (GRIB2
  `MRMS_SeamlessHSR_00.00_YYYYMMDD-HHMM00.grib2.gz`, 2-min cadence,
  verified live 2026-10-20; centre 161 = NOAA OAR, CONUS 7000×3500 0.01°
  grid, values in dBZ with −999 missing / −99 valid no-echo). Replaces the
  old IEM N0Q WMS source (`nexrad-n0q-900913`, §17) within the same
  footprint — no more site-centered circular range-ring artifacts, and
  day/night rendering is identical (pure radar composite, no visible
  satellite dependency). Measured dBZ → the shared 5-75 dBZ severity
  scale at the ingestion boundary; MRMS `PrecipFlag` from the same scan
  (NOAA/NSSL surface precipitation type, `PrecipFlag/` directory, CONUS
  + regional domains) selects the **Snow/Sleet** ramp where the class is
  snow (3). No source-RGB color lookup. Any fetch/decode/validation
  failure keeps the source transparent (ECCC/OPERA/GFS fallbacks paint
  as before); a failed PrecipFlag fetch keeps the echo on the Rain ramp
  (type is never guessed). Effective
  network domain used for precedence: lon −130…−65, lat 22…50
  (documented in `config/precipitation_na.json`, NOT the border).
- **Snow/Sleet:** the live legend matches the NOAA/CSU MRMS
  precipitation-type event loop (March 04-05, 2025 MPX page) with two
  ramps on one 5-75 dBZ severity scale: **Rain** (dark green → green →
  yellow → orange → red → magenta → purple) and **Snow/Sleet** (pale
  blue → blue → purple, wide open-ended heavy block). The exact RGB stops
  were sampled from that legend (`RAIN_COLORS` 21, `SNOW_COLORS` 17,
  `SNOW_WIDTHS`). Type is observed/analysed, never inferred from color:
  MRMS `PrecipFlag` class 3 (snow) in CONUS + regional AK/HI/CARIB, ECCC
  `SfcPrecipType` pure snow classes 9/10/11, and GFS `CSNOW`/`CICEP` in
  verified radar gaps. OPERA and JMA publish no type here, so their
  echoes stay on the Rain ramp; freezing rain and mixed rain/snow stay on
  the Rain ramp too (the type product never overstates a frozen phase).
- **Regional domains (fill the old IEM gaps):** SeamlessHSR is read from
  the `ALASKA/`, `HAWAII/` and `CARIB/` subdirectories (ALASKA 2200×5000,
  HAWAII 2200×2600, CARIB 1500×3000). Echoes paint only where no
  higher-priority echo (MRMS CONUS / ECCC / OPERA / JMA) is already
  present — the ECCC `RADAR_COVERAGE_*.INV` layer is transparent OUTSIDE
  its own extent, so its cov mask must NOT gate the regional fill (it
  would read as "covered" over Alaska/Hawaii/Caribbean). Regional valid
  coverage also suppresses GFS model fill below.
- **Downsampling:** ~1 km MRMS is max-composited onto the ~0.1° canvas
  cell (any source echo in the cell paints; value = echo-weighted mean
  dBZ). Plain point sampling of the fine grid both dropped ~60% of real
  echo and let the −99 no-echo sentinel bleed through the bilinear
  resampler as a low-dBZ halo — the fix removes the horizontal stripe
  artifacts while keeping every 1 km echo.
- **Calibration to the live gradient:** one 5-75 dBZ severity scale is
  rendered on the two exact-color ramps (`RAIN_BINS` = 21 equal 5-75 dBZ
  blocks; `SNOW_BINS` = 16 equal 5-70 dBZ blocks + the wide open-ended
  70+ heavy block, which is why the snow bar carries a "70+" label and
  the numeric dBZ ticks are drawn on the linear Rain bar). A dBZ value
  lands at the same relative position (and the same severity meaning) on
  either ramp; the ramp is chosen by observed type, never by the color.
  The `precip-*` self-tests lock the exact colors, the 21/17 block counts,
  ascending bins, monotone indices, the 70+ heavy block, and the
  rain/snow gating so a future edit cannot silently shift or mix the
  ramps. Each run also audits what it painted: `stats.rain_pixels`,
  `stats.snow_sleet_pixels` and `stats.snow_sleet_fraction` are counted
  from the exact encoded ramp RGB per coverage variant, so type coverage
  is verifiable without re-deriving it. A live CONUS scan spans −19…66
  dBZ with no clipping.

- **ECCC:** NA Radar Composite 1 km
  (`https://open.canada.ca/data/en/dataset/37aecae5-7783-4274-b595-df02aa003ac3`,
  GeoMet `https://geo.weather.gc.ca/geomet`): `RADAR_1KM_RRAI` rain (mm/h)
  + `RADAR_1KM_RSNO` snow (cm/h), both verified live with `time` Dimension
  defaults (2026-10-11T14:00Z, 6-min cadence). ECCC incorporates US + Canadian
  radars (up to ~180).
- **Coverage (authoritative, verified by echo containment):** the
  `RADAR_COVERAGE_*.INV` styles fill areas with NO radar coverage —
  10147/10174 rain echoes fall OUTSIDE the INV-opaque area — so coverage =
  INV-transparent pixels. The default coverage style paints outlines only
  and is never used as a mask. Alpha-zero echoes are observations (dry),
  never coverage proof.
- **Precedence:** MRMS SeamlessHSR everywhere inside its effective domain
  (dry = valid, suppresses ECCC underneath — no duplicates) > ECCC
  rain/snow (max echo) outside it where covered > regional MRMS
  AK/HI/CARIB in the remaining gaps > OPERA/JMA > GFS model estimates >
  transparent. ECCC
  rates rank-mapped to the shared severity scale QUALITATIVELY
  (documented in legend/metadata; equal colors ≠ identical dBZ), with
  snow classes on the Snow/Sleet ramp. Radar-only composite: no cloud
  underlay, no GDPS fill (restorable in `_gdps_precip_fill`); GFS
  estimates are model output, never radar.
- **Refresh:** 300 s (MRMS 2-min, ECCC 6-min). Live build 2026-10-23
  (02:32Z, global canvas): MRMS CONUS 4 122 px + regional
  AK/HI/CARIB 849 px + ECCC 12 860 px (snow 1 494) + OPERA 22 144 px +
  GFS estimates rain/snow 265 581/115 567 px; NA canvas MRMS 12 296 px
  + regional 2 013 px + ECCC 47 104 px (snow 3 852) + OPERA 744 px.

## 24. NA air temperature — HRRR + RRFS-NA + GDPS (verified live 2026-10-11)

- **HRRR:** unchanged §8 source (CONUS/Alaska domain, TMP 2 m, hourly).
- **RRFS:** NOAA RRFSv1 (op. 2026-10-06; `https://gsl.noaa.gov/rrfs/`).
  NOMADS `com/rrfs/prod/` HTTPS directory/file fetches return 403 on
  2026-10-11, so the live parallel feed `com/rrfs/para/rrfs.YYYYMMDD/CC/`
  is used (verified 200): NA grid `rrfs.tCCz.2dfld.13km.f000.na.grib2`
  (4881×2961 rotated lat-lon) + `conus`/`ak` 3 km nests; `TMP:2 m above
  ground:anl` verified in `.idx`. Prod preferred when its HTTPS opens
  (code tries prod first). Hourly cycles.
- **GDPS fallback (required, verified gap):** RRFS-NA marks Central America
  land (San José, Panama: 312/312 and 843/843 pts = 9999) as missing, so
  ECCC GDPS 15 km `GDPS_15km_AirTemp_2m` (°C) via GeoMet WCS GetCoverage
  fills ONLY still-NaN cells (381,512 px on 2026-10-11, incl. Central
  America, Iqaluit, W. Greenland). Dataset:
  `https://open.canada.ca/data/en/dataset/c041e79a-914a-5a4e-a485-9cbc506195df`.
- **Guards added (`scripts/na_common.py`):** GRIB missing flags
  (9999/−9999/unphysical) → NaN (never 150°F oceans); pinhole fill radius 3
  (interior only, edges never extrapolated). Rendering identical to §8:
  K→°F, FIXED 5°F bands −60…150°F. Live build: 82.3% canvas valid;
  Toronto/Winnipeg/Edmonton/Whitehorse/Iqaluit/Nome/Nuuk/Mexico City/
  San José/Martinique all verified covered.

## 25. NA cloud cover — GOES-East/West full-disk + RRFS + (GDPS if needed)

- **Satellites (verified live 2026-10-11):** `ABI-L2-ACMF` full-disk Clear
  Sky Mask on `s3://noaa-goes19` (GOES-19/East) + `s3://noaa-goes18`
  (GOES-18/West), ~10-min FD scans, BCM gated DQF==0 → % per NA cell.
  CONUS (ACMC) never assumed to cover Canada. Lesson recorded: FD x/y
  scale/offset MUST come from each file's own attributes
  (∓0.151844 vs CONUS −0.101332/+0.128212) — fixed in
  `build_cloud_cover_na.fd_read_mask` after a degrees-scale southward
  misplacement was found and rebuilt.
- **Fallbacks:** RRFS `TCDC:entire atmosphere:anl` (%) where GOES invalid
  (70,354 px); GDPS `GDPS_15km_TotalCloudCover` held in reserve for
  verified remaining gaps (not needed on 2026-10-11). Missing satellite
  pixels never rendered as clear; clear (<1%) transparent per GL rule.
- **Refresh:** 300 s (satellite cadence) / model cadence for fill. Live
  build: 4.13M satellite + 70k model cells; all Canadian mainland sample
  points + Central America verified.

## 26. NA wind — GLWU + HRRR + RRFS-NA + GDPS (verified live 2026-10-11)

- **GLWU:** same §3–4 detection (UGRD surface `:anl:` stamp; shortNames
  u/v step 0 — same match rule as the GL wind layer) over Great Lakes
  water only (12,260 px, top precedence).
- **HRRR:** same 10 m U/V analysis as the GL wind layer (686,058 px).
- **RRFS-NA:** same para feed as §24 (`UGRD/VGRD:10 m above ground:anl`,
  452,374 px). **GDPS fallback (required, verified gap):** Central America
  (same RRFS gap as temperature) via WCS `GDPS_15km_WindSpeed_10m` (m/s) +
  `GDPS_15km_WindDir_10m` (met FROM degrees → toward-motion
  U=−spd·sin, V=−spd·cos; 456,824 px).
- **Conventions kept:** m/s→kt ×1.94384, WMO Beaufort 0–12, TOWARD arrows
  rasterized at NA-consistent density (55-px lattice), calm <0.5 m/s no
  arrow, one source per pixel (no duplicates), missing never calm.
- **Refresh:** 900 s. Live build: 79.0% canvas valid; Lake Michigan,
  Toronto, Edmonton, Whitehorse, Iqaluit, Mexico City, San José, Panama,
  Martinique verified.

## 27. NA coverage revision 2 (2026-10-12) — coastline mask, seamless merge

- **Shared coastline mask** (`assets/north_america_coastmask.{png,npy}`,
  built by `scripts/build_na_coastmask.py` from Natural Earth 50m land):
  every ocean cell within 100 statute miles (160.934 km, geodesic EDT in
  overlapping latitude bands with per-band cos(lat) sampling) of land is
  kept; beyond that a smoothstep feather (161→200 km) fades to
  transparent. No rectangular cuts: the edge follows every shoreline
  (verified transects off California/Newfoundland), covers Hawaii,
  Arctic islands, Caribbean, Central America, Greenland. ONE mask object
  (`scripts/na_common.load_coastmask`) multiplies overlay alpha in all
  four builders, and model fields are gated to it — identical edge on
  every gradient.
- **Seamless source merge** (`na_common.feather_merge`): precedence order
  kept, but within 12 px of a higher-priority domain's validity edge the
  two sources cross-fade linearly where both are valid — the HRRR/CONUS
  rectangle seam seen on 2026-10-11 is gone. Same treatment order in all
  builders: merge → despeckle (connected blobs < 4 px only; radar
  precipitation exempt) → NaN-aware display smoothing → coast gate.
  GRIB missing flags (9999/−9999/unphysical) → NaN before binning;
  pinhole fill runs in canvas space after binning.
- **Wind rendering parity:** `paint_wind_streamlets` imported unchanged
  from `build_wind` (RK2 streamlets, brightness = knots) + NA strategic
  kt labels (`paint_na_wind_labels`: 16 city anchors first, then
  data-seeded high-gradient extras in GL label style). Beaufort key rows,
  colors, and scale wording identical to the Great Lakes wind legend.
- **Temperature rendering parity:** raster uses `TEMP_SMOOTH_STOPS`
  gradient and `draw_banded_key` legend with `KEY_ZONES`, imported from
  `build_air_temperature` — same key, same scale text.
- GOES full-disk x/y scale/offset are read per-file (FD ∓0.151844 vs
  CONUS constants) after a degrees-scale misplacement was caught.

## 28. Strict country cutout for wind + air temperature (2026-10-12)

- User decision: North America ends at Mexico. Wind and air temperature
  use a strict country mask; precipitation and cloud cover keep the
  §27 coastline mask (broader radar/satellite footprint).
- **Land set** (`scripts/build_na_landmask.py`, Natural Earth 50m
  admin-0, `ADM0_A3`): USA (incl. Alaska + Hawaii), Canada, Mexico,
  Greenland, St. Pierre et Miquelon, and the Caribbean states
  (Cuba, Bahamas, Jamaica, Haiti, Dominican Republic, Puerto Rico,
  Cayman, Turks & Caicos, Virgin Islands, Antigua & Barbuda, Dominica,
  Grenada, St. Kitts & Nevis, St. Lucia, St. Vincent & Grenadines,
  Barbados, Trinidad & Tobago, Aruba, Curacao, Sint Maarten, Bermuda).
  Explicitly excluded: Guatemala, Belize, Honduras, El Salvador,
  Nicaragua, Costa Rica, Panama, Venezuela, Colombia, and all of
  Europe/Africa (their 100-mile ocean fringes painted by the old mask
  are gone).
- **Perfect border cut:** non-selected countries' LAND is forced to
  exactly 0 (the 100-mile ocean feather never bleeds across a land
  border); ocean keeps the shoreline-following 161→200 km feather.
  Verified by transect: Chiapas 205 → Guatemala 0 at the border line;
  Guatemala City / San Jose / Panama / Venezuela / mid-Atlantic all 0;
  Mexico City / S. Mexico / Toronto / Honolulu 205.
- Wired via `na_common.load_landmask()` in `build_wind_na.py` and
  `build_air_temperature_na.py` only (gate + alpha); all other
  builders untouched.

## 29. One-legend precipitation + original wind rules + island exclusions (2026-10-12)

- **Precipitation, one dBZ legend:** ECCC `RADAR_1KM_RRAI` (mm/h) and
  `RADAR_1KM_RSNO` (cm/h) are fetched in their documented 14-color styles
  (`Radar-Rain_14colors`, `Radar-Snow_14colors`, INTERPOLATION=TRUE);
  every rendered color inverts EXACTLY through the published ramp
  (colors extracted from the official GetLegendGraphic images) to its
  rate class, then to ESTIMATED dBZ equivalents via the NWS NEXRAD Z-R
  bridge (Z=300R^1.4; ECCC publishes rates, not reflectivity — its 14
  rain classes map to bins 0..7 and saturate near ~57 dBZ, so ECCC
  colors must never be read as measured dBZ). Snow classes (RSNO +
  SfcPrecipType 9/10/11) now render on the Snow/Sleet ramp of the
  two-ramp legend (§23); mixed/freezing rain stays on the Rain ramp.
  Precedence follows verified ECCC dynamic coverage (75% of CONUS
  included) with MRMS SeamlessHSR (measured dBZ -> the shared severity
  ramps; PrecipFlag snow) filling ECCC gaps. 10-px cross-fade rides the
  coverage edge.
- **Wind, original rules:** seed_step 20, ds 3.0, max 40 steps, font 7,
  label_every 2, extra_step 64 (verbatim `build_wind` parameters),
  max_labels scaled 260 -> 1200 for the larger land area; 16 NA city
  anchors first, then data-seeded high-gradient extras in GL label style.
- **Island exclusions (user polygon, southern Caribbean):** Trinidad &
  Tobago, Grenada, Aruba/Bonaire/Curaçao, Margarita/Coche/Cubagua, Los
  Roques removed from BOTH NA masks (`EXCLUDE_POLY` in
  `build_na_coastmask.carve_exclusions`); St. Vincent, Barbados,
  Martinique, Guadeloupe, Anguilla, Montserrat verified kept. French
  Caribbean (Martinique/Guadeloupe, single France record) kept via
  shapely clipping to a Caribbean box; AIA/VGB/MSR country codes added.
- **Bilinear GDPS:** `na_common.resample_wcs_to_canvas` (axis-order and
  NaN hardened) replaces nearest-binning for GDPS temperature and winds;
  Cuba now renders solid with a smooth 6-color gradient.

## 30. Worldwide precipitation expansion — source inventory (verified live 2026-10-15)

North American sources (§23: MRMS SeamlessHSR + ECCC
RRAI/RSNO/SfcPrecipType) are unchanged and keep top precedence. New
worldwide layers integrate around them with a per-run source registry
(`metadata.source_registry`).

### Integrated (tested end-to-end, in the live pipeline)
- **EUMETNET OPERA EU DBZH composite** (`scripts/precip_opera.py`):
  anonymous S3 listing + HTTPS fetch, no credentials,
  `s3.waw3-1.cloudferro.com/openradar-24h/YYYY/MM/DD/OPERA/COMP/OPERA@<ts>@0@DBZH.tiff`,
  5-min cadence, ~3.5 MB/file, 1 km LAEA (55N/10E), band 1 = dBZ
  (-9999000 = dry/undetect = valid, NaN = outside coverage), nearest-
  neighbour reproject to canvas (no invented intermediates). Echoes
  (>=5 dBZ) paint only where MRMS/ECCC have no coverage; type
  undifferentiated -> N0Q key. License CC BY 4.0
  (attributed "EUMETNET OPERA" in metadata/prov).
- **JMA Japan nowcast** (`scripts/precip_jma.py`): anonymous XYZ tile
  fetch, no credentials, 5-min cadence (analysis at validtime==
  basetime), z5 tiles (~0.044 deg/px, nearest-sampled). Opaque pixels =
  analyzed precipitation in JMA published mm/h classes 1/5/10/20/30/50
  (80+ color unobserved; nearest-match undercalls it, documented);
  transparent = none. Fixed radar-plausible box lon 122..148, lat 24..46
   (official domain wider; fringes ceded to GFS). Echoes paint only
   where MRMS/ECCC/OPERA have no coverage; JMA publishes no surface type
   here, so echoes stay on the Rain ramp via Z-R equivalents only.
   Attributed "Japan Meteorological Agency" in metadata/prov.
- **NOAA GFS 0.25° f000 analysis** (`scripts/precip_gfs.py`): NOMADS
  byte-range GRIB fetch (same pattern as RRFS), 6-hourly cycles, cached
  per cycle. PRATE (kg/m²/s -> mm/h) + categorical CSNOW/CRAIN/CFRZR/
  CICEP. Display threshold 1.0 mm/h + organized-systems QC (>=12
   cells). Painted ONLY in verified radar gaps (outside MRMS domain,
   ECCC coverage, OPERA coverage, JMA box), at the same uniform alpha as
   radar (205/255) so the layer is equally bright worldwide (the U.S.
   radar is the brightness reference); CSNOW/CICEP ->
   Snow/Sleet ramp, every other wet cell (CRAIN/CFRZR/untyped) -> Rain
   ramp. Always labeled estimates. Public domain. Config `model_fill:
   false` disables it.

### Snowfall finding
No single genuine global snowfall *radar* product was verified to
exist. Snow is color-coded only where a real type field is available:
MRMS PrecipFlag class 3 (CONUS + regional AK/HI/CARIB), ECCC
SfcPrecipType snow classes (NA), and GFS CSNOW/CICEP as labelled model
fill in verified radar gaps. RainViewer snow is a palette, not a
classification; SFR needs PDA access; OPERA exposes no type product
here, so OPERA/JMA echoes stay on the Rain ramp.

### Investigated but NOT integrated (with reason)
- **RainViewer**: API live and tested, but free terms cover personal/
  educational use (this project republishes publicly), max zoom 7,
  and its snow option is a palette, not classification.
- **ECMWF Open Data**: rate-limited our probes (HTTP 429) during the
  inventory; full-cube GRIB downloads are also too heavy and 6-hourly
  for a 5-min layer. GFS covers the model role instead.
- **NASA GPM IMERG**: requires NASA Earthdata credentials; not
  integrated (no anonymous access). Total precipitation alone is not
  a snowfall classifier in any case.
- **NOAA SFR (ATMS)**: confirmed real product, but no open HTTP
  endpoint found (PDA/CLASS-gated distribution).
- **JMA / KMA**: viewer-only web apps found; no open radar API
  verified (KMA radar APIs need portal keys/approval).
- **BoM (Australia)**: anonymous FTP PNGs verified live, but
  pre-rendered images with baked-in map backgrounds — compositing
  them means blending finished pictures (the failure mode we're
  removing). Deferred pending a values-based feed.
- **SMHI (Sweden)**: open API + documented dBZ decoding verified,
  but Sweden sits fully inside OPERA coverage — zero new geography
  for added complexity. Documented as backup.
- **REDEMET (Brazil) / SMN (Mexico) / MetService (NZ) / African
  services**: no open machine-readable radar feed verified;
  web viewers only. Regions stay transparent (honest gaps).
