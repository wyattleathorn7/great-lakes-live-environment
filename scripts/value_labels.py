"""Shared data-driven placement of numerical value labels on live gradients.

One implementation for every product. Candidate positions are derived from the
actual field (never fixed cities/stations/grid points): each coarse cell offers
its median-depth pixel plus, optionally, a real localized peak; quotas are
stratified by value ranges with sqrt(area) weighting; the least-represented
stratum is always filled farthest-first from every placed label. That spreads
readings across the whole extent, along long bands, across low/intermediate/
high ranges and into previously empty areas without clustering.

Products differ only through arguments: the value formatter (with its unit),
an optional water mask for land-only products (snow), the neighborhood-support
tolerance in that product's units, and density caps. Rendering always uses the
same font and halo as the water-temperature/snow labels (map_labels).
"""

import numpy as np
from map_labels import draw_value_label, value_label_font

LABEL_FONT_SIZE = 7


def format_with_unit(v, unit_label):
    """Value + unit text for a label, in the product's own display unit."""
    u = (unit_label or "").strip()
    if u == "%":
        return f"{v:.0f}%"
    if u in ("degF", "\u00b0F", "F"):
        return f"{round(v)}\u00b0F"
    if u == "AQI":
        return f"{round(v)} AQI"
    if u in ("W/m^2", "W/m\u00b2"):
        return f"{v:.0f} W/m\u00b2"
    return f"{round(v)} {u}".strip()


REF_CANVAS_AREA = 1800 * 1175


def density_cap(width, height, base=120, ref_area=REF_CANVAS_AREA):
    """Label budget proportional to the canvas area.

    Extended coverage is a geographic extension of the basin, not a reason
    to spread a fixed count thinner: a canvas with N times the area gets
    N times the budget, keeping the same labels-per-area density (and the
    same 60 px spacing) as the Great Lakes reference.
    """
    return max(base, int(round(base * float(width) * float(height) / ref_area)))


def _components(mask, factor=4):
    """Connected components of a boolean mask on a factor-downsampled grid
    (any hit), mapped back. Returns (labels_full, areas, boxes) with boxes as
    full-resolution (r0, r1, c0, c1)."""
    H, W = mask.shape
    h, w = (H + factor - 1) // factor, (W + factor - 1) // factor
    pad = np.zeros((h * factor, w * factor), bool)
    pad[:H, :W] = mask
    small = pad.reshape(h, factor, w, factor).any(axis=(1, 3))
    ys, xs = np.nonzero(small)
    parent = list(range(len(ys)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cell = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
    for i, (y, x) in enumerate(zip(ys, xs)):
        for dy, dx in ((0, 1), (1, 0)):
            j = cell.get((y + dy, x + dx))
            if j is not None:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    final = [find(i) for i in range(len(ys))]
    uniq = {r: k for k, r in enumerate(sorted(set(final)))}
    lab = np.full((h, w), -1, int)
    for i, (y, x) in enumerate(zip(ys, xs)):
        lab[y, x] = uniq[final[i]]
    full = np.repeat(np.repeat(lab, factor, 0), factor, 1)[:H, :W]
    areas, boxes = {}, {}
    for k in uniq.values():
        m = lab == k
        yy, xx = np.nonzero(m)
        areas[k] = int(m.sum()) * factor * factor
        boxes[k] = (yy.min() * factor, min(yy.max() * factor + factor, H),
                    xx.min() * factor, min(xx.max() * factor + factor, W))
    return full, areas, boxes


def place_value_labels(field, formatter, watermask=None, *, land_only=False,
                       max_labels=120, spacing_px=60, min_region_px=1200,
                       support_tol=1.0, cell=36, strata_floor=5.0,
                       font_size=LABEL_FONT_SIZE, peak_extra=True):
    """Return [(row, col, text, value)] for a 2D field of display-unit values.

    field: 2D array, NaN = no data. formatter(value) -> text or None.
    land_only: requires watermask (0..1 or 0..255) and keeps boxes on land.
    support_tol: max value minus 15x15 neighborhood mean (same units).
    """
    H, W = field.shape
    ok = np.isfinite(field)
    if not ok.any():
        return []
    water = None
    if land_only:
        water = np.asarray(watermask, dtype=float)
        if water.max() > 1.0:
            water = water / 255.0
    font = value_label_font(font_size)
    from PIL import Image as _Im, ImageDraw as _ID
    _d = _ID.Draw(_Im.new("RGBA", (8, 8)))
    th = font_size + 4
    placed, out = [], []

    # Local support: never advertise a lone spike. A broad peak/plateau
    # differs from its window mean by ~0; an isolated cell by more.
    rad = 7

    def _box(x):
        xp = np.pad(x, rad, mode="constant")
        S = np.cumsum(np.cumsum(xp, 0), 1)
        S = np.pad(S, ((1, 0), (1, 0)))
        return (S[2*rad+1:2*rad+1+H, 2*rad+1:2*rad+1+W]
                - S[0:H, 2*rad+1:2*rad+1+W]
                - S[2*rad+1:2*rad+1+H, 0:W] + S[0:H, 0:W])

    with np.errstate(invalid="ignore", divide="ignore"):
        _nb = _box(ok.astype(float))
        _lmean = _box(np.where(ok, field, 0.0)) / np.where(_nb > 0, _nb, np.nan)
    support = ok & np.isfinite(_lmean) & ((field - _lmean) <= support_tol)

    def _fits(r, c):
        if not ok[r, c]:
            return None
        text = formatter(field[r, c])
        if text is None or not support[r, c]:
            return None
        tw = _d.textlength(text, font=font)
        x, y = c - tw / 2, r - th / 2
        if not (2 <= x < W - tw - 2 and 2 <= y < H - th - 2):
            return None
        for (a0, b0, a1, b1, _cx, _cy) in placed:
            if not (x + tw + 2 < a0 or x - 2 > a1 or y + th + 2 < b0 or y - 2 > b1):
                return None
            if (_cx - c) ** 2 + (_cy - r) ** 2 < spacing_px ** 2:
                return None

        def _box_ok(xa, ya, xb, yb, strict_zero=False):
            xa, ya = max(int(xa) - 1, 0), max(int(ya) - 1, 0)
            xb, yb = min(int(xb) + 1, W), min(int(yb) + 1, H)
            blk = water[ya:yb, xa:xb]
            if blk.size == 0:
                return False
            return blk.max() == 0 if strict_zero else blk.max() <= 127 / 255

        if land_only:
            if not _box_ok(x, y, x + tw, y + th):
                return None
            if not _box_ok(x, y, x + tw, y + th, strict_zero=True):
                moved = None
                for dy in (-6, 6, -12, 12, -18, 18, -24, 24):
                    for dx in (-6, 6, -12, 12, -18, 18, -24, 24):
                        rr, cc = r + dy, c + dx
                        if not (0 <= rr < H and 0 <= cc < W) or not ok[rr, cc]:
                            continue
                        if _box_ok(x + dx, y + dy, x + dx + tw, y + dy + th,
                                   strict_zero=True):
                            moved = (rr, cc)
                            break
                    if moved:
                        break
                if not moved:
                    return None
                r, c = moved
                text = formatter(field[r, c])
                if text is None:
                    return None
                tw = _d.textlength(text, font=font)
                x, y = c - tw / 2, r - th / 2
            # Re-validate the FINAL box (text width may have changed).
            if not _box_ok(x, y, x + tw, y + th):
                return None
        return text, x, y, tw

    def _try(r, c):
        if len(out) >= max_labels:
            return False
        got = _fits(int(r), int(c))
        if not got:
            return False
        text, x, y, tw = got
        out.append((int(r), int(c), text, float(field[r, c])))
        placed.append((x, y, x + tw, y + th, c, r))
        return True

    labels, areas, boxes = _components(ok)
    for k in sorted(areas, key=lambda q: -areas[q]):
        if areas[k] < min_region_px:
            continue
        r0, r1, c0, c1 = boxes[k]
        sub = labels[r0:r1, c0:c1] == k
        sup = support[r0:r1, c0:c1]
        pool = np.where(sub & sup, field[r0:r1, c0:c1], np.nan)
        if not np.isfinite(pool).any():
            pool = np.where(sub, field[r0:r1, c0:c1], np.nan)
        med = float(np.nanmedian(pool))
        r, c = np.unravel_index(int(np.nanargmin(np.abs(pool - med))), pool.shape)
        if not _try(r0 + r, c0 + c):
            ys, xs = np.nonzero(sub)
            pick = np.linspace(0, ys.size - 1, min(40, ys.size)).astype(int)
            for i in pick:
                if _try(r0 + ys[i], c0 + xs[i]):
                    break

    # ---- stratified farthest-first fill ----
    cands = []
    for r0 in range(0, H, cell):
        for c0 in range(0, W, cell):
            block = field[r0:r0 + cell, c0:c0 + cell]
            bsup = support[r0:r0 + cell, c0:c0 + cell]
            if not (np.isfinite(block) & bsup).any():
                continue
            vals = block[bsup & np.isfinite(block)]
            med = float(np.median(vals))
            flat = np.where(bsup, np.abs(block - med), np.inf)
            rr, cc = np.unravel_index(int(np.argmin(flat)), flat.shape)
            cands.append((r0 + rr, c0 + cc, float(block[rr, cc])))
            if peak_extra:
                mx = np.where(bsup, block, -np.inf)
                rr2, cc2 = np.unravel_index(int(np.argmax(mx)), mx.shape)
                if float(block[rr2, cc2]) - med > support_tol:
                    cands.append((r0 + rr2, c0 + cc2, float(block[rr2, cc2])))
    # Strata come from the field; quotas follow sqrt(area) with a floor so
    # rare ranges keep readings. Least-represented stratum first, and within
    # it the candidate farthest from every placed label.
    _fin = field[ok]
    edges = np.nanpercentile(_fin, [1, 5, 15, 30, 50, 70, 85, 95, 99])
    n_strata = len(edges) + 1
    counts, _ = np.histogram(_fin, bins=np.concatenate([[-np.inf], edges, [np.inf]]))
    target = np.maximum(np.sqrt(counts), strata_floor)
    placed_by = np.zeros(n_strata, int)

    def _stratum(v):
        return int(np.searchsorted(edges, v))

    for _r, _c, _t, _v in out:
        placed_by[_stratum(_v)] += 1
    alive = list(cands)
    while len(out) < max_labels and alive:
        score = (placed_by + 1.0) / np.maximum(target, 1.0)
        pool = None
        for s in np.argsort(score):
            pool = [q for q in alive if _stratum(q[2]) == s]
            if pool:
                break
        if not pool:
            break

        def _mind(q):
            if not placed:
                return 1e18
            return min((q[0] - cy) ** 2 + (q[1] - cx) ** 2
                       for (_, _, _, _, cx, cy) in placed)

        q = max(pool, key=_mind)
        alive.remove(q)
        if _try(q[0], q[1]):
            placed_by[_stratum(out[-1][3])] += 1
    return out


def draw_value_labels(rgba, labels, font_size=LABEL_FONT_SIZE):
    """Paint labels with the shared font/halo; no product-specific styling."""
    from PIL import Image as _Im, ImageDraw as _ID
    font = value_label_font(font_size)
    th = font_size + 4
    img = _Im.fromarray(rgba, mode="RGBA")
    d = _ID.Draw(img)
    for r, c, text, _v in labels:
        tw = d.textlength(text, font=font)
        draw_value_label(d, c - tw / 2, r - th / 2, text, font)
    return np.array(img)
