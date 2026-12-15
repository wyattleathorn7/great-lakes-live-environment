"""Shared map value-label rendering (font + halo).

Moved verbatim from build_water_temperature so every layer that prints values
on its raster uses the SAME face, size, color and outline as the LIVE WATER
TEMPERATURE numbers. Placement stays product-specific.
"""

import glob as _glob
import os


def value_label_font(size=7):
    """DejaVu Sans Mono Bold (same face as the wave/wind value labels)."""
    from PIL import ImageFont as _IF
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    try:
        import matplotlib as _mpl
        cands.append(os.path.join(os.path.dirname(_mpl.__file__),
                                  "mpl-data", "fonts", "ttf",
                                  "DejaVuSansMono-Bold.ttf"))
    except Exception:
        pass
    cands += _glob.glob("/System/Library/Fonts/Supplemental/DejaVuSansMono-Bold*.ttf")
    cands += _glob.glob(os.path.expanduser("~/Library/Fonts/DejaVuSansMono-Bold.ttf"))
    for path in cands:
        try:
            return _IF.truetype(path, size)
        except (OSError, IOError):
            continue
    from geospatial_utils import _legend_font
    return _legend_font(max(size, 8))


def draw_value_label(d, x, y, text, font):
    """White core + 1 px outline stroke (same as the wave/wind labels)."""
    d.text((x, y), text, font=font, fill=(255, 255, 255, 255),
           stroke_width=1, stroke_fill=(20, 20, 20, 235))
