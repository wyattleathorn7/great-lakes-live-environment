"""Deterministic required-asset contract for the published site tree.

Derived from the real 262-file site tree at e969145d and the existing
metadata contract, not from arbitrary rules:

* every directory that carries any product asset must carry
  ``current.png`` and ``metadata.json``;
* ``legend.png`` is required exactly when ``metadata.json`` declares
  ``legend_size`` (49 of 58 directories do; the three ``_global`` NA
  variants and several others legitimately have no legend);
* a present legend must match the declared ``legend_size``;
* ``current.png`` must be at least the smallest authoritative canvas in
  the project, 1800x1175 (config/great_lakes_bounds.json), so an unrelated
  1x1 PNG cannot satisfy a product raster requirement;
* ``provenance.png`` and other extra non-empty assets are optional and are
  validated by the general file checks instead of being rejected.

No product-specific exceptions are invented: the rules above reproduce the
existing tree exactly (verified by verify_site_integrity on the real site).
"""

from __future__ import annotations

from pathlib import Path

MIN_RASTER_SIZE = (1800, 1175)
PRODUCT_ASSETS = ("current.png", "legend.png", "metadata.json")
# Optional assets a product directory may carry on top of PRODUCT_ASSETS.
# ``provenance.png`` is written by the multi-satellite cloud mosaic as a
# per-pixel diagnostic: never referenced by KML, but a legitimate product
# asset that must survive persistence (it is validated like any other PNG).
OPTIONAL_PRODUCT_ASSETS = ("provenance.png",)

# Coverage directory suffixes published for the North American live
# gradients: the base directory plus the basin and global variants.
# Continental coverage was retired; its directories are legacy and must not
# re-enter the publishing contract.  build_kml owns the display set and the
# regression tests assert these two definitions agree.
NA_LIVE_COVERAGE_SUFFIXES = ("", "_basin", "_global")


def check_contract(site_root, seen, png_sizes, metadata):
    """Return [(relative_path, reason)] for contract violations.

    ``seen``      -- set of site-relative file paths found on disk
    ``png_sizes`` -- {site-relative path: (width, height)} for decoded PNGs
    ``metadata``  -- {site-relative directory: parsed metadata dict}
    """
    site_root = Path(site_root)
    failures = []
    directories = {Path(p).parent for p in seen if Path(p).name in PRODUCT_ASSETS}

    for directory in sorted(directories):
        rel_dir = directory.as_posix() if str(directory) != "." else ""
        prefix = f"{rel_dir}/" if rel_dir else ""

        for required in ("current.png", "metadata.json"):
            rel = prefix + required
            if rel not in seen:
                failures.append((rel, f"required product asset missing ({required})"))

        rel_png = prefix + "current.png"
        size = png_sizes.get(rel_png)
        if size is not None and (size[0] < MIN_RASTER_SIZE[0]
                                 or size[1] < MIN_RASTER_SIZE[1]):
            failures.append((rel_png,
                             f"raster {size[0]}x{size[1]} smaller than minimum "
                             f"{MIN_RASTER_SIZE[0]}x{MIN_RASTER_SIZE[1]}"))

        meta = metadata.get(rel_dir)
        if meta is None:
            continue
        legend_size = meta.get("legend_size")
        rel_legend = prefix + "legend.png"
        if legend_size is not None:
            if rel_legend not in seen:
                failures.append((rel_legend,
                                 "legend required by metadata legend_size"))
            elif png_sizes.get(rel_legend) != tuple(legend_size):
                failures.append((rel_legend,
                                 f"legend size {png_sizes.get(rel_legend)} "
                                 f"!= metadata legend_size {tuple(legend_size)}"))
    return failures
