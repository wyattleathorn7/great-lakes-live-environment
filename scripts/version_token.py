"""Cache-busting version token shared by rendering and persistence.

Lives in its own dependency-free module so every consumer -- the KML
generator, the builders and the fast-lane persistence validator -- applies
exactly the same normalization.  Never import the rendering stack just to
compare two tokens.
"""

from __future__ import annotations

import re


def source_token(raw):
    """Deterministic cache-buster for raster/KML URLs.

    Sanitized to [A-Za-z0-9._-]; everything else becomes '-'. The token
    MUST change if and only if the underlying source observation/cycle
    changes -- pass source ids (model cycle, observation date, content
    hash), never processing timestamps or random values.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "unknown")).strip("-") \
        or "unknown"
