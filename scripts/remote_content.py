"""Validation helpers for remote or on-disk content before it is trusted.

These are pure byte-level validators: they never touch the filesystem and
never replace anything.  Callers must validate *first*, then (if they are
allowed to persist anything at all) write atomically.

The helpers intentionally reject the failure modes that GitHub Pages has
produced in practice: empty 200 responses, HTML/error pages served with a
200 status, truncated images and malformed JSON/KML.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET

MAX_SNIFF = 512

# Fields every product metadata.json in this repository carries (verified
# against all 58 metadata files at commit e969145d).
REQUIRED_METADATA_FIELDS = (
    "product",
    "title",
    "source_version",
    "data_time_utc",
    "processing_time_utc",
)


class InvalidRemoteContent(ValueError):
    """Raised when fetched or local content fails validation."""


def _check_nonempty(data, what):
    if data is None:
        raise InvalidRemoteContent(f"{what}: no response body")
    if not data:
        raise InvalidRemoteContent(f"{what}: empty response body")


def _looks_like_html(data):
    head = data[:MAX_SNIFF].lstrip().lower()
    return (
        head.startswith(b"<!doctype html")
        or head.startswith(b"<html")
        or b"<head" in head[:200]
        or b"<body" in head[:200]
    )


def validate_json_bytes(data, *, what="JSON", require_object=False):
    """Return the decoded JSON value or raise InvalidRemoteContent."""
    _check_nonempty(data, what)
    if _looks_like_html(data):
        raise InvalidRemoteContent(
            f"{what}: received an HTML/error page instead of JSON")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidRemoteContent(f"{what}: not valid UTF-8: {exc}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidRemoteContent(f"{what}: malformed JSON: {exc}") from exc
    if require_object and not isinstance(value, dict):
        raise InvalidRemoteContent(
            f"{what}: expected a JSON object, got {type(value).__name__}")
    return value


def validate_metadata_json_bytes(data, *, what="metadata.json"):
    """Validate product metadata structure and required fields."""
    value = validate_json_bytes(data, what=what, require_object=True)
    for field in REQUIRED_METADATA_FIELDS:
        item = value.get(field)
        if not isinstance(item, str) or not item.strip():
            raise InvalidRemoteContent(
                f"{what}: missing or non-string required field {field!r}")
    legend = value.get("legend_size")
    if legend is not None:
        if (not isinstance(legend, (list, tuple)) or len(legend) != 2
                or not all(isinstance(v, int) and v > 0 for v in legend)):
            raise InvalidRemoteContent(
                f"{what}: legend_size must be two positive integers")
    return value


def validate_kml_bytes(data, *, what="KML"):
    """Return the parsed KML root element or raise InvalidRemoteContent."""
    _check_nonempty(data, what)
    if _looks_like_html(data):
        raise InvalidRemoteContent(
            f"{what}: received an HTML/error page instead of KML")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise InvalidRemoteContent(f"{what}: malformed KML/XML: {exc}") from exc


def validate_png_bytes(data, *, what="PNG"):
    """Fully decode a PNG and return its (width, height) or raise."""
    _check_nonempty(data, what)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise InvalidRemoteContent(f"{what}: missing PNG signature")
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - pillow is a hard dep
        raise InvalidRemoteContent(f"{what}: Pillow unavailable: {exc}") from exc
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                raise InvalidRemoteContent(
                    f"{what}: non-positive image dimensions")
            return image.size
    except InvalidRemoteContent:
        raise
    except Exception as exc:  # Pillow raises many exception types
        raise InvalidRemoteContent(f"{what}: undecodable PNG: {exc}") from exc
