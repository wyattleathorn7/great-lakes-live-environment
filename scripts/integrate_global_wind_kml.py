#!/usr/bin/env python3
"""Integrate Global Wind into the LIVE WIND KML at publish time.

The wind_na builder emits the live folder with two GroundOverlays:
"Global Coverage" (worldwide PNG) and "Great Lakes Basin Coverage".
When the site tree contains wind_global/loader.kml (the current Global
Wind generation, from the wind_global artifact or the live baseline),
this script replaces ONLY the Global Coverage GroundOverlay with a
NetworkLink to that stable loader URL, preserving the folder, the
Basin overlay, names, order and visibility semantics exactly:

    LIVE WIND -> Link -> Coverages -> Basin / Global

Idempotent (an already-integrated KML is left byte-identical) and
fail-closed: if the loader exists but the expected single Global
Coverage overlay is not found exactly once, the publish aborts before
deployment so the previous live site is preserved. If no loader exists
(pre-first-deploy publishes), the legacy KML is left untouched.

Exit 0 = integrated or correctly skipped; 1 = structural failure.
"""

import argparse
import os
import re
import sys

LIVE_REL = os.path.join("kml", "live", "North_America_Live_Wind.kml")
LOADER_REL = os.path.join("wind_global", "loader.kml")
GLOBAL_NAME = "Global Coverage"

OVERLAY_RE = re.compile(r"<GroundOverlay>.*?</GroundOverlay>", re.S)
NAME_RE = re.compile(r"<name>([^<]+)</name>")
VIS_RE = re.compile(r"<visibility>([^<]+)</visibility>")


def networklink_block(name, href, visibility="1", interval=900):
    return (
        "<NetworkLink>"
        f"<name>{name}</name>"
        f"<visibility>{visibility}</visibility>"
        "<Link>"
        f"<href>{href}</href>"
        "<refreshMode>onInterval</refreshMode>"
        f"<refreshInterval>{interval}</refreshInterval>"
        "</Link>"
        "</NetworkLink>")


def integrate(site_dir, base_url):
    """Patch the live KML in place. Returns a status string."""
    live_path = os.path.join(site_dir, LIVE_REL)
    loader_path = os.path.join(site_dir, LOADER_REL)
    if not os.path.exists(loader_path):
        return "skipped: no wind_global/loader.kml (legacy KML unchanged)"
    if not os.path.exists(live_path):
        raise ValueError(f"live KML missing: {live_path}")
    text = open(live_path, encoding="utf-8").read()
    loader_href = base_url.rstrip("/") + "/wind_global/loader.kml"
    # Already integrated: exact one Global NetworkLink to the loader.
    integrated = re.findall(
        r"<NetworkLink>\s*<name>Global Coverage</name>.*?"
        r"<href>[^<]*/wind_global/loader\.kml</href>", text, re.S)
    if len(integrated) == 1 and not any(
            GLOBAL_NAME == (NAME_RE.search(m.group(0)).group(1).strip()
                            if NAME_RE.search(m.group(0)) else None)
            for m in OVERLAY_RE.finditer(text)):
        return "already integrated (no-op)"
    matches = []
    for m in OVERLAY_RE.finditer(text):
        nm = NAME_RE.search(m.group(0))
        if nm and nm.group(1).strip() == GLOBAL_NAME:
            matches.append(m)
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one '{GLOBAL_NAME}' GroundOverlay, "
            f"found {len(matches)}; refusing to guess")
    block = matches[0]
    vis_m = VIS_RE.search(block.group(0))
    visibility = vis_m.group(1).strip() if vis_m else "1"
    replacement = networklink_block(GLOBAL_NAME, loader_href, visibility)
    new_text = text[:block.start()] + replacement + text[block.end():]
    if new_text.count("<name>Global Coverage</name>") != 1:
        raise ValueError("post-patch Global Coverage name count != 1")
    if "<name>Great Lakes Basin Coverage</name>" not in new_text:
        raise ValueError("post-patch Basin coverage missing (refusing to write)")
    with open(live_path, "w", encoding="utf-8") as f:
        f.write(new_text)
    return f"integrated: Global Coverage -> NetworkLink {loader_href}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="site")
    ap.add_argument("--base-url", required=True,
                    help="public Pages base URL of this repo")
    args = ap.parse_args(argv)
    try:
        status = integrate(args.site, args.base_url)
    except Exception as e:
        print(f"[integrate_global_wind] FAILED (fail-closed): {e}")
        return 1
    print(f"[integrate_global_wind] {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
