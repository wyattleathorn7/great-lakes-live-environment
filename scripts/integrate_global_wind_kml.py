#!/usr/bin/env python3
"""Integrate Global Wind into the LIVE WIND KML at publish time.

The wind_na builder emits the live folder with two GroundOverlays:
"Global Coverage" (worldwide PNG) and "Great Lakes Basin Coverage".
When the site tree contains wind_global/loader.kml (the current Global
Wind generation, from the wind_global artifact or the live baseline),
this script replaces ONLY the Global Coverage GroundOverlay with a
NetworkLink to that stable loader URL. The dropdown format is preserved
exactly: Basin coverage is the default-visible coverage; Global
Coverage sits hidden in the same radio folder and is switched on by
hiding Basin and unhiding Global.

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


def _set_visibility(block, value):
    """Set (or insert) the <visibility> element of a KML feature block."""
    if re.search(r"<visibility>[01]</visibility>", block):
        return re.sub(r"<visibility>[01]</visibility>",
                      f"<visibility>{value}</visibility>", block, count=1)
    return re.sub(r"(<name>[^<]*</name>)",
                  rf"\1<visibility>{value}</visibility>", block, count=1)


def integrate(site_dir, base_url):
    """Patch the live KML in place. Returns a status string.

    Final form: Basin coverage is the default-visible overlay;
    Global Coverage is a hidden NetworkLink in the same radio folder,
    switched on by hiding Basin and unhiding Global.
    """
    live_path = os.path.join(site_dir, LIVE_REL)
    loader_path = os.path.join(site_dir, LOADER_REL)
    if not os.path.exists(loader_path):
        return "skipped: no wind_global/loader.kml (legacy KML unchanged)"
    if not os.path.exists(live_path):
        raise ValueError(f"live KML missing: {live_path}")
    text = open(live_path, encoding="utf-8").read()
    loader_href = base_url.rstrip("/") + "/wind_global/loader.kml"

    def basin_block(t):
        for m in OVERLAY_RE.finditer(t):
            nm = NAME_RE.search(m.group(0))
            if nm and nm.group(1).strip() == "Great Lakes Basin Coverage":
                return m
        return None

    basin = basin_block(text)
    if basin is None:
        raise ValueError("Basin coverage overlay not found (refusing to write)")
    # Normalize Basin to the default-visible coverage.
    basin_fixed = _set_visibility(basin.group(0), "1")
    if basin_fixed != basin.group(0):
        text = text[:basin.start()] + basin_fixed + text[basin.end():]

    # Already integrated: exact one Global NetworkLink to the loader,
    # normalized to hidden-by-default (Basin is the default coverage).
    integrated = re.findall(
        r"<NetworkLink>\s*<name>Global Coverage</name>.*?"
        r"<href>[^<]*/wind_global/loader\.kml</href>", text, re.S)
    if len(integrated) == 1 and not any(
            GLOBAL_NAME == (NAME_RE.search(m.group(0)).group(1).strip()
                            if NAME_RE.search(m.group(0)) else None)
            for m in OVERLAY_RE.finditer(text)):
        fixed = _set_visibility(integrated[0], "0")
        if fixed != integrated[0]:
            text = text.replace(integrated[0], fixed)
            with open(live_path, "w", encoding="utf-8") as f:
                f.write(text)
            return "normalized: Basin default on, Global default off"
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
    replacement = networklink_block(GLOBAL_NAME, loader_href, "0")
    new_text = text[:block.start()] + replacement + text[block.end():]
    if new_text.count("<name>Global Coverage</name>") != 1:
        raise ValueError("post-patch Global Coverage name count != 1")
    if "<name>Great Lakes Basin Coverage</name>" not in new_text:
        raise ValueError("post-patch Basin coverage missing (refusing to write)")
    with open(live_path, "w", encoding="utf-8") as f:
        f.write(new_text)
    return f"integrated: Global Coverage -> NetworkLink {loader_href} (hidden by default; Basin default)"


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
