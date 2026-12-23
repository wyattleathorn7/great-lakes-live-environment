#!/usr/bin/env python3
"""Fail if the LIVE WIND KML cache token does not match its metadata.

The KML carries one shared ``?v=`` token for every GroundOverlay. Each
overlay image directory has its own ``metadata.json`` with the token of
the build that produced that image. If the KML is older than the images
(for example because it was edited or published separately), Google Earth
keeps requesting a stale URL even though newer PNGs are already live.

This gate is product-specific to LIVE WIND. It derives the image
directory from each GroundOverlay href, reads that directory's metadata
token, and requires an exact match. It never rewrites anything.
"""

import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(REPO_ROOT, "site")
KML = os.path.join(SITE, "kml", "live", "North_America_Live_Wind.kml")


def main():
    if not os.path.exists(KML):
        print(f"FAIL: LIVE WIND KML missing: {KML}")
        return 1
    text = open(KML, encoding="utf-8").read()
    overlays = re.findall(r"<GroundOverlay>(.*?)</GroundOverlay>", text, re.S)
    if not overlays:
        print("FAIL: LIVE WIND KML has no GroundOverlay elements")
        return 1
    failures = []
    for block in overlays:
        name = re.search(r"<name>(.*?)</name>", block).group(1)
        href = re.search(r"<href>(.*?)</href>", block).group(1)
        token_match = re.search(r"[?&]v=([^&<\"]+)", href)
        if not token_match:
            failures.append(f"{name}: href has no ?v= cache token")
            continue
        token = token_match.group(1)
        path = href.split("?")[0].rstrip("/")
        image_dir = path.rsplit("/", 2)[-2]
        png = os.path.join(SITE, image_dir, "current.png")
        meta_path = os.path.join(SITE, image_dir, "metadata.json")
        if not os.path.exists(png):
            failures.append(f"{name}: referenced PNG missing: {png}")
            continue
        if not os.path.exists(meta_path):
            failures.append(f"{name}: metadata missing: {meta_path}")
            continue
        meta = json.load(open(meta_path, encoding="utf-8"))
        meta_token = meta.get("source_version") or ""
        status = "OK" if token == meta_token else "MISMATCH"
        print(f"{name}: KML {token[:28]}... | metadata "
              f"{meta_token[:28]}... | {status}")
        if token != meta_token:
            failures.append(
                f"{name}: KML token is not the metadata token for {image_dir}")
    if failures:
        print("\nLIVE WIND TOKEN CHECK FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("LIVE WIND TOKEN CHECK PASSED: every overlay token matches metadata")
    return 0


if __name__ == "__main__":
    sys.exit(main())
