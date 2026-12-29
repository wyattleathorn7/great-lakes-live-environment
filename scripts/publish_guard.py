#!/usr/bin/env python3
"""Publish freshness guard: block a Pages deploy that would move a product
backwards in time.

Two deploy lanes write the same Pages site -- the every-5-minute "Fast
live refresh" (deploys directly, never commits) and the hourly/half-
hourly main workflow (commits + deploys the full site). Merge-lane
content can therefore be older than what Pages is currently serving.

The authoritative ordering comes from the committed repository ledger
(``output/state/publish_ledger.json``, see publish_ledger.py): a candidate
that is provably older than the last accepted repository state is blocked.
The live Pages readback is advisory only: when it is readable and newer it
still blocks a regression, but an empty, malformed or unavailable response
is reported as an availability problem and never deadlocks publishing.

Exit codes: 0 = safe, 1 = stale / unverifiable candidate (block), 2 = usage
error.
"""

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import publish_ledger
from remote_content import validate_json_bytes

UA = {"User-Agent": "great-lakes-live-environment publish-guard/1"}

# Dir families the fast-refresh lane owns (cloud + precipitation, all
# coverage variants). The guard compares exactly what the merge lane
# could regress: these eight directories.
FAST_FAMILIES = [f"cloud_cover_na{s}" for s in ("", "_basin", "_global")] + \
                [f"precipitation_na{s}" for s in ("", "_basin", "_global")]

# Site KMLs that must travel with each fast-lane family when a newer live
# layer is carried forward; otherwise the deployed KML would keep pointing
# at an older cache-buster token.
FAST_KMLS = {
    "cloud_cover_na": ("North_America_Live_Cloud_Cover.kml",),
    "precipitation_na": ("North_America_Live_Precipitation.kml",),
}
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".carry.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _png_ok(data):
    return bool(data) and len(data) > len(PNG_SIG) and data.startswith(PNG_SIG)


def _kml_ok(data):
    if not data:
        return False
    return (b"<kml" in data and b"<GroundOverlay>" in data
            and b"REPLACE-" not in data)


def _carry_forward_fast_live(base, site, product, threshold_min):
    """Replace a stale fast-lane candidate with the newer verified live copy.

    Returns True when files were carried forward. Any fetch/validation
    failure leaves the candidate untouched so the guard fails closed.
    """
    live_meta = _fetch_json(f"{base}{product}/metadata.json")
    if not live_meta:
        return False
    cand_path = Path(site) / product / "metadata.json"
    try:
        with open(cand_path, "r") as stream:
            c_meta = json.load(stream)
    except Exception:
        return False
    if live_meta.get("source_version") == c_meta.get("source_version"):
        return False
    live_ts, cand_ts = _ts(live_meta), _ts(c_meta)
    if live_ts is None or cand_ts is None:
        return False
    if (live_ts - cand_ts).total_seconds() / 60.0 <= threshold_min:
        return False

    # Fetch and validate everything in memory first: all-or-nothing.
    payloads = {}
    deletions = []
    for fname in _sync_files_for_directory(product, product):
        try:
            data = _fetch_bytes(f"{base}{product}/{fname}", timeout=60)
        except Exception as exc:
            print(f"[{product}] carry-forward skipped: {fname} unavailable "
                  f"({type(exc).__name__}: {exc})")
            return False
        if data is None:
            if fname == "provenance.png":
                # Live has no diagnostic; drop a stale candidate copy.
                deletions.append(Path(site) / product / fname)
                continue
            print(f"[{product}] carry-forward skipped: live {fname} 404")
            return False
        if fname == "metadata.json":
            try:
                validate_json_bytes(data, what=fname, require_object=True)
            except Exception as exc:
                print(f"[{product}] carry-forward skipped: live metadata "
                      f"invalid ({exc})")
                return False
        elif fname.endswith(".png") and not _png_ok(data):
            print(f"[{product}] carry-forward skipped: live {fname} is not "
                  f"a valid PNG")
            return False
        payloads[Path(site) / product / fname] = data

    root = product[:-len("_basin")] if product.endswith("_basin") \
        else product[:-len("_global")] if product.endswith("_global") \
        else product
    for kml in FAST_KMLS.get(root, ()):
        for rel in (f"kml/{kml}", f"kml/live/{kml}"):
            try:
                data = _fetch_bytes(f"{base}{rel}", timeout=60)
            except Exception as exc:
                print(f"[{product}] carry-forward skipped: live {rel} "
                      f"unavailable ({type(exc).__name__}: {exc})")
                return False
            if data is None or not _kml_ok(data):
                print(f"[{product}] carry-forward skipped: live {rel} "
                      f"missing or invalid")
                return False
            payloads[Path(site) / rel] = data

    # Write metadata LAST so an interrupted write leaves the older (guard-
    # blocking) metadata in place, never new metadata with an old raster.
    ordered = sorted(payloads.items(),
                     key=lambda item: item[0].name == "metadata.json")
    originals = {}
    for path, _ in ordered:
        originals[path] = path.read_bytes() if path.is_file() else None
    for path in deletions:
        if path.is_file():
            originals.setdefault(path, path.read_bytes())
    try:
        for path in deletions:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        for path, data in ordered:
            _write_atomic(path, data)
        for path, data in ordered:
            if path.read_bytes() != data:
                raise OSError(f"post-write verification failed for {path}")
    except Exception as exc:
        # Roll back every touched file so the guard sees the untouched
        # (older) candidate and fails closed.
        for path, original in originals.items():
            try:
                if original is None:
                    if path.is_file():
                        path.unlink()
                else:
                    _write_atomic(path, original)
            except Exception:
                pass
        print(f"[{product}] carry-forward aborted and rolled back: "
              f"{type(exc).__name__}: {exc}")
        return False
    print(f"[{product}] CARRIED FORWARD newer live layer "
          f"(live {live_ts:%Y-%m-%d %H:%M} > candidate "
          f"{cand_ts:%Y-%m-%d %H:%M} UTC)")
    return True


def _sync_files_for_directory(root, directory):
    """Return the Pages files actually emitted for this product directory.

    The cloud-cover builder emits one optional provenance diagnostic at the
    root directory only. Coverage variants do not contain it, and the
    precipitation builder does not emit a provenance PNG at all. Asking
    Pages for these absent diagnostic paths can return a CDN 503 and
    unnecessarily block otherwise valid live-layer publication.
    """
    files = ("metadata.json", "current.png", "legend.png")
    if root == "cloud_cover_na" and directory == root:
        return files + ("provenance.png",)
    return files


def _ts(meta):
    """Best-effort freshness extraction from a metadata dict.

    Prefers observation_time_utc ("2026-11-02 00:40 UTC"); falls back to
    timestamps embedded in source_version / source_id tokens (formats
    "YYYYMMDD-HHMM" and "YYYYMMDDTHHMM"). Returns a datetime or None.
    """
    o = meta.get("observation_time_utc")
    if isinstance(o, str):
        m = re.match(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})", o)
        if m:
            return dt.datetime.strptime(m.group(1) + " " + m.group(2),
                                        "%Y-%m-%d %H:%M")
    for k in ("source_version", "source_id"):
        v = meta.get(k)
        if not isinstance(v, str):
            continue
        m = (re.search(r"(\d{8})T(\d{4})", v)
             or re.search(r"(\d{8})-(\d{4})", v))
        if m:
            return dt.datetime.strptime(m.group(1) + " " + m.group(2),
                                        "%Y%m%d %H%M")
    return None


RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _request_bytes(url, timeout):
    """Fetch a URL with bounded retries for transient Pages/CDN failures.

    A brief Pages 503 must not strand otherwise successful product updates.
    Permanent HTTP errors (except 404, which means "not deployed yet") still
    fail immediately; after the retry budget, callers fail closed as before.
    """
    req = urllib.request.Request(url, headers=UA)
    last_error = None
    # Pages/CDN 503s can outlast a short retry window. Keep the guard
    # fail-closed, but allow a longer bounded recovery window before blocking
    # deployment. No files are skipped or downgraded on failure.
    max_attempts = 8
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code not in RETRYABLE_HTTP_STATUS:
                raise
            last_error = exc
            retry_after = (exc.headers.get("Retry-After")
                           if exc.headers is not None else None)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            retry_after = None

        if attempt == max_attempts - 1:
            break
        # A numeric Retry-After of 0 must not collapse all retries to
        # one-second polling. Exponential backoff is the minimum wait; a
        # larger server hint is honored up to the bounded 30-second cap.
        try:
            server_delay = float(retry_after) if retry_after is not None else 0.0
        except (TypeError, ValueError):
            server_delay = 0.0
        delay = max(2 ** attempt, server_delay)
        delay = max(1.0, min(delay, 30.0))
        print(f"[publish-guard] transient fetch error for {url}: "
              f"{last_error}; retry {attempt + 1}/{max_attempts - 1} in {delay:.0f}s",
              flush=True)
        time.sleep(delay)

    raise last_error


def _fetch_json(url, timeout=30):
    """Fetch JSON without ever trusting an empty or non-JSON 200 response."""
    body = _request_bytes(url, timeout)
    if body is None:
        return None
    return validate_json_bytes(body, what=url, require_object=True)


def _fetch_bytes(url, timeout=60):
    return _request_bytes(url, timeout)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True,
                   help="Pages base URL, e.g. https://owner.github.io/repo")
    p.add_argument("--site", default="site", help="candidate site tree")
    p.add_argument("--threshold-min", type=int, default=20,
                   help="block if candidate is staler than live by more "
                        "than this many minutes (default 20)")
    p.add_argument("--product", action="append", default=None,
                   help="product directory under site/ (repeatable; "
                        "defaults to the fast-refresh families)")
    p.add_argument("--ledger", default=publish_ledger.DEFAULT_LEDGER,
                   help="repository-authoritative publish ledger")
    p.add_argument("--all-products", action="store_true",
                   help="ledger-check every product in the ledger; live "
                        "advisory remains limited to the fast families")
    p.add_argument("--no-live", action="store_true",
                   help="skip the advisory live Pages readback")
    p.add_argument("--carry-forward-fast-live", action="store_true",
                   help="replace fast-lane candidates that are older than the "
                        "live Pages copy with the verified newer live files")
    a = p.parse_args()
    products = a.product or FAST_FAMILIES

    base = a.base.rstrip("/") + "/"
    if a.carry_forward_fast_live:
        for product in FAST_FAMILIES:
            try:
                _carry_forward_fast_live(base, a.site, product,
                                         a.threshold_min)
            except Exception as exc:
                print(f"[{product}] carry-forward error (candidate "
                      f"unchanged): {type(exc).__name__}: {exc}")
    try:
        ledger = publish_ledger.load(a.ledger)
    except (OSError, ValueError) as exc:
        print(f"ledger unreadable: {exc}")
        return 1
    ledger_products = (sorted(ledger["products"]) or products) \
        if a.all_products else products

    stale = []
    unverifiable = []
    for product in ledger_products:
        cand = f"{a.site}/{product}/metadata.json"
        try:
            with open(cand, "r") as f:
                c_meta = json.load(f)
        except FileNotFoundError:
            if (Path(a.site) / product).exists() or product in ledger["products"]:
                print(f"[{product}] candidate metadata missing")
                unverifiable.append(product)
            continue
        except Exception as e:
            print(f"[{product}] candidate metadata unreadable: {e}")
            unverifiable.append(product)
            continue

        # Repository ledger is the authority: live Pages is never consulted
        # to decide whether the repository candidate is acceptable.
        accepted = ledger["products"].get(product)
        if accepted is not None:
            try:
                entry = publish_ledger.capture_entry(cand)
            except (OSError, ValueError) as exc:
                print(f"[{product}] candidate state unreadable: {exc}")
                unverifiable.append(product)
                continue
            reason = publish_ledger.check_entry(accepted, entry)
            if reason:
                stale.append((product, reason))
                continue

        # Advisory only: a readable, newer live layer is still protected,
        # but an unavailable CDN must never deadlock publishing.
        if a.no_live or product not in FAST_FAMILIES:
            continue
        try:
            live_meta = _fetch_json(f"{base}{product}/metadata.json")
        except Exception as e:
            print(f"[{product}] live Pages unavailable "
                  f"({type(e).__name__}: {e}); repository ledger is authoritative")
            continue
        if not live_meta:
            continue   # nothing deployed yet, or empty live object
        if (live_meta.get("source_version")
                and live_meta.get("source_version")
                == c_meta.get("source_version")):
            continue   # identical content
        live_ts, cand_ts = _ts(live_meta), _ts(c_meta)
        if live_ts is None or cand_ts is None:
            print(f"[{product}] WARN: could not parse freshness "
                  f"(candidate={cand_ts}, live={live_ts}); allowing")
            continue
        delta_min = (live_ts - cand_ts).total_seconds() / 60.0
        if delta_min > a.threshold_min:
            stale.append((product,
                          f"candidate {cand_ts:%Y-%m-%d %H:%M} is "
                          f"{delta_min:.0f} min behind live "
                          f"{live_ts:%Y-%m-%d %H:%M} UTC"))
        else:
            print(f"[{product}] ok: candidate {cand_ts:%Y-%m-%d %H:%M} "
                  f"vs live {live_ts:%Y-%m-%d %H:%M}")

    for product, reason in stale:
        print(f"[{product}] STALE: {reason}")
    if unverifiable:
        for p2 in unverifiable:
            print(f"[{p2}] could not verify; blocking (fail closed)")
        return 1
    if stale:
        print(f"BLOCKED publish: {len(stale)} product(s) would regress; "
              f"deploy nothing, retry on the next cycle.")
        return 1
    print("publish guard: safe.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
