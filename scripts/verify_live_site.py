#!/usr/bin/env python3
"""Verify the served Pages site against the repository payload manifest.

The repository manifest is the authority; the live site is only the object
under test.  Every expected file is downloaded completely, checked for byte
length, content validity and SHA-256, and reported.  Downloaded live content
is never written into the repository.

Identity: the verifier refuses to run unless the deployment state records the
same payload manifest it is testing, has no pending/ambiguous intent, and (if
requested) matches the expected source commit.

Usage:
    python scripts/verify_live_site.py \
        --base-url https://wyattleathorn7.github.io/great-lakes-live-environment \
        --site site --deployment-state deployment_state.json \
        [--source-commit SHA] [--report report.json] [--live-paths FILE]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import posixpath
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from deployment_state import (canonical_payload, load as load_state,
                              payload_manifest)
from remote_content import (InvalidRemoteContent, validate_json_bytes,
                            validate_kml_bytes, validate_metadata_json_bytes,
                            validate_png_bytes)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
ALLOWED_EMPTY = {".nojekyll", ".gitkeep"}
# GitHub Pages control files: present in the deployed artifact but never
# served as HTTP resources. Only these exact names are exempt, and only from
# HTTP-serving classification -- their artifact entry is still checked.
PAGES_CONTROL_FILES = {".nojekyll"}
CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")
UNSATISFIED_RANGE_RE = re.compile(r"^bytes \*/(\d+)$")
UA = "great-lakes-live-environment live-verify/1"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def identity_manifest_sha(files):
    """Composite SHA-256 with the zero-byte .nojekyll marker reconstructed.

    The uploaded Pages artifact omits the marker and the live origin returns
    404 for it, while recorded payload manifests were computed from the
    repository tree where it exists as an empty file.  Re-adding exactly that
    known entry keeps the identity check a strict composite equality: every
    other path, size and SHA-256 must still match the recorded deployment.
    """
    entries = [(entry["path"], entry["bytes"], entry["sha256"])
               for entry in files if entry["path"] != ".nojekyll"]
    entries.append((".nojekyll", 0, EMPTY_SHA256))
    return canonical_payload(entries)[1]


def _looks_like_html(body):
    head = body[:512].lstrip().lower()
    return (head.startswith(b"<!doctype html") or head.startswith(b"<html")
            or b"<head" in head[:200] or b"<body" in head[:200])


def fetch(url, *, headers=None, timeout=60, max_attempts=4, sleep=time.sleep):
    """Return (status, headers, body). Retries only 429/5xx and transport errors."""
    request = urllib.request.Request(url, headers={"User-Agent": UA,
                                                   **(headers or {})})
    last_error = None
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS:
                return exc.code, exc.headers, b""
            last_error = exc
            if attempt == max_attempts - 1:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after else 2 ** attempt
            except (TypeError, ValueError):
                delay = 2 ** attempt
            sleep(max(1.0, min(30.0, delay)))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break
            sleep(min(30.0, 2 ** attempt))
    raise last_error


def _validate_content(path, body):
    suffix = Path(path).suffix.lower()
    if suffix == ".png":
        validate_png_bytes(body, what=path)
    elif suffix == ".kml":
        validate_kml_bytes(body, what=path)
    elif suffix == ".json":
        if Path(path).name == "metadata.json":
            validate_metadata_json_bytes(body, what=path)
        else:
            validate_json_bytes(body, what=path)


def verify_asset(base_url, expected, *, fetch=fetch, timeout=60,
                 max_attempts=4, sleep=time.sleep):
    path = expected["path"]
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", path)
    # A content-addressed query key prevents a Pages/CDN edge from serving a
    # cached prior deployment while the verifier is checking the new manifest.
    # The expected digest is stable across retries and changes on every real
    # content update; integrity is still proven by the downloaded body hash.
    parsed = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query.append(("__live_verify", expected["sha256"] + "-" + str(time.time_ns())))
    url = urllib.parse.urlunsplit((
        parsed.scheme, parsed.netloc, parsed.path,
        urllib.parse.urlencode(query), parsed.fragment))
    record = {"path": path, "url": url,
              "expected_bytes": expected["bytes"],
              "expected_sha256": expected["sha256"],
              "actual_bytes": None, "actual_sha256": None,
              "http_status": None, "status": "unknown", "reason": ""}
    control = posixpath.normpath(path) in PAGES_CONTROL_FILES
    if control and expected["bytes"] != 0:
        record.update(status="malformed",
                      reason="Pages control file must be zero bytes")
        return record
    try:
        status, headers, body = fetch(
            url, headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            timeout=timeout, max_attempts=max_attempts, sleep=sleep)
    except Exception as exc:  # noqa: BLE001 - transport failure is not success
        record.update(status="http_error",
                      reason=f"request failed: {type(exc).__name__}: {exc}")
        return record
    record["http_status"] = status
    if control:
        if status == 404:
            record.update(status="not_applicable",
                          reason="GitHub Pages control file is not served over HTTP")
        elif status >= 400:
            record.update(status="http_error", reason=f"HTTP {status}")
        elif body:
            record.update(status="malformed",
                          reason="Pages control file must be empty")
        else:
            record.update(status="not_applicable", actual_bytes=0,
                          reason="control file present; excluded from served assets")
        return record
    if status == 404:
        record.update(status="missing", reason="HTTP 404")
        return record
    if status >= 400:
        record.update(status="http_error", reason=f"HTTP {status}")
        return record
    size = len(body)
    digest = hashlib.sha256(body).hexdigest()
    record.update(actual_bytes=size, actual_sha256=digest,
                  content_type=headers.get("Content-Type") if headers else None)
    if _looks_like_html(body) and Path(path).suffix.lower() not in (".html", ".htm"):
        record.update(status="html_error",
                      reason="HTML/error page served for a non-HTML asset")
        return record
    if (size == 0 and expected["bytes"] > 0
            and Path(path).name not in ALLOWED_EMPTY):
        record.update(status="zero_byte", reason="empty body")
        return record
    if size < expected["bytes"]:
        record.update(status="truncated",
                      reason=f"{size} < {expected['bytes']} bytes")
        return record
    if size > expected["bytes"]:
        record.update(status="extra_bytes",
                      reason=f"{size} > {expected['bytes']} bytes")
        return record
    try:
        _validate_content(path, body)
    except InvalidRemoteContent as exc:
        record.update(status="malformed", reason=str(exc))
        return record
    if digest != expected["sha256"]:
        record.update(status="hash_mismatch",
                      reason="same length, different SHA-256 (stale content)")
        return record
    record.update(status="ok", reason="")
    return record


def probe_asset(base_url, path, *, fetch=fetch, timeout=30, sleep=time.sleep):
    """One-byte Range probe. Never used as proof of file integrity.

    Correct semantics: 206 + 'bytes 0-0/N' is a valid range reply; a plain 200
    means the server ignored the range (still valid delivery); 416 with
    'bytes */N' is an *unsatisfied* range and is not a success.
    """
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", path)
    status, headers, body = fetch(url, headers={"Range": "bytes=0-0"},
                                  timeout=timeout, max_attempts=2, sleep=sleep)
    result = {"path": path, "http_status": status, "mode": "invalid",
              "total": None, "ok": False}
    content_range = headers.get("Content-Range") if headers else None
    if status == 206:
        match = CONTENT_RANGE_RE.match(content_range or "")
        if match and match.group(1) == "0" and match.group(2) == "0" \
                and match.group(3) != "*":
            result.update(mode="range", total=int(match.group(3)), ok=True)
        else:
            result.update(mode="invalid_range", reason=str(content_range))
    elif status == 200:
        result.update(mode="full", ok=True)
    elif status == 416:
        match = UNSATISFIED_RANGE_RE.match(content_range or "")
        result.update(mode="unsatisfied",
                      total=int(match.group(1)) if match else None,
                      ok=False)
    else:
        result.update(mode=f"http_{status}")
    return result


def verify(base_url, site_root, state_path, *, source_commit=None,
           workers=4, timeout=60, max_attempts=4, live_paths=None,
           sleep=time.sleep):
    manifest, manifest_sha = payload_manifest(site_root)
    state = load_state(state_path)
    identity_failures = []
    if state.get("pending"):
        identity_failures.append("deployment state has a pending/ambiguous intent")
    last_payload = state.get("last_payload") or {}
    recorded_sha = last_payload.get("manifest_sha256")
    # upload-pages-artifact omits the zero-byte .nojekyll marker and the
    # Actions Pages origin serves 404 for it, while recorded payload
    # manifests counted it from the repository tree.  The identity proof
    # reconstructs the known empty marker, so it still requires the exact
    # composite SHA-256 (every other byte unchanged) rather than relaxing.
    if recorded_sha not in (manifest_sha,
                            identity_manifest_sha(manifest["files"])):
        identity_failures.append(
            "deployment state last_payload does not match the expected manifest")
    if source_commit and last_payload.get("commit") != source_commit:
        identity_failures.append(
            "deployment state source commit does not match --source-commit")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        assets = list(pool.map(
            lambda expected: verify_asset(
                base_url, expected, timeout=timeout,
                max_attempts=max_attempts, sleep=sleep),
            manifest["files"]))

    extras = []
    if live_paths:
        served = {line.strip() for line in Path(live_paths).read_text().splitlines()
                  if line.strip()}
        expected_paths = {entry["path"] for entry in manifest["files"]}
        extras = sorted(served - expected_paths)

    summary = {}
    for asset in assets:
        summary[asset["status"]] = summary.get(asset["status"], 0) + 1
    ok = (not identity_failures and not extras
          and all(asset["status"] in ("ok", "not_applicable")
                  for asset in assets))
    return {
        "schema": 1,
        "base_url": base_url,
        "manifest_sha256": manifest_sha,
        "source_commit": source_commit,
        "state_revision": state.get("revision"),
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "identity_failures": identity_failures,
        "summary": summary,
        "served_asset_count": sum(1 for asset in assets
                                  if asset["status"] != "not_applicable"),
        "not_applicable_count": sum(1 for asset in assets
                                    if asset["status"] == "not_applicable"),
        "extras": extras,
        "assets": assets,
        "ok": ok,
    }


def asset_line(asset):
    """Human-readable line: control files are notes, real problems are FAIL."""
    if asset.get("status") == "not_applicable":
        return f"NOTE {asset['path']}: {asset.get('reason', '')}"
    return (f"FAIL {asset['path']}: {asset.get('status')} "
            f"({asset.get('reason', '')})")


def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        tmp.replace(path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--site", required=True,
                        help="authoritative repository site tree")
    parser.add_argument("--deployment-state", required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--report")
    parser.add_argument("--live-paths",
                        help="optional newline list of served paths for exact-set checking")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument(
        "--settle-attempts", type=int, default=1,
        help="full verification attempts to allow Pages CDN propagation "
             "after a deployment (default: 1)")
    parser.add_argument("--settle-delay", type=int, default=20,
                        help="seconds between settle attempts")
    args = parser.parse_args(argv)

    for attempt in range(1, max(1, args.settle_attempts) + 1):
        report = verify(
            args.base_url, args.site, args.deployment_state,
            source_commit=args.source_commit, workers=args.workers,
            timeout=args.timeout, max_attempts=args.max_attempts,
            live_paths=args.live_paths)
        if report["ok"] or attempt >= args.settle_attempts:
            break
        print(f"live parity not yet settled (attempt {attempt}/"
              f"{args.settle_attempts}); retrying in {args.settle_delay}s")
        time.sleep(args.settle_delay)
    if args.report:
        _write_report(args.report, report)
    print(f"manifest: {report['manifest_sha256']}")
    for failure in report["identity_failures"]:
        print(f"IDENTITY FAIL: {failure}")
    for status, count in sorted(report["summary"].items()):
        print(f"{status}: {count}")
    for asset in report["assets"]:
        if asset["status"] != "ok":
            print(asset_line(asset))
    for extra in report["extras"]:
        print(f"FAIL extra served asset: {extra}")
    print("live site verification:", "PASS" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
