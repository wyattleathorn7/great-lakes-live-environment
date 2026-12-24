#!/usr/bin/env python3
"""Read-only per-artifact audit for GLLE. Never deletes a GitHub artifact."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = "wyattleathorn7/great-lakes-live-environment"
API = "https://api.github.com"
TOKEN = os.environ.get("GITHUB_TOKEN") or subprocess.check_output(
    ["gh", "auth", "token"], text=True).strip()
OUT = Path("/Volumes/Extreme SSD/GLLE-recovery/zero-retention-audit-20261223")
PRESERVED = Path("/private/var/folders/_7/cqm25grj5w95r1zwk6lw9mf80000gn/T/opencode/glle-artifact-cleanup/preserved.json")
CANONICAL = Path("/private/var/folders/_7/cqm25grj5w95r1zwk6lw9mf80000gn/T/opencode/glle-publish-handoff/canonical/site")
STATE = Path("/private/var/folders/_7/cqm25grj5w95r1zwk6lw9mf80000gn/T/opencode/glle-v22-audit/deployment_state.json")
ZIPS = OUT / "archives"
RECORDS = OUT / "artifacts.jsonl"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(url, method="GET"):
    req = urllib.request.Request(url, method=method, headers={
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "GLLE-zero-retention-audit/1"})
    return urllib.request.urlopen(req, timeout=90)


def api_json(path):
    for attempt in range(6):
        try:
            with request(API + path) as response:
                return json.loads(response.read().decode()), response.headers
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429):
                reset = int(exc.headers.get("X-RateLimit-Reset", "0") or 0)
                delay = max(5, reset - int(time.time()) + 15)
                print(f"rate limit; sleeping {delay}s", flush=True)
                time.sleep(delay)
                continue
            if 500 <= exc.code < 600:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"API retries exhausted: {path}")


def download(artifact_id, dest):
    url = f"{API}/repos/{REPO}/actions/artifacts/{artifact_id}/zip"
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "GLLE-zero-retention-audit/1"})
    try:
        opener.open(req, timeout=120)
        raise RuntimeError("no redirect")
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        location = exc.headers.get("Location")
    with urllib.request.urlopen(location, timeout=600) as response:
        data = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def canonical_map():
    return {p.relative_to(CANONICAL).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in CANONICAL.rglob("*") if p.is_file()}


def inspect_zip(path):
    files = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe member {name!r}")
            digest = hashlib.sha256()
            size = 0
            with archive.open(member) as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk); size += len(chunk)
            files[name] = {"bytes": size, "sha256": digest.hexdigest()}
    return files


def main():
    OUT.mkdir(parents=True, exist_ok=True); ZIPS.mkdir(exist_ok=True)
    preserved = json.loads(PRESERVED.read_text())
    protected = {str(v["id"]) for v in preserved.values()}
    canonical = canonical_map()
    state = json.loads(STATE.read_text())
    current_transport = str((((state.get("last_payload") or {}).get(
        "transport_artifact") or {}).get("artifact_id") or ""))
    artifacts, page, total = [], 1, None
    while True:
        data, _ = api_json(f"/repos/{REPO}/actions/artifacts?per_page=100&page={page}")
        total = data.get("total_count") if total is None else total
        items = data.get("artifacts") or []
        artifacts.extend(items)
        if len(items) < 100: break
        page += 1
    (OUT / "inventory.json").write_text(json.dumps(
        {"retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "repo": REPO, "total_count": total, "received": len(artifacts),
         "bytes": sum(int(a["size_in_bytes"]) for a in artifacts),
         "complete": total == len(artifacts), "artifacts": artifacts}, indent=1))
    runs = {}
    done = set()
    if RECORDS.exists():
        for line in RECORDS.read_text().splitlines():
            try: done.add(str(json.loads(line)["artifact_id"]))
            except Exception: pass
    with RECORDS.open("a") as sink:
        for index, artifact in enumerate(artifacts, 1):
            aid = str(artifact["id"])
            if aid in protected or aid in done:
                continue
            run_id = str((artifact.get("workflow_run") or {}).get("id") or "")
            if run_id and run_id not in runs:
                try:
                    run, _ = api_json(f"/repos/{REPO}/actions/runs/{run_id}")
                    runs[run_id] = {k: run.get(k) for k in (
                        "id", "name", "path", "head_branch", "head_sha",
                        "run_attempt", "conclusion", "status", "event")}
                except Exception as exc:  # noqa: BLE001
                    runs[run_id] = {"error": f"{type(exc).__name__}: {exc}"}
            record = {"artifact_id": aid, "name": artifact["name"],
                      "api_bytes": int(artifact["size_in_bytes"]),
                      "created": artifact["created_at"],
                      "expires": artifact["expires_at"],
                      "api_digest": artifact["digest"],
                      "workflow_run": runs.get(run_id), "run_id": run_id,
                      "classification": None, "deletion": None,
                      "reason": None, "evidence": {}}
            try:
                meta, _ = api_json(f"/repos/{REPO}/actions/artifacts/{aid}")
                record["metadata"] = {k: meta.get(k) for k in (
                    "id", "name", "size_in_bytes", "expired", "digest",
                    "created_at", "expires_at")}
                zip_path = ZIPS / f"{aid}.zip"
                digest = download(aid, zip_path)
                record["archive_sha256"] = digest
                record["archive_bytes"] = zip_path.stat().st_size
                record["archive_ok"] = digest == str(artifact["digest"]).split(":", 1)[-1]
                files = inspect_zip(zip_path)
                record["files"] = files
                record["file_count"] = len(files)
                record["uncompressed_bytes"] = sum(f["bytes"] for f in files.values())
                site = {k: v for k, v in files.items() if k.startswith("site/")}
                matches = sum(1 for k, v in site.items() if canonical.get(k) == v["sha256"])
                record["site_file_count"] = len(site)
                record["canonical_match_count"] = matches
                name = artifact["name"]
                if name == "github-pages" or name.startswith("github-pages-"):
                    if aid == current_transport:
                        cls, dec = "ACTIVE_TRANSPORT", "INELIGIBLE_ACTIVE_TRANSPORT"
                    else:
                        cls, dec = "SUPERSEDED_TRANSPORT", "ELIGIBLE_VERIFIED"
                    reason = "transport artifact"
                elif any(t in name.lower() for t in (
                        "audit", "debug", "check", "retention-plan")):
                    cls, dec = "DIAGNOSTIC_EVIDENCE", "BLOCKED_UNKNOWN"
                    reason = "diagnostic/test artifact"
                elif site and matches == len(site):
                    cls, dec = "DUPLICATE_VERIFIED", "ELIGIBLE_VERIFIED"
                    reason = "all site files match canonical payload"
                elif site and matches > 0:
                    cls, dec = "HISTORICAL_PRODUCT", "ELIGIBLE_VERIFIED"
                    reason = "partial canonical match; historical product version"
                elif site:
                    cls, dec = "HISTORICAL_PRODUCT", "BLOCKED_UNKNOWN"
                    reason = "no canonical match; current association unproven"
                else:
                    cls, dec = "UNKNOWN_UNVERIFIED", "BLOCKED_UNKNOWN"
                    reason = "no site content identified"
                record.update(classification=cls, deletion=dec, reason=reason)
                record["evidence"] = {
                    "canonical_manifest": "bf63f5d6c1739f4bdd977df039c5679531a08bac7cf88a665de96eb91bf812d9",
                    "matched_files": matches, "site_files": len(site),
                    "archive_verified": record["archive_ok"]}
            except Exception as exc:  # noqa: BLE001
                record.update(classification="UNKNOWN_UNVERIFIED",
                              deletion="BLOCKED_UNKNOWN",
                              reason=f"retrieval/inspection failed: {type(exc).__name__}: {exc}")
            sink.write(json.dumps(record) + "\n"); sink.flush(); os.fsync(sink.fileno())
            if index % 50 == 0:
                print(f"{index}/{len(artifacts)} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
