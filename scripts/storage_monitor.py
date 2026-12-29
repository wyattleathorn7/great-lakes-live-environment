#!/usr/bin/env python3
"""Automatic storage-exhaustion prevention monitor for GLLE.

Measures every storage layer that can grow unchecked and classifies each
against operational thresholds (far below platform quotas):

  git-history   GitHub-reported repository size (all refs/objects)
  git-pack      local packed size via the existing git_policy.json ceilings
  artifacts     Actions artifact count/bytes, oldest age, 24 h generation rate
  caches        Actions cache entries/bytes (platform evicts at 10 GiB/repo)
  releases      Release asset bytes (policy: workflows create no releases)
  transport     github-pages artifacts still present (should be ~0)
  dep-state     deployment_state.json blob size on the deployment-state ref
  runs          workflow-run count (run-log metadata is platform-expired)

Exit codes: 0 = ok/warn, 1 = critical threshold exceeded, 2 = collection
failure (fail safely: the scheduling workflow alerts and attempts the
verified-replacement sweep before failing).

This monitor never deletes anything itself. Protective cleanup is performed
by zero_history_cleanup.py under its snapshot-safety rules (verified live
replacement with equivalent coverage) invoked by the workflow on critical.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GIB = 1024 ** 3
DEFAULT_THRESHOLDS = {
    "repo_bytes": {"warn": 1 * GIB, "critical": 10 * GIB},
    "artifact_bytes": {"warn": 20 * GIB, "critical": 40 * GIB},
    "artifact_count": {"warn": 5000, "critical": 10000},
    "artifact_stale_count": {"warn": 500, "critical": 2000},
    "generation_24h_bytes": {"warn": 20 * GIB, "critical": 40 * GIB},
    "cache_bytes": {"warn": 5 * GIB, "critical": 8 * GIB},
    "release_bytes": {"warn": 1, "critical": 1 * GIB},
    "transport_count": {"warn": 10, "critical": 100},
    "dep_state_bytes": {"warn": 256 * 1024, "critical": 1024 * 1024},
    "runs_24h": {"warn": 2000, "critical": 5000},
}


class MonitorError(RuntimeError):
    pass


def _parse_time(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _level(value, thresholds):
    if value >= thresholds["critical"]:
        return "critical"
    if value >= thresholds["warn"]:
        return "warn"
    return "ok"


def classify(metrics, thresholds=None):
    """Return per-layer levels and the overall level (worst wins)."""
    th = thresholds or DEFAULT_THRESHOLDS
    layers = {
        "git-history": _level(metrics.get("repo_bytes", 0), th["repo_bytes"]),
        "artifacts": max((_level(metrics.get("artifact_bytes", 0),
                                  th["artifact_bytes"]),
                          _level(metrics.get("artifact_count", 0),
                                 th["artifact_count"])),
                         key=("ok", "warn", "critical").index),
        "artifact-age": _level(metrics.get("artifact_stale_count", 0),
                               th["artifact_stale_count"]),
        "generation-rate": _level(metrics.get("generation_24h_bytes", 0),
                                  th["generation_24h_bytes"]),
        "caches": _level(metrics.get("cache_bytes", 0), th["cache_bytes"]),
        "releases": _level(metrics.get("release_bytes", 0), th["release_bytes"]),
        "transport": _level(metrics.get("transport_count", 0),
                            th["transport_count"]),
        "dep-state": _level(metrics.get("dep_state_bytes", 0),
                            th["dep_state_bytes"]),
        "runs": _level(metrics.get("runs_24h", 0), th["runs_24h"]),
    }
    overall = max(layers.values(), key=("ok", "warn", "critical").index)
    return {"layers": layers, "overall": overall}


def summarize_artifacts(artifacts, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    total_bytes = 0
    transport = 0
    oldest_hours = 0.0
    generation_24h = 0
    stale_count = 0
    cutoff = now - dt.timedelta(hours=24)
    stale_cutoff = now - dt.timedelta(hours=48)
    for artifact in artifacts:
        size = int(artifact.get("size_in_bytes") or 0)
        total_bytes += size
        if str(artifact.get("name") or "").startswith("github-pages"):
            transport += 1
        created = _parse_time(artifact.get("created_at"))
        if created:
            age_h = (now - created).total_seconds() / 3600.0
            oldest_hours = max(oldest_hours, age_h)
            if created >= cutoff:
                generation_24h += size
            if created < stale_cutoff:
                stale_count += 1
    return {"artifact_count": len(artifacts), "artifact_bytes": total_bytes,
            "transport_count": transport,
            "artifact_oldest_hours": round(oldest_hours, 1),
            "artifact_stale_count": stale_count,
            "generation_24h_bytes": generation_24h}


def _headers(token):
    return {"Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "great-lakes-live-environment storage-monitor/1"}


def _get(url, token, attempts=4, timeout=90, sleep=time.sleep):
    last = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers=_headers(token))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                return json.loads(body) if body else None
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise MonitorError(f"GET {url} -> HTTP {exc.code}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        if attempt < attempts - 1:
            sleep(min(30.0, 2 ** attempt))
    raise MonitorError(f"GET {url} failed after retries: {last}")


def collect(api_url, repo, token, *, now=None, sleep=time.sleep):
    """Collect all layer metrics; any API failure raises (fail closed)."""
    base = f"{api_url.rstrip('/')}/repos/{repo}"
    repo_data = _get(base, token, sleep=sleep)
    repo_bytes = int(repo_data.get("size") or 0) * 1024

    artifacts = []
    page = 1
    total_count = None
    while True:
        data = _get(f"{base}/actions/artifacts?per_page=100&page={page}",
                    token, sleep=sleep)
        if total_count is None:
            total_count = data.get("total_count")
        batch = data.get("artifacts") or []
        artifacts.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    if total_count is not None and len(artifacts) < total_count:
        raise MonitorError(f"partial artifact inventory: {len(artifacts)} < {total_count}")

    caches = _get(f"{base}/actions/caches?per_page=100", token, sleep=sleep) or {}
    cache_rows = caches.get("caches") or []
    cache_bytes = sum(int(c.get("size_in_bytes") or 0) for c in cache_rows)

    releases = _get(f"{base}/releases?per_page=100", token, sleep=sleep) or []
    release_bytes = sum(int(a.get("size") or 0)
                        for rel in releases for a in (rel.get("assets") or []))

    ref = _get(f"{base}/git/ref/heads/deployment-state", token, sleep=sleep)
    tree = _get(f"{base}/git/trees/{ref['object']['sha']}?recursive=1",
                token, sleep=sleep)
    dep_state_bytes = 0
    for entry in tree.get("tree") or []:
        if entry.get("path") == "deployment_state.json":
            dep_state_bytes = int(entry.get("size") or 0)

    runs = _get(f"{base}/actions/runs?per_page=1", token, sleep=sleep) or {}
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(hours=24)
    runs_24h = 0
    for page in range(1, 11):
        batch = (_get(f"{base}/actions/runs?per_page=100&page={page}",
                      token, sleep=sleep) or {}).get("workflow_runs") or []
        if not batch:
            break
        recent = sum(1 for r in batch
                     if (_parse_time(r.get("created_at")) or cutoff) >= cutoff)
        runs_24h += recent
        if recent < len(batch):
            break
    metrics = {"repo_bytes": repo_bytes,
               "cache_bytes": cache_bytes,
               "cache_count": caches.get("total_count", len(cache_rows)),
               "release_bytes": release_bytes,
               "release_count": len(releases),
               "dep_state_bytes": dep_state_bytes,
               "run_count": int(runs.get("total_count") or 0),
               "runs_24h": runs_24h}
    metrics.update(summarize_artifacts(artifacts, now=now))
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url",
                        default=os.environ.get("GITHUB_API_URL",
                                               "https://api.github.com"))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument("--thresholds", default="",
                        help="optional JSON thresholds file")
    parser.add_argument("--summary-out", default="")
    args = parser.parse_args(argv)
    token = os.environ.get(args.token_env, "")
    if not args.repo or not token:
        print("FAIL: repo and token are required", file=sys.stderr)
        return 2
    thresholds = dict(DEFAULT_THRESHOLDS)
    try:
        if args.thresholds:
            loaded = json.loads(Path(args.thresholds).read_text())
            thresholds.update(loaded)
        metrics = collect(args.api_url, args.repo, token)
    except (MonitorError, OSError, ValueError) as exc:
        print(f"FAIL: storage collection failed: {exc}", file=sys.stderr)
        return 2
    verdict = classify(metrics, thresholds)
    report = {"metrics": metrics, "thresholds": thresholds, **verdict}
    text = json.dumps(report, indent=1, sort_keys=True)
    print(text)
    summary_path = args.summary_out or os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write("\n### Storage monitor\n\n")
                fh.write(f"Overall: **{verdict['overall']}**\n\n")
                for layer, level in sorted(verdict["layers"].items()):
                    fh.write(f"- {layer}: {level}\n")
                fh.write(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
        except OSError as exc:
            print(f"WARNING: summary write failed: {exc}", file=sys.stderr)
    for layer, level in sorted(verdict["layers"].items()):
        if level == "critical":
            print(f"::error::storage critical: {layer}", file=sys.stderr)
        elif level == "warn":
            print(f"::warning::storage warn: {layer}", file=sys.stderr)
    return 1 if verdict["overall"] == "critical" else 0


if __name__ == "__main__":
    sys.exit(main())
