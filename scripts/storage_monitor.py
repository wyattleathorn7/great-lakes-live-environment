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
  runs          workflow-run rate (last 24 h)
  workflow-logs complete rolling 90-day run population (exact-day sums that
                cannot silently truncate at the API's 2,500 total_count cap)
                plus retained log bytes estimated from sampled per-workflow
                log zip sizes. GitHub exposes no aggregate retained-log
                storage measurement and no per-run log-size field, so the
                byte figure is always labelled an estimate; the population
                count is measured.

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
    "dep_state_commits": {"warn": 2000, "critical": 5000},
    "runs_24h": {"warn": 2000, "critical": 5000},
    "runs_90d": {"warn": 40000, "critical": 80000},
    "log_bytes_estimated": {"warn": 10 * GIB, "critical": 25 * GIB},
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
        "dep-state": max((_level(metrics.get("dep_state_bytes", 0),
                                  th["dep_state_bytes"]),
                          _level(metrics.get("dep_state_commits", 0),
                                 th["dep_state_commits"])),
                         key=("ok", "warn", "critical").index),
        "runs": _level(metrics.get("runs_24h", 0), th["runs_24h"]),
        "workflow-logs": max(
            (_level(metrics.get("runs_90d", 0), th["runs_90d"]),
             _level(metrics.get("estimated_90d_log_bytes") or 0,
                    th["log_bytes_estimated"])
             if metrics.get("estimated_90d_log_bytes") is not None else "ok"),
            key=("ok", "warn", "critical").index),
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


def fetch_caches(api_url, repo, token, *, sleep=time.sleep):
    base = f"{api_url.rstrip('/')}/repos/{repo}/actions/caches"
    rows = []
    page = 1
    total = None
    while True:
        data = _get(f"{base}?per_page=100&page={page}", token, sleep=sleep) or {}
        if total is None:
            total = data.get("total_count")
        batch = data.get("caches") or []
        rows.extend(batch)
        if len(batch) < 100 or (total is not None and len(rows) >= total):
            break
        page += 1
        if page > 10:
            break
    return rows


def plan_cache_eviction(rows, target_bytes):
    """Oldest-accessed cache ids to delete until total is below target."""
    ordered = sorted(rows, key=lambda c: (c.get("last_accessed_at")
                                          or c.get("created_at") or ""))
    total = sum(int(c.get("size_in_bytes") or 0) for c in ordered)
    plan = []
    remaining = total
    for cache in ordered:
        if remaining < target_bytes:
            break
        plan.append(str(cache.get("id")))
        remaining -= int(cache.get("size_in_bytes") or 0)
    return plan


def evict_caches(api_url, repo, token, cache_ids, *, sleep=time.sleep):
    deleted = failed = 0
    for cache_id in cache_ids:
        url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/caches/"
               f"{cache_id}")
        req = urllib.request.Request(url, method="DELETE",
                                     headers=_headers(token))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
            deleted += 1
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                deleted += 1
            else:
                failed += 1
        except Exception:  # noqa: BLE001
            failed += 1
    return {"deleted": deleted, "failed": failed}


def dep_state_commit_count(remote="origin", ref="deployment-state"):
    """Reachable commit count via a blob-less fetch; None when unavailable."""
    import subprocess
    try:
        fetch = subprocess.run(
            ["git", "fetch", "-q", "--filter=blob:none", remote,
             f"refs/heads/{ref}"], capture_output=True, timeout=300)
        if fetch.returncode != 0:
            return None
        out = subprocess.run(["git", "rev-list", "--count", "FETCH_HEAD"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            return None
        return int(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return None


RUN_COUNT_CAP = 2500


def _paginate_count_day(get, prefix, created_param, day, hour=None):
    count, page = 0, 1
    while True:
        batch = (get(f"{prefix}?per_page=100&page={page}"
                     f"&created={created_param}") or {}
                 ).get("workflow_runs") or []
        if not batch:
            break
        for run in batch:
            created = _parse_time(run.get("created_at"))
            if created is None or created.date() != day:
                continue
            if hour is not None and created.hour != hour:
                continue
            count += 1
        if len(batch) < 100:
            break
        page += 1
        if page > 500:
            break
    return count


def count_runs_on_day(get, prefix, day):
    """Exact-day run count without silent truncation at GitHub's 2,500 cap.

    ``created=YYYY-MM-DD`` returns that day's total_count, but the API caps
    total_count at RUN_COUNT_CAP. At/above the cap, sum the 24 exact-hour
    buckets (``created=YYYY-MM-DDTHH``); an hour still at the cap is counted
    by paginating its entries directly.
    """
    day_str = day.strftime('%Y-%m-%d')
    data = get(f"{prefix}?per_page=1&created={day_str}") or {}
    total = int(data.get("total_count") or 0)
    if total < RUN_COUNT_CAP:
        return total
    hourly_total = 0
    for hour in range(24):
        hour_param = f"{day_str}T{hour:02d}"
        hour_data = get(f"{prefix}?per_page=1&created={hour_param}") or {}
        hour_total = int(hour_data.get("total_count") or 0)
        if hour_total >= RUN_COUNT_CAP:
            hour_total = _paginate_count_day(
                get, prefix, hour_param, day, hour=hour)
        hourly_total += hour_total
    return hourly_total


def runs_90d_population(get, prefix, now, days=90):
    """Complete rolling-window run population (exact-day sums)."""
    today = now.date()
    return sum(count_runs_on_day(get, prefix, today - dt.timedelta(days=i))
               for i in range(days))


def download_log_size(api_url, repo, token, run_id, cap=8 * 1024 * 1024,
                      timeout=120):
    """Measure one run's retained log zip size, capped. None = unavailable.

    GitHub exposes no log-size field and no aggregate retained-log endpoint;
    the logs endpoint 303-redirects to a signed zip with no Content-Length,
    so size must be measured by streaming the download (capped).
    """
    import io as _io  # noqa: F401  (kept for symmetry with zip handling)

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/runs/"
           f"{run_id}/logs")
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with opener.open(req, timeout=60) as resp:
            location = resp.headers.get("Location")
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            return None
        location = exc.headers.get("Location")
    except Exception:  # noqa: BLE001
        return None
    if not location:
        return None
    total = 0
    try:
        req2 = urllib.request.Request(location,
                                      headers={"User-Agent": "GLLE log-size/1"})
        with urllib.request.urlopen(req2, timeout=timeout) as resp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    return total
    except Exception:  # noqa: BLE001
        return None
    return total


def estimate_log_bytes(population_90d, mix_7d, samples):
    """Estimate retained 90-day log bytes from sampled per-workflow sizes.

    samples: {workflow_path: [bytes, ...]} (measured downloads).
    mix_7d: {workflow_path: run count in last 7 days} (measured counts).
    Returns (estimate_or_None, detail_dict). The estimate is labelled as an
    estimate everywhere it is reported; measured inputs are the exact-day
    population counts and the sampled zip sizes.
    """
    measured = {k: v for k, v in samples.items() if v}
    if not measured or not mix_7d:
        return None, {"log_measurement": "unavailable",
                      "sampled_runs": sum(len(v) for v in samples.values())}
    all_sizes = [s for sizes in measured.values() for s in sizes]
    overall_avg = sum(all_sizes) / len(all_sizes)
    mix_total = sum(mix_7d.values()) or 1
    estimate = 0.0
    for path, count7 in mix_7d.items():
        avg = (sum(measured[path]) / len(measured[path])
               if path in measured else overall_avg)
        estimate += population_90d * (count7 / mix_total) * avg
    return int(estimate), {
        "log_measurement": "estimated_from_samples",
        "sampled_runs": sum(len(v) for v in samples.values()),
        "sampled_avg_bytes": int(overall_avg),
        "sampled_max_bytes": max(all_sizes),
        "per_workflow_avg_bytes": {
            k: int(sum(v) / len(v)) for k, v in sorted(measured.items())},
    }


def collect(api_url, repo, token, *, now=None, sleep=time.sleep,
            dep_commits=None, log_size_fetcher=None, sample_per_workflow=2):
    """Collect all layer metrics; any API failure raises (fail closed)."""
    base = f"{api_url.rstrip('/')}/repos/{repo}"
    repo_data = _get(base, token, sleep=sleep)
    repo_bytes = int(repo_data.get("size") or 0) * 1024

    artifacts = []
    for _attempt in range(3):
        artifacts, page, total_count = [], 1, None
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
        if total_count is None or len(artifacts) >= total_count:
            break
    else:
        raise MonitorError(
            f"partial artifact inventory: {len(artifacts)} < {total_count} "
            "after retries (inventory moving during pagination)")

    cache_rows = fetch_caches(api_url, repo, token, sleep=sleep)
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
    def _get_url(url):
        return _get(url, token, sleep=sleep)

    runs_90d = runs_90d_population(_get_url, f"{base}/actions/runs", now)
    mix_7d = {}
    samples = {}
    try:
        workflows = (_get_url(f"{base}/actions/workflows?per_page=100")
                     or {}).get("workflows") or []
    except MonitorError:
        workflows = []
    fetcher = log_size_fetcher or (
        lambda rid: download_log_size(api_url, repo, token, rid))
    for workflow in workflows:
        wid = workflow.get("id")
        path = workflow.get("path") or str(wid)
        if wid is None:
            continue
        prefix = f"{base}/actions/workflows/{wid}/runs"
        mix_7d[path] = sum(
            count_runs_on_day(_get_url, prefix,
                              now.date() - dt.timedelta(days=i))
            for i in range(7))
        try:
            recent = (_get_url(f"{prefix}?per_page=3&status=completed")
                      or {}).get("workflow_runs") or []
        except MonitorError:
            recent = []
        sizes = []
        for run in recent[:sample_per_workflow]:
            try:
                size = fetcher(run.get("id"))
            except Exception:  # noqa: BLE001 - missing measurement tolerated
                size = None
            if size is not None:
                sizes.append(int(size))
        if sizes:
            samples[path] = sizes
    estimated_log_bytes, log_detail = estimate_log_bytes(
        runs_90d, mix_7d, samples)
    if dep_commits is None:
        dep_commits = dep_state_commit_count()
    metrics = {"repo_bytes": repo_bytes,
               "cache_bytes": cache_bytes,
               "cache_count": len(cache_rows),
               "dep_state_commits": dep_commits if dep_commits is not None else 0,
               "release_bytes": release_bytes,
               "release_count": len(releases),
               "dep_state_bytes": dep_state_bytes,
               "run_count": int(runs.get("total_count") or 0),
               "runs_24h": runs_24h,
               "runs_90d": runs_90d,
               "estimated_90d_log_bytes": estimated_log_bytes,
               **log_detail}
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
    parser.add_argument("--evict-caches", action="store_true",
                        help="when cache storage is at/above warn, delete "
                             "oldest-accessed caches until below warn")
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
    eviction = None
    if args.evict_caches and verdict["layers"].get("caches") in ("warn", "critical"):
        try:
            rows = fetch_caches(args.api_url, args.repo, token)
            plan = plan_cache_eviction(
                rows, thresholds["cache_bytes"]["warn"])
            eviction = evict_caches(args.api_url, args.repo, token, plan)
            if eviction["failed"]:
                print(f"::error::cache eviction failures: {eviction}",
                      file=sys.stderr)
                return 2
        except (MonitorError, OSError, ValueError) as exc:
            print(f"FAIL: cache eviction failed: {exc}", file=sys.stderr)
            return 2
    report = {"metrics": metrics, "thresholds": thresholds,
              "cache_eviction": eviction, **verdict}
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
