#!/usr/bin/env python3
"""Automatic, concurrency-aware zero-history cleanup for GLLE Actions artifacts.

GitHub Actions enforces a 1-day minimum for artifact retention, so setting
``retention-days: 1`` alone still accumulates history. This module performs
active deletion once artifacts are no longer needed by an active or incomplete
publication.

Modes:
  publisher  Delete this run's product snapshots and Pages transport artifact
             after verified live parity, plus superseded artifacts from
             terminal runs.
  failed-run Delete this run's product/transport artifacts once the run is
             terminal, provided no pending deployment intent exists.
  sweep      Complete-inventory zero-history sweep of historical product,
             transport, retention-plan and diagnostic artifacts.

Safety invariants (all fail closed):
  * Never delete while deployment-state has a pending or ambiguous intent.
  * Never delete an artifact owned by a queued/in-progress/nonterminal run.
  * Never delete an artifact whose owning run cannot be verified as terminal.
  * Never delete the active deployment's transport artifact unless verified
    live parity proves the replacement is served.
  * Snapshot safety: a product/gradient snapshot is deleted only when a
    newer replacement is conclusively established for every geographic
    directory it covers -- deployed successfully, verified live by matching
    metadata/current.png SHA-256 against deployment-state, and with
    equivalent product/coverage_mode/crs/bounds signature. When replacement
    cannot be conclusively established, the older snapshot is retained.
  * Failed-run artifacts are deleted only when they never became the live
    deployed snapshot for any covered directory.
  * Refuse a partial artifact inventory.
  * Idempotent: HTTP 404 / already-absent is a successful outcome.
  * Durable two-phase audit to a local JSONL file (never uploaded as a
    historical artifact) plus the workflow job summary.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RETRYABLE = {429, 500, 502, 503, 504}
TERMINAL_RUN_STATUS = "completed"
TERMINAL_RUN_CONCLUSIONS = {"success", "failure", "timed_out",
                            "action_required", "startup_failure",
                            "cancelled", "skipped", "neutral"}
HISTORICAL_PREFIXES = ("site-", "github-pages", "retention-plan-",
                       "artifact-retention-audit-", "shadow-audit",
                       "leaf-debug", "leaf-hls-")
COVERAGE_SUFFIXES = ("_continental", "_basin", "_global")
COVERAGE_KEYS = ("product", "coverage_mode", "crs", "na_bounds",
                 "render_bounds")


class CleanupError(RuntimeError):
    pass


def _headers(token):
    return {"Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "great-lakes-live-environment zero-history/1"}


def api(url, token, *, method="GET", attempts=5, timeout=60, sleep=time.sleep):
    last = None
    for i in range(attempts):
        req = urllib.request.Request(url, method=method, headers=_headers(token))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                return resp.status, (json.loads(body) if body else None)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and method == "DELETE":
                return 404, None
            body = exc.read().decode("utf-8", "replace")
            headers = exc.headers or {}
            rate_limited = (exc.code == 403 and (
                headers.get("X-RateLimit-Remaining") == "0"
                or "rate limit" in body.lower()))
            if exc.code not in RETRYABLE and not rate_limited:
                raise
            last = CleanupError(f"HTTP {exc.code}: {body[:300]}")
            if i == attempts - 1:
                break
            retry_after = headers.get("Retry-After")
            reset = headers.get("X-RateLimit-Reset")
            try:
                if retry_after:
                    delay = float(retry_after)
                elif rate_limited and reset:
                    delay = max(1.0, float(reset) - time.time())
                elif rate_limited:
                    delay = 60.0
                else:
                    delay = 2 ** i
            except (TypeError, ValueError):
                delay = 60.0 if rate_limited else 2 ** i
            # Do not occupy a runner for an entire primary-rate-limit window.
            # The next hourly sweep resumes from the remaining artifacts.
            sleep(max(1.0, min(90.0, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if i == attempts - 1:
                break
            sleep(min(30.0, 2 ** i))
    raise CleanupError(f"API request failed after retries: {last}")


def fetch_inventory(api_url, repo, token, *, per_page=100, sleep=time.sleep,
                    attempts=3):
    """Paginate the complete artifact inventory; fail closed on partial data.

    Publishers create artifacts every few minutes, so total_count can move
    during pagination. A mismatch retries the whole listing (bounded); only
    a stable-but-incomplete inventory is a hard failure.
    """
    base = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts"
    last_error = None
    for _attempt in range(attempts):
        items, page, total = [], 1, None
        while True:
            _, data = api(f"{base}?per_page={per_page}&page={page}", token,
                          sleep=sleep)
            if total is None:
                total = data.get("total_count")
            batch = data.get("artifacts") or []
            items.extend(batch)
            if len(batch) < per_page:
                break
            page += 1
        if total is None or len(items) >= total:
            # Dedupe defensively in case pagination shifted mid-listing.
            seen, unique = set(), []
            for item in items:
                key = str(item.get("id"))
                if key not in seen:
                    seen.add(key)
                    unique.append(item)
            return unique
        last_error = CleanupError(
            f"incomplete artifact inventory: {len(items)} < {total}")
    raise last_error


def is_historical(name):
    return str(name or "").startswith(HISTORICAL_PREFIXES)


def fetch_run_inventory(api_url, repo, token, run_id, *, per_page=100,
                        sleep=time.sleep):
    """Fetch only artifacts created by one run; used by publisher cleanup."""
    if run_id in (None, "", 0):
        raise CleanupError("run-scoped cleanup requires --run-id")
    items, page, total = [], 1, None
    base = (f"{api_url.rstrip('/')}/repos/{repo}/actions/runs/"
            f"{run_id}/artifacts")
    while True:
        _, data = api(f"{base}?per_page={per_page}&page={page}",
                      token, sleep=sleep)
        if total is None:
            total = data.get("total_count")
        batch = data.get("artifacts") or []
        items.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    if total is not None and len(items) < total:
        raise CleanupError(
            f"incomplete run artifact inventory for {run_id}: {len(items)} < {total}")
    return items


def run_status(api_url, repo, token, run_id, cache=None, sleep=time.sleep):
    """Return (terminal, status, conclusion), accepting current and legacy caches."""
    if run_id in (None, "", 0):
        return False, None, None
    if cache is not None and str(run_id) in cache:
        entry = cache[str(run_id)]
        if isinstance(entry, dict):
            status = entry.get("status")
            conclusion = entry.get("conclusion")
        elif isinstance(entry, str):
            # snapshot_retention.py historically cached conclusion strings.
            conclusion = entry
            status = (TERMINAL_RUN_STATUS
                      if conclusion in TERMINAL_RUN_CONCLUSIONS else None)
        else:
            status, conclusion = None, None
        return (status == TERMINAL_RUN_STATUS
                and conclusion in TERMINAL_RUN_CONCLUSIONS,
                status, conclusion)
    try:
        _, data = api(f"{api_url.rstrip('/')}/repos/{repo}/actions/runs/{run_id}",
                      token, sleep=sleep)
    except Exception:
        return False, None, None
    status, conclusion = data.get("status"), data.get("conclusion")
    return (status == TERMINAL_RUN_STATUS
            and conclusion in TERMINAL_RUN_CONCLUSIONS,
            status, conclusion)


def deployment_protected_ids(state):
    ids = set()

    def collect(record):
        artifact = (record or {}).get("transport_artifact") or {}
        if artifact.get("artifact_id"):
            ids.add(str(artifact["artifact_id"]))

    collect(state.get("pending"))
    return ids


def verify_parity(report_path, state):
    """Return (ok, problems) for post-publication live parity evidence."""
    if not report_path or not Path(report_path).is_file():
        return False, ["live parity report missing"]
    try:
        report = json.loads(Path(report_path).read_text())
    except (OSError, ValueError) as exc:
        return False, [f"unreadable parity report: {exc}"]
    problems = []
    if report.get("ok") is not True:
        problems.append("live parity not proven")
    last = state.get("last_deployment") or {}
    accepted = state.get("last_payload") or last
    transport = (state.get("pending") or {}).get("transport_artifact") \
        or last.get("transport_artifact") or {}
    accepted_manifests = {str(last.get("manifest_sha256")),
                          str(accepted.get("manifest_sha256"))}
    if str(report.get("manifest_sha256")) not in accepted_manifests:
        problems.append("parity manifest does not match accepted deployment")
    parity_transport = report.get("transport_artifact_id")
    if parity_transport is not None \
            and str(parity_transport) != str(transport.get("artifact_id")):
        problems.append("parity transport artifact does not match accepted deployment")
    if state.get("pending"):
        problems.append("publication is pending or ambiguous")
    return not problems, problems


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


def _root_gradient(directory):
    for suffix in COVERAGE_SUFFIXES:
        if directory.endswith(suffix):
            return directory[:-len(suffix)]
    return directory


def artifact_product_dirs(name, state):
    """Deployed product directories an artifact name purports to cover."""
    if not str(name or "").startswith("site-"):
        return []
    stem = str(name)[len("site-"):]
    roots = {stem, stem.replace("-", "_")}
    return sorted(d for d in (state.get("deployed") or {})
                  if d in roots or _root_gradient(d) in roots)


def coverage_signature(meta):
    if not isinstance(meta, dict):
        return None
    return {k: meta.get(k) for k in COVERAGE_KEYS if k in meta}


def _fetch_live(base_url, rel, cache=None, attempts=2, timeout=45):
    key = (base_url, rel)
    if cache is not None and key in cache:
        return cache[key]
    url = str(base_url).rstrip("/") + "/" + rel.lstrip("/")
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GLLE zero-history verify/1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            result = (resp.status == 200 and bool(body), body)
            if cache is not None:
                cache[key] = result
            return result
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1 + attempt)
    result = (False, b"")
    if cache is not None:
        cache[key] = result
    return result


def live_dir_verification(directory, entry, base_url, cache=None, fetcher=None):
    """Verify the deployed replacement for one directory is served live."""
    fetch = fetcher or (lambda rel: _fetch_live(base_url, rel, cache=cache))
    ok, meta_bytes = fetch(f"{directory}/metadata.json")
    if not ok:
        return False, None, f"live metadata unavailable for {directory}"
    if hashlib.sha256(meta_bytes).hexdigest() != str(entry.get("metadata_sha256")):
        return False, None, f"live metadata hash mismatch for {directory}"
    try:
        meta = json.loads(meta_bytes)
    except ValueError:
        return False, None, f"live metadata malformed for {directory}"
    ok, png = fetch(f"{directory}/current.png")
    if not ok:
        return False, meta, f"live current.png unavailable for {directory}"
    if hashlib.sha256(png).hexdigest() != str(entry.get("current_png_sha256")):
        return False, meta, f"live current.png hash mismatch for {directory}"
    return True, meta, ""


def download_artifact_metadata(artifact_id, api_url, repo, token,
                               timeout=300, sleep=time.sleep):
    """Return {directory: metadata} from an artifact zip, or None (fail closed)."""
    try:
        _, info = api(f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/{artifact_id}",
                      token, sleep=sleep)
        download_url = info.get("archive_download_url")
        if not download_url:
            return None
        # Fetch the signed redirect target without forwarding Authorization.
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        opener = urllib.request.build_opener(_NoRedirect)
        req = urllib.request.Request(download_url, headers=_headers(token))
        try:
            with opener.open(req, timeout=60) as resp:
                blob = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (301, 302, 307, 308):
                return None
            location = exc.headers.get("Location")
            if not location:
                return None
            with urllib.request.urlopen(location, timeout=timeout) as resp:
                blob = resp.read()
        metas = {}
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in archive.namelist():
                parts = [p for p in name.split("/") if p not in ("", ".")]
                if len(parts) >= 2 and parts[-1] == "metadata.json":
                    try:
                        metas[parts[-2]] = json.loads(archive.read(name))
                    except (KeyError, ValueError):
                        return None
        return metas or None
    except Exception:  # noqa: BLE001 - unavailable content fails closed
        return None


def evaluate_snapshot_replacement(artifact, state, *, mode, run_id=None,
                                  base_url="", parity_ok=False,
                                  live_cache=None, live_fetcher=None,
                                  artifact_meta_fetcher=None, token="",
                                  api_url="https://api.github.com", repo="",
                                  sleep=time.sleep):
    """Conclusively establish a verified, coverage-equivalent replacement.

    Returns (eligible, reason, details). Any missing evidence fails closed.
    """
    name = str(artifact.get("name") or "")
    owning = str((artifact.get("workflow_run") or {}).get("id") or "")
    dirs = artifact_product_dirs(name, state)
    if not dirs:
        return False, "no deployed product directory identified; replacement cannot be established", {}
    deployed = state.get("deployed") or {}
    created = _parse_time(artifact.get("created_at") or artifact.get("created"))
    replacement_runs, replacement_manifests = {}, {}
    for directory in dirs:
        entry = deployed.get(directory) or {}
        entry_run = str(entry.get("run_id") or "")
        if not entry_run:
            return False, f"deployed replacement for {directory} has no run identity", {}
        if mode == "publisher":
            if entry_run != str(run_id or ""):
                return False, (f"deployed replacement for {directory} is not from "
                               f"current verified run"), {}
            if not parity_ok:
                return False, "live parity not proven for replacement", {}
        else:  # sweep
            if entry_run == owning:
                return False, f"artifact is the current live snapshot for {directory}", {}
        deployed_at = _parse_time(entry.get("deployed_utc"))
        if created and deployed_at and deployed_at < created:
            return False, f"replacement for {directory} predates artifact", {}
        replacement_runs[directory] = entry_run
        replacement_manifests[directory] = entry.get("manifest_sha256")
    if not base_url and live_fetcher is None:
        return False, "no live base URL configured; replacement availability unverifiable", {}
    live_metas = {}
    for directory in dirs:
        ok, meta, reason = live_dir_verification(
            directory, deployed[directory], base_url,
            cache=live_cache, fetcher=live_fetcher)
        if not ok:
            return False, f"replacement not verified live: {reason}", {}
        live_metas[directory] = meta
    fetch_meta = artifact_meta_fetcher or (
        lambda aid: download_artifact_metadata(aid, api_url, repo, token, sleep=sleep))
    try:
        artifact_metas = fetch_meta(str(artifact.get("id")))
    except Exception:  # noqa: BLE001
        artifact_metas = None
    if not artifact_metas:
        return False, "artifact content unavailable; geographic coverage cannot be established", {}
    for directory in dirs:
        art_meta = artifact_metas.get(directory)
        if art_meta is None:
            return False, f"artifact lacks {directory}/metadata.json; coverage cannot be established", {}
        if coverage_signature(art_meta) != coverage_signature(live_metas[directory]):
            return False, f"coverage signature mismatch for {directory}", {}
        if not coverage_signature(live_metas[directory]):
            return False, f"live metadata for {directory} carries no coverage signature", {}
    details = {"product_dirs": dirs, "replacement_runs": replacement_runs,
               "replacement_manifests": replacement_manifests}
    return True, ("verified live replacement with equivalent coverage for "
                  + ", ".join(dirs)), details


def evaluate_transport_replacement(artifact, state, *, mode, parity_ok=False,
                                   base_url="", live_cache=None,
                                   live_fetcher=None):
    """Transport artifacts are replaced by the verified current deployment."""
    aid = str(artifact.get("id"))
    last = state.get("last_deployment") or {}
    active = str((last.get("transport_artifact") or {}).get("artifact_id") or "")
    if mode == "publisher":
        if parity_ok:
            return True, "transport superseded by verified live deployment", {}
        return False, "transport replacement not verified live (no parity)", {}
    if aid == active:
        return False, "active transport artifact", {}
    if last.get("status") != "success":
        return False, "no successful replacement deployment recorded", {}
    created = _parse_time(artifact.get("created_at") or artifact.get("created"))
    recorded = _parse_time(last.get("recorded_utc"))
    if created and recorded and recorded < created:
        return False, "replacement deployment predates transport artifact", {}
    if not base_url and live_fetcher is None:
        return False, "no live base URL configured; replacement unverifiable", {}
    deployed = state.get("deployed") or {}
    if not deployed:
        return False, "no deployed products to verify live", {}
    for directory, entry in sorted(deployed.items()):
        ok, _, reason = live_dir_verification(
            directory, entry, base_url, cache=live_cache, fetcher=live_fetcher)
        if not ok:
            return False, f"current live deployment unverified: {reason}", {}
    return True, (f"superseded by verified live deployment run "
                  f"{last.get('run_id')} manifest {last.get('manifest_sha256')}"), {}


def plan_cleanup(artifacts, state, *, mode, run_id=None, parity_report=None,
                 runs_cache=None, max_deletes=0,
                 api_url="https://api.github.com", repo="",
                 token="", sleep=time.sleep, base_url="",
                 live_fetcher=None, artifact_meta_fetcher=None):
    """Return (decisions, summary). Pure planning with live run-state checks."""
    protected = deployment_protected_ids(state)
    parity_ok, parity_problems = verify_parity(parity_report, state)
    active_transport = str(
        ((state.get("last_deployment") or {}).get("transport_artifact") or {})
        .get("artifact_id") or "")
    pending = state.get("pending")
    problems = []
    if pending:
        problems.append("pending deployment intent present")
    if mode == "publisher" and not parity_ok:
        problems.extend(parity_problems)
    cache = runs_cache or {}

    live_cache = {}
    if max_deletes and max_deletes > 0:
        # Oldest first so the bounded budget deletes the oldest eligible
        # snapshots; evaluation stops once the budget is met instead of
        # downloading every historical artifact in the repository.
        artifacts = sorted(
            artifacts,
            key=lambda a: (not bool(a.get("created_at") or a.get("created")),
                           a.get("created_at") or a.get("created") or ""))
    delete_count = 0
    decisions = []
    for artifact in artifacts:
        aid = str(artifact.get("id"))
        name = str(artifact.get("name") or "")
        owning = str((artifact.get("workflow_run") or {}).get("id")
                     or (run_id if mode in ("publisher", "failed-run") else "")
                     or "")
        size = int(artifact.get("size_in_bytes") or 0)
        decision = {"artifact_id": aid, "name": name, "size": size,
                    "run_id": owning, "created_at": artifact.get("created_at"),
                    "action": "keep", "reason": ""}
        is_snapshot = name.startswith("site-")
        is_transport = name == "github-pages" or name.startswith("github-pages-")

        def _apply(eligible, reason, details=None):
            nonlocal delete_count
            if eligible:
                decision["action"] = "delete"
                delete_count += 1
            decision["reason"] = reason
            if details:
                decision.update(details)

        if not is_historical(name):
            decision["reason"] = "not a historical artifact"
        elif (mode == "sweep" and max_deletes and max_deletes > 0
              and delete_count >= max_deletes):
            decision["reason"] = "deferred by per-sweep deletion budget"
        elif aid in protected:
            decision["reason"] = "protected by pending deployment intent"
        elif aid == active_transport and mode == "sweep":
            decision["reason"] = "active transport artifact"
        elif problems:
            decision["reason"] = "cleanup blocked: " + "; ".join(problems)
        elif mode in ("publisher", "failed-run") and owning != str(run_id):
            # Run-scoped cleanup must never fan out across repository history.
            decision["reason"] = "run-scoped cleanup: artifact belongs to another run"
        elif mode == "failed-run":
            # Failed-run artifacts never became live. Delete only when no
            # covered directory's deployed snapshot came from this run and
            # this is not the active transport artifact.
            if is_transport and aid == active_transport:
                decision["reason"] = "active transport artifact"
            else:
                dirs = artifact_product_dirs(name, state) if is_snapshot else []
                live_dirs = [d for d in dirs
                             if str((state.get("deployed") or {}).get(d, {}).get("run_id") or "") == owning]
                if live_dirs:
                    decision["reason"] = ("artifact is the current live snapshot for "
                                          + ", ".join(live_dirs))
                else:
                    _apply(True, "failed-run artifact never became the live snapshot")
        elif mode == "sweep" and owning not in cache:
            # Never fall back to one API request per artifact when the bulk
            # workflow-run cache is absent or incomplete.
            decision["reason"] = f"owning run {owning} missing from complete workflow-run cache"
        else:
            terminal = True
            if mode == "sweep":
                terminal, status, _conclusion = run_status(
                    api_url, repo, token, owning, cache=cache, sleep=sleep)
                if not terminal:
                    decision["reason"] = f"owning run {owning} is nonterminal ({status})"
            if terminal or mode == "publisher":
                if is_snapshot:
                    eligible, reason, details = evaluate_snapshot_replacement(
                        artifact, state, mode=mode, run_id=run_id,
                        base_url=base_url, parity_ok=parity_ok,
                        live_cache=live_cache, live_fetcher=live_fetcher,
                        artifact_meta_fetcher=artifact_meta_fetcher,
                        token=token, api_url=api_url, repo=repo, sleep=sleep)
                    _apply(eligible, reason, details)
                elif is_transport:
                    eligible, reason, details = evaluate_transport_replacement(
                        artifact, state, mode=mode, parity_ok=parity_ok,
                        base_url=base_url, live_cache=live_cache,
                        live_fetcher=live_fetcher)
                    _apply(eligible, reason, details)
                elif mode == "sweep":
                    _apply(True, f"historical report/diagnostic from terminal run {owning}")
                elif mode == "publisher":
                    _apply(True, f"current verified run {owning} artifact")
        decisions.append(decision)
    if max_deletes and max_deletes > 0:
        candidates = sorted(
            (d for d in decisions if d["action"] == "delete"),
            key=lambda d: (not bool(d.get("created_at")),
                           d.get("created_at") or ""))
        for deferred in candidates[max_deletes:]:
            deferred["action"] = "keep"
            deferred["reason"] = "deferred by per-sweep deletion budget"
    summary = {
        "mode": mode, "total": len(decisions),
        "delete": sum(1 for d in decisions if d["action"] == "delete"),
        "keep": sum(1 for d in decisions if d["action"] == "keep"),
        "delete_bytes": sum(d["size"] for d in decisions
                            if d["action"] == "delete"),
        "blocked": bool(problems), "problems": problems,
    }
    return decisions, summary


@contextlib.contextmanager
def cleanup_lease(path):
    if path is None:
        yield
        return
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise CleanupError(f"cleanup already running: lease {path} exists") from exc
    try:
        os.write(fd, f"{os.getpid()} {time.time()}".encode())
        os.close(fd)
        yield
    finally:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _audit(sink, entry):
    if sink is None:
        return
    sink.write(json.dumps(entry, sort_keys=True) + "\n")
    sink.flush()
    try:
        os.fsync(sink.fileno())
    except (AttributeError, OSError, ValueError):
        pass


def apply_cleanup(decisions, api_url, repo, token, *, confirm=False,
                  audit_sink=None, sleep=time.sleep):
    planned = [d for d in decisions if d["action"] == "delete"]
    summary = {"confirmed": bool(confirm), "planned": len(planned),
               "deleted": 0, "already_absent": 0, "failed": 0,
               "deleted_bytes": 0}
    if not confirm:
        summary["results"] = [{"artifact_id": d["artifact_id"],
                               "status": "dry-run"} for d in planned]
        return summary
    results = []
    base = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts"
    for decision in planned:
        aid = decision["artifact_id"]
        entry = {"artifact_id": aid, "name": decision["name"],
                 "size": decision["size"], "run_id": decision["run_id"],
                 "reason": decision.get("reason", "")}
        for key in ("product_dirs", "replacement_runs",
                    "replacement_manifests"):
            if decision.get(key):
                entry[key] = decision[key]
        _audit(audit_sink, dict(entry, status="attempted"))
        try:
            status, _ = api(f"{base}/{aid}", token, method="DELETE", sleep=sleep)
            if status == 404:
                entry["status"] = "already-absent"
                summary["already_absent"] += 1
            elif status == 204:
                entry["status"] = "deleted"
                summary["deleted"] += 1
                summary["deleted_bytes"] += decision["size"]
            else:
                entry["status"] = f"unexpected:{status}"
                summary["failed"] += 1
        except Exception as exc:  # noqa: BLE001
            entry["status"] = f"failed:{type(exc).__name__}:{exc}"[:200]
            summary["failed"] += 1
        _audit(audit_sink, entry)
        results.append(entry)
    summary["results"] = results
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True,
                        choices=("publisher", "failed-run", "sweep"))
    parser.add_argument("--api-url",
                        default=os.environ.get("GITHUB_API_URL",
                                               "https://api.github.com"))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument("--state", required=True, help="deployment-state JSON")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--parity-report", default="")
    parser.add_argument("--runs-cache", default="")
    parser.add_argument("--audit", default="")
    parser.add_argument("--lease", default="")
    parser.add_argument("--confirm-delete", action="store_true")
    parser.add_argument("--max-deletes", type=int, default=0,
                        help="maximum artifacts to delete in this sweep; 0 is unlimited")
    parser.add_argument("--base-url", default="",
                        help="public Pages base URL for live replacement verification "
                             "(default: derived from --repo owner/name)")
    args = parser.parse_args(argv)
    if not args.base_url and "/" in (args.repo or ""):
        owner, repo_name = args.repo.split("/", 1)
        args.base_url = f"https://{owner}.github.io/{repo_name}"
    token = os.environ.get(args.token_env, "")
    if not args.repo or not token:
        print("FAIL: repo and token are required", file=sys.stderr)
        return 2
    try:
        state = json.loads(Path(args.state).read_text())
    except (OSError, ValueError) as exc:
        print(f"FAIL: unreadable deployment state: {exc}", file=sys.stderr)
        return 2
    cache = {}
    try:
        if args.runs_cache and Path(args.runs_cache).is_file():
            raw = json.loads(Path(args.runs_cache).read_text())
            if isinstance(raw, dict) and "runs" in raw:
                if raw.get("complete") is not True:
                    raise CleanupError("workflow-run cache is incomplete; refusing sweep")
                cache = raw.get("runs") or {}
            else:
                # Legacy conclusion-only caches cannot prove complete pagination.
                raise CleanupError("workflow-run cache lacks completeness metadata; refusing sweep")
        if args.mode in ("publisher", "failed-run"):
            artifacts = fetch_run_inventory(
                args.api_url, args.repo, token, args.run_id)
        else:
            if not args.runs_cache:
                raise CleanupError("sweep requires a complete --runs-cache")
            artifacts = fetch_inventory(args.api_url, args.repo, token)
        decisions, plan_summary = plan_cleanup(
            artifacts, state, mode=args.mode, run_id=args.run_id,
            parity_report=args.parity_report, runs_cache=cache,
            max_deletes=(args.max_deletes if args.mode == "sweep" else 0),
            api_url=args.api_url, repo=args.repo, token=token,
            base_url=args.base_url)
        audit_stream = open(args.audit, "a", encoding="utf-8") if args.audit else None
        try:
            with cleanup_lease(args.lease):
                result = apply_cleanup(
                    decisions, args.api_url, args.repo, token,
                    confirm=args.confirm_delete, audit_sink=audit_stream)
        finally:
            if audit_stream:
                audit_stream.close()
    except (CleanupError, OSError, urllib.error.HTTPError) as exc:
        print(f"FAIL: zero-history cleanup aborted: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"plan": plan_summary, "applied": result}, indent=1,
                     sort_keys=True))
    if result["failed"]:
        print(f"FAIL: {result['failed']} artifact deletion(s) failed",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
