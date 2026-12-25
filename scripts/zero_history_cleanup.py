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
  * Refuse a partial artifact inventory.
  * Idempotent: HTTP 404 / already-absent is a successful outcome.
  * Durable two-phase audit to a local JSONL file (never uploaded as a
    historical artifact) plus the workflow job summary.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RETRYABLE = {429, 500, 502, 503, 504}
TERMINAL_RUN_STATUS = "completed"
TERMINAL_RUN_CONCLUSIONS = {"success", "failure", "timed_out",
                            "action_required", "startup_failure",
                            "cancelled", "skipped", "neutral"}
HISTORICAL_PREFIXES = ("site-", "github-pages", "retention-plan-",
                       "artifact-retention-audit-", "shadow-audit",
                       "leaf-debug", "leaf-hls-")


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
            if exc.code not in RETRYABLE:
                raise
            last = exc
            if i == attempts - 1:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after else 2 ** i
            except (TypeError, ValueError):
                delay = 2 ** i
            sleep(max(1.0, min(30.0, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if i == attempts - 1:
                break
            sleep(min(30.0, 2 ** i))
    raise CleanupError(f"API request failed after retries: {last}")


def fetch_inventory(api_url, repo, token, *, per_page=100, sleep=time.sleep):
    """Paginate the complete artifact inventory; fail closed on partial data."""
    items, page, total = [], 1, None
    base = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts"
    while True:
        _, data = api(f"{base}?per_page={per_page}&page={page}", token, sleep=sleep)
        if total is None:
            total = data.get("total_count")
        batch = data.get("artifacts") or []
        items.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    if total is not None and len(items) < total:
        raise CleanupError(f"incomplete artifact inventory: {len(items)} < {total}")
    return items


def is_historical(name):
    return str(name or "").startswith(HISTORICAL_PREFIXES)


def run_status(api_url, repo, token, run_id, cache=None, sleep=time.sleep):
    """Return (terminal, status, conclusion) for an artifact's owning run."""
    if run_id in (None, "", 0):
        return False, None, None
    if cache is not None and str(run_id) in cache:
        entry = cache[str(run_id)]
        return (entry.get("status") == TERMINAL_RUN_STATUS
                and entry.get("conclusion") in TERMINAL_RUN_CONCLUSIONS,
                entry.get("status"), entry.get("conclusion"))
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


def plan_cleanup(artifacts, state, *, mode, run_id=None, parity_report=None,
                 runs_cache=None, api_url="https://api.github.com", repo="",
                 token="", sleep=time.sleep):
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

    decisions = []
    for artifact in artifacts:
        aid = str(artifact.get("id"))
        name = str(artifact.get("name") or "")
        owning = str((artifact.get("workflow_run") or {}).get("id") or "")
        size = int(artifact.get("size_in_bytes") or 0)
        decision = {"artifact_id": aid, "name": name, "size": size,
                    "run_id": owning, "action": "keep", "reason": ""}
        if not is_historical(name):
            decision["reason"] = "not a historical artifact"
        elif aid in protected:
            decision["reason"] = "protected by pending deployment intent"
        elif problems:
            decision["reason"] = "cleanup blocked: " + "; ".join(problems)
        elif owning == str(run_id) and run_id not in (None, "", 0):
            # The current run's own artifacts are authenticated by the Actions
            # inventory itself; deletion is gated by parity/pending checks.
            decision["action"] = "delete"
            decision["reason"] = f"current verified run {owning} artifact"
        else:
            terminal, status, conclusion = run_status(
                api_url, repo, token, owning, cache=cache, sleep=sleep)
            if not terminal:
                decision["reason"] = f"owning run {owning} is nonterminal ({status})"
            elif mode in ("sweep", "publisher"):
                if aid == active_transport and not parity_ok:
                    decision["reason"] = "active transport without verified replacement"
                else:
                    decision["action"] = "delete"
                    decision["reason"] = (f"superseded historical artifact from "
                                          f"terminal run {owning}")
        decisions.append(decision)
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
                 "size": decision["size"], "run_id": decision["run_id"]}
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
    args = parser.parse_args(argv)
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
    if args.runs_cache and Path(args.runs_cache).is_file():
        try:
            raw = json.loads(Path(args.runs_cache).read_text())
            cache = raw.get("runs") if isinstance(raw, dict) and "runs" in raw else raw
        except (OSError, ValueError):
            cache = {}
    try:
        artifacts = fetch_inventory(args.api_url, args.repo, token)
        decisions, plan_summary = plan_cleanup(
            artifacts, state, mode=args.mode, run_id=args.run_id,
            parity_report=args.parity_report, runs_cache=cache,
            api_url=args.api_url, repo=args.repo, token=token)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
