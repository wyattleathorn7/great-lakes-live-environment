#!/usr/bin/env python3
"""Deployment-aware retention for historical gradient snapshot artifacts.

Policy (per gradient, never globally):

A. current deployed snapshot ......... keep while current
B. pending / ambiguous / unclassified . keep
C. superseded ........................ keep 7 full days after the *superseding
                                       successful deployment*, then eligible
D. unknown ........................... keep forever

An artifact is only classifiable when authoritative deployment lineage can
identify it: the deployment state records its transport artifact, its run and
its source identity.  Everything else is ``unknown`` and retained.  Artifacts
are never deleted by age, run, name prefix or workflow.

Modes:
    plan   -- read-only classification; writes a JSONL audit and a summary
    delete -- requires --confirm-delete; revalidates every candidate first
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GRACE = dt.timedelta(days=7)
TRANSPORT_PREFIX = "github-pages"
GRADIENT_PREFIX = "site-"
COVERAGE_SUFFIXES = ("_basin", "_continental", "_global")
# Strict published-gradient naming convention. A name that does not match is
# never treated as a gradient snapshot, and a matching name is still retained
# unless the authoritative deployment index knows the family.
GRADIENT_NAME_RE = re.compile(r"^site-(?P<gradient>[a-z0-9][a-z0-9_\-]*)$")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# GitHub workflow-run statuses are queued, in_progress, completed, requested,
# waiting, pending.  Only a completed run is provably terminal.
TERMINAL_RUN_STATUSES = {"completed"}


def _parse_iso(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def artifact_kind(name):
    if name == TRANSPORT_PREFIX or name.startswith(TRANSPORT_PREFIX + "-"):
        return "transport"
    if GRADIENT_NAME_RE.match(name):
        return "gradient"
    return "other"


def gradient_of(name):
    match = GRADIENT_NAME_RE.match(name)
    return match.group("gradient") if match else None


def root_gradient(directory):
    for suffix in COVERAGE_SUFFIXES:
        if directory.endswith(suffix):
            return directory[:-len(suffix)]
    return directory


def load_artifacts(path):
    """Lenient loader used for reporting and planning."""
    rows, _ = _parse_inventory(path, strict=False)
    return rows


def _parse_inventory(path, strict):
    rows = []
    with open(path, encoding="utf-8") as stream:
        header_line = stream.readline().rstrip("\n")
        header = header_line.split("\t")
        expected = {"id", "name", "size", "run_id"}
        if strict and not expected.issubset(header):
            raise ValueError(f"{path}: inventory header missing {sorted(expected - set(header))}")
        for number, line in enumerate(stream, start=2):
            values = line.rstrip("\n").split("\t")
            if len(values) != len(header):
                if strict:
                    raise ValueError(f"{path}:{number}: malformed inventory row")
                continue
            row = dict(zip(header, values))
            try:
                row["id"] = int(row["id"])
                row["size"] = int(row.get("size") or 0)
            except (TypeError, ValueError):
                if strict:
                    raise ValueError(f"{path}:{number}: non-numeric artifact id/size")
                continue
            rows.append(row)
    return rows, header


def inventory_meta_path(path):
    return Path(str(path) + ".meta.json")


def validate_inventory(path):
    """Strict, fail-closed inventory loader for destructive processing.

    Missing completeness metadata means zero deletion eligibility.
    """
    meta_path = inventory_meta_path(path)
    if not meta_path.is_file():
        raise ValueError(f"{meta_path}: completeness metadata missing")
    meta = json.loads(meta_path.read_text())
    if meta.get("complete") is not True:
        raise ValueError(f"{meta_path}: inventory is not marked complete "
                         f"({meta.get('error') or 'unknown reason'})")
    rows, _ = _parse_inventory(path, strict=True)
    if meta.get("artifacts_written") != len(rows):
        raise ValueError(
            f"{path}: {len(rows)} rows != recorded {meta.get('artifacts_written')}")
    total = meta.get("total_count")
    if not isinstance(total, int) or total < 0:
        raise ValueError(f"{meta_path}: missing total_count")
    if len(rows) < total:
        raise ValueError(f"{path}: truncated inventory ({len(rows)} < {total})")
    unique = {}
    for row in rows:
        key = row["id"]
        if key in unique and unique[key] != row:
            raise ValueError(f"{path}: conflicting duplicate artifact {key}")
        unique[key] = row
    return list(unique.values())


def build_index(state):
    """Per-gradient authoritative deployment index from committed state."""
    index = {}

    def bucket(gradient):
        return index.setdefault(gradient, {
            "current_runs": set(), "high_water_runs": set(),
            "pending_runs": set(), "success": []})

    for directory, entry in (state.get("deployed") or {}).items():
        if entry.get("run_id"):
            bucket(root_gradient(directory))["current_runs"].add(str(entry["run_id"]))
    for directory, entry in (state.get("high_water") or {}).items():
        if entry.get("run_id"):
            bucket(root_gradient(directory))["high_water_runs"].add(
                str(entry["run_id"]))
    pending = state.get("pending")
    if pending:
        for directory in (pending.get("products") or {}):
            bucket(root_gradient(directory))["pending_runs"].add(
                str(pending.get("run_id")))
        transport = pending.get("transport_artifact") or {}
        gradient = gradient_of(transport.get("name") or "")
        if gradient:
            bucket(gradient)["pending_runs"].add(str(pending.get("run_id")))

    records = list(state.get("history") or [])
    if state.get("last_deployment"):
        records.append(state["last_deployment"])
    seen = set()
    for record in records:
        if record.get("status") != "success":
            continue
        key = (record.get("run_id"), record.get("recorded_utc"),
               record.get("manifest_sha256"))
        if key in seen:
            continue
        seen.add(key)
        transport = record.get("transport_artifact") or {}
        gradient = gradient_of(transport.get("name") or "")
        when = _parse_iso(record.get("recorded_utc"))
        if not gradient or when is None:
            continue
        bucket(gradient)["success"].append({
            "run_id": str(record.get("run_id")),
            "when": when,
            "artifact_id": transport.get("artifact_id"),
            "run_head_sha": transport.get("run_head_sha"),
            "page_url": record.get("page_url"),
        })
    for value in index.values():
        value["success"].sort(key=lambda item: item["when"])
    return index


def _index_key(gradient, index):
    """Resolve a published family name to the authoritative index key.

    Exact match wins.  Hyphenated artifact names (site-gamefish-walleye) may
    map to underscore product directories (gamefish_walleye) only when the
    alias exists exactly once; anything else stays unknown and retained.
    """
    if gradient in index:
        return gradient
    alias = gradient.replace("-", "_")
    return alias if alias in index else None


def classify(artifact, index, now):
    name = str(artifact.get("name") or "")
    kind = artifact_kind(name)
    result = {
        "artifact_id": artifact.get("id"),
        "name": name,
        "size": int(artifact.get("size") or 0),
        "created": artifact.get("created"),
        "kind": kind,
        "gradient": None,
        "status": kind,
        "eligible": False,
        "reason": "not a gradient snapshot",
        "superseding": None,
        "eligible_at": None,
    }
    if kind != "gradient":
        return result
    gradient = gradient_of(name)
    result["gradient"] = gradient
    info = index.get(_index_key(gradient, index)) if gradient else None
    run = str(artifact.get("run_id") or "")
    if not info:
        result.update(status="unknown",
                      reason="no authoritative deployment record for gradient")
        return result
    if run and run in info["current_runs"]:
        result.update(status="current", reason="current deployed snapshot")
        return result
    if run and run in info["high_water_runs"]:
        result.update(status="high_water",
                      reason="historical high-water snapshot retained")
        return result
    if run and run in info["pending_runs"]:
        result.update(status="pending", reason="pending/ambiguous deployment")
        return result
    record = next((r for r in info["success"]
                   if r["artifact_id"] is not None
                   and str(r["artifact_id"]) == str(artifact.get("id"))), None)
    if record is None:
        result.update(status="unknown",
                      reason="artifact not identified by a deployment record")
        return result
    head = artifact.get("head_sha")
    if record.get("run_head_sha") and head and record["run_head_sha"] != head:
        result.update(status="unknown",
                      reason="artifact source identity does not match record")
        return result
    later = [r for r in info["success"] if r["when"] > record["when"]]
    if not later:
        result.update(status="unknown",
                      reason="no superseding successful deployment recorded")
        return result
    superseding = later[0]
    eligible_at = superseding["when"] + GRACE
    result.update(
        status="superseded",
        superseding={"run_id": superseding["run_id"],
                     "recorded_utc": superseding["when"].isoformat(),
                     "page_url": superseding.get("page_url")},
        eligible_at=eligible_at.isoformat(),
        eligible=now >= eligible_at,
        reason=("seven-day grace elapsed" if now >= eligible_at
                else "within seven-day grace after superseding deployment"))
    return result


def plan(artifacts, state, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    index = build_index(state)
    return [classify(artifact, index, now) for artifact in artifacts]


def summarize(records):
    summary = {
        "total_count": len(records), "total_bytes": 0,
        "eligible_count": 0, "eligible_bytes": 0,
        "by_status": {}, "by_kind": {}, "by_gradient": {},
    }
    for record in records:
        size = int(record.get("size") or 0)
        summary["total_bytes"] += size
        for field, key in (("by_status", "status"), ("by_kind", "kind"),
                           ("by_gradient", "gradient")):
            bucket = summary[field].setdefault(record.get(key) or "(none)",
                                              {"count": 0, "bytes": 0})
            bucket["count"] += 1
            bucket["bytes"] += size
        if record.get("eligible"):
            summary["eligible_count"] += 1
            summary["eligible_bytes"] += size
    return summary


def inventory(fetch_page, page_size=100):
    """Paginate the artifacts API; a partial failure is marked incomplete."""
    artifacts, page, error, total_count = [], 1, None, None
    while True:
        try:
            data = fetch_page(page)
        except Exception as exc:  # noqa: BLE001 - report, never guess
            error = f"{type(exc).__name__}: {exc}"
            break
        if total_count is None:
            total_count = data.get("total_count")
        items = data.get("artifacts") or []
        artifacts.extend(items)
        if len(items) < page_size:
            break
        page += 1
    complete = error is None and (total_count is None
                                  or len(artifacts) >= total_count)
    return {"artifacts": artifacts, "complete": complete, "error": error,
            "total_count": total_count, "pages": page}


def _emit_audit(audit_sink, entry):
    if audit_sink is None:
        return
    try:
        audit_sink(entry)
    except OSError as exc:
        raise RuntimeError(
            f"durable audit write failed; stopping destructive work: {exc}"
        ) from exc


def delete_eligible(records, delete_fn, revalidate_fn, audit_sink=None):
    """Delete only candidates that still validate; return the audit records.

    The audit is two-phase: an ``attempted`` record is made durable BEFORE the
    delete call, and the outcome afterwards.  If the sink fails, destructive
    processing stops immediately.
    """
    audit = []
    for record in records:
        if not record.get("eligible"):
            continue
        fresh = revalidate_fn(record)
        entry = {
            "artifact_id": record.get("artifact_id"),
            "name": record.get("name"),
            "size": record.get("size"),
            "gradient": record.get("gradient"),
            "created": record.get("created"),
            "superseding": record.get("superseding"),
            "eligible_at": record.get("eligible_at"),
            "owning_run_id": record.get("run_id"),
            "run_status": fresh.get("run_status"),
            "run_status_verified": bool(fresh.get("run_status_verified")),
        }
        if not fresh.get("eligible"):
            entry.update(deletion="skipped",
                         deletion_reason=fresh.get("reason", "no longer eligible"))
            _emit_audit(audit_sink, entry)
            audit.append(entry)
            continue

        _emit_audit(audit_sink, dict(entry, deletion="attempted"))
        try:
            delete_fn(record["artifact_id"])
        except Exception as exc:  # noqa: BLE001
            entry.update(deletion="failed", deletion_reason=str(exc))
        else:
            entry.update(deletion="deleted", deletion_reason="")
        _emit_audit(audit_sink, entry)
        audit.append(entry)
    return audit


def check_run_status(run_id, fetch_run):
    """Fail closed unless the owning run is provably terminal.

    Returns (ok, status, reason).  Missing, malformed, nonterminal or
    unavailable run information is never treated as permission to delete.
    """
    if run_id in (None, ""):
        return False, None, "owning run id unavailable"
    try:
        run = fetch_run(run_id)
    except Exception as exc:  # noqa: BLE001 - unknown means protected
        return False, None, f"run lookup failed: {type(exc).__name__}: {exc}"
    if not isinstance(run, dict):
        return False, None, "malformed run response"
    status = run.get("status")
    if status not in TERMINAL_RUN_STATUSES:
        return False, status, f"owning run status {status!r} is nonterminal or unknown"
    return True, status, ""


def revalidate_candidate(record, *, fetch_artifact, fetch_run, load_state, now):
    """Fresh identity + ownership + run-status + lineage check before delete."""
    fresh = fetch_artifact(record["artifact_id"])
    if fresh is None:
        return {"eligible": False, "reason": "artifact no longer exists",
                "run_status": None, "run_status_verified": False}
    row = artifact_row(fresh)
    if str(row.get("run_id")) != str(record.get("run_id")):
        return {"eligible": False,
                "reason": (f"artifact ownership changed: run {row.get('run_id')} "
                           f"!= planned {record.get('run_id')}"),
                "run_status": None, "run_status_verified": False}
    ok, status, reason = check_run_status(row.get("run_id"), fetch_run)
    if not ok:
        return {"eligible": False, "reason": reason, "run_status": status,
                "run_status_verified": False}
    result = plan([row], load_state(), now)[0]
    result["run_status"] = status
    result["run_status_verified"] = True
    return result


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        tmp.replace(path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _api_headers(token):
    return {"Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "great-lakes-live-environment retention/1"}


def api_request(url, token, *, method="GET", max_attempts=5, timeout=60,
                sleep=time.sleep):
    """Bounded retry for 429/5xx with Retry-After and exponential backoff.

    Permanent errors (401/403/404/422) are raised immediately.  Exhausted
    retries raise the last transient error; callers must treat that as
    "unknown", never as permission to delete.
    """
    request = urllib.request.Request(
        url, method=method, headers=_api_headers(token))
    last_error = None
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                return json.loads(body) if body else None
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS:
                raise
            last_error = exc
            if attempt == max_attempts - 1:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after else 2 ** attempt
            except (TypeError, ValueError):
                delay = 2 ** attempt
            sleep(max(1.0, min(30.0, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break
            sleep(min(30.0, 2 ** attempt))
    raise last_error


def fetch_page_api(api_url, repo, token, page, per_page=100, timeout=60):
    url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts"
           f"?per_page={per_page}&page={page}")
    return api_request(url, token, timeout=timeout)


def fetch_artifact_api(api_url, repo, token, artifact_id, timeout=30):
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/{artifact_id}"
    return api_request(url, token, timeout=timeout)


def fetch_run_api(api_url, repo, token, run_id, timeout=30):
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/runs/{run_id}"
    return api_request(url, token, timeout=timeout)


def delete_artifact_api(api_url, repo, token, artifact_id, timeout=30):
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/{artifact_id}"
    api_request(url, token, method="DELETE", timeout=timeout)
    return 204


def artifact_row(data):
    run = data.get("workflow_run") or {}
    return {"id": data.get("id"), "name": data.get("name"),
            "size": data.get("size_in_bytes", 0),
            "created": data.get("created_at"),
            "run_id": run.get("id"), "head_sha": run.get("head_sha")}


def write_inventory(path, artifacts, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "name", "size", "created", "expires", "expired",
               "digest", "run_id", "head_sha", "head_branch"]
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            stream.write("\t".join(columns) + "\n")
            for artifact in artifacts:
                run = artifact.get("workflow_run") or {}
                values = [artifact.get("id"), artifact.get("name"),
                          artifact.get("size_in_bytes"),
                          artifact.get("created_at"), artifact.get("expires_at"),
                          artifact.get("expired"), artifact.get("digest"),
                          run.get("id"), run.get("head_sha"),
                          run.get("head_branch")]
                stream.write("\t".join("" if v is None else str(v)
                                       for v in values) + "\n")
        tmp.replace(path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    if meta is not None:
        meta_path = inventory_meta_path(path)
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp-part")
        try:
            tmp_meta.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
            tmp_meta.replace(meta_path)
        finally:
            try:
                tmp_meta.unlink()
            except FileNotFoundError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_inv = sub.add_parser("inventory")
    p_inv.add_argument("--api-url",
                       default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    p_inv.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p_inv.add_argument("--token-env", default="GITHUB_TOKEN")
    p_inv.add_argument("--out", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--artifacts", required=True)
    p_plan.add_argument("--state", required=True)
    p_plan.add_argument("--now")
    p_plan.add_argument("--out", required=True)
    p_plan.add_argument("--summary")
    p_delete = sub.add_parser("delete")
    p_delete.add_argument("--artifacts", required=True)
    p_delete.add_argument("--state", required=True)
    p_delete.add_argument("--now")
    p_delete.add_argument("--audit", required=True)
    p_delete.add_argument("--api-url",
                          default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    p_delete.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p_delete.add_argument("--token-env", default="GITHUB_TOKEN")
    p_delete.add_argument("--confirm-delete", action="store_true")
    p_delete.add_argument("--expected-state-sha", required=True,
                          help="deployment-state ref SHA captured during inventory")
    p_delete.add_argument("--state-sha", required=True,
                          help="deployment-state ref SHA re-read under the lock")
    args = parser.parse_args(argv)

    if args.command == "inventory":
        token = os.environ.get(args.token_env, "")
        if not args.repo or not token:
            print("FAIL: repo and token are required", file=sys.stderr)
            return 2
        result = inventory(
            lambda page: fetch_page_api(args.api_url, args.repo, token, page))
        meta = {"schema": 1, "complete": bool(result["complete"]),
                "total_count": result["total_count"],
                "artifacts_written": len(result["artifacts"]),
                "pages": result["pages"], "error": result["error"],
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
                "api_url": args.api_url, "repo": args.repo}
        write_inventory(args.out, result["artifacts"], meta)
        if not result["complete"]:
            print(f"FAIL: incomplete inventory: {result['error']}",
                  file=sys.stderr)
            return 1
        print(f"inventory: {len(result['artifacts'])} artifacts -> {args.out}")
        return 0

    state = (json.loads(Path(args.state).read_text())
             if Path(args.state).is_file() else {})
    artifacts = load_artifacts(args.artifacts)
    now = _parse_iso(args.now) if args.now else None
    records = plan(artifacts, state, now)
    summary = summarize(records)

    if args.command == "plan":
        write_jsonl(args.out, records)
        if args.summary:
            Path(args.summary).write_text(json.dumps(summary, indent=1,
                                                    sort_keys=True) + "\n")
        print(json.dumps(summary, indent=1, sort_keys=True))
        return 0

    if not args.confirm_delete:
        print("refusing to delete without --confirm-delete", file=sys.stderr)
        return 2
    token = os.environ.get(args.token_env, "")
    if not args.repo or not token:
        print("FAIL: repo and token are required", file=sys.stderr)
        return 2
    if not args.expected_state_sha or args.expected_state_sha != args.state_sha:
        print("FAIL: deployment state changed since inventory "
              f"({args.expected_state_sha!r} != {args.state_sha!r}); "
              "nothing deleted", file=sys.stderr)
        return 2
    try:
        strict_rows = validate_inventory(args.artifacts)
    except ValueError as exc:
        print(f"FAIL: refusing destructive mode: {exc}", file=sys.stderr)
        return 2
    records = plan(strict_rows, state, now)

    def revalidate(record):
        try:
            fresh = fetch_artifact_api(args.api_url, args.repo, token,
                                       record["artifact_id"])
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                fresh = None
            else:
                raise
        return revalidate_candidate(
            record,
            fetch_artifact=lambda _artifact_id: fresh,
            fetch_run=lambda run_id: fetch_run_api(
                args.api_url, args.repo, token, run_id),
            load_state=lambda: (json.loads(Path(args.state).read_text())
                                if Path(args.state).is_file() else {}),
            now=dt.datetime.now(dt.timezone.utc))

    audit_path = Path(args.audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    stream = open(audit_path, "a", encoding="utf-8")

    def audit_sink(entry):
        stream.write(json.dumps(entry, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    try:
        audit = delete_eligible(
            records,
            lambda artifact_id: delete_artifact_api(
                args.api_url, args.repo, token, artifact_id),
            revalidate, audit_sink=audit_sink)
    finally:
        stream.close()
    deleted = sum(1 for entry in audit if entry.get("deletion") == "deleted")
    print(f"cleanup: {len(audit)} candidate(s), {deleted} deleted, "
          f"audit -> {args.audit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
