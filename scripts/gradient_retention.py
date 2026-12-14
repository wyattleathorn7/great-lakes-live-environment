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
import sys
from pathlib import Path

GRACE = dt.timedelta(days=7)
TRANSPORT_PREFIX = "github-pages"
GRADIENT_PREFIX = "site-"
COVERAGE_SUFFIXES = ("_basin", "_continental", "_global")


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
    if name.startswith(GRADIENT_PREFIX):
        return "gradient"
    return "other"


def gradient_of(name):
    return name[len(GRADIENT_PREFIX):] if name.startswith(GRADIENT_PREFIX) else None


def root_gradient(directory):
    for suffix in COVERAGE_SUFFIXES:
        if directory.endswith(suffix):
            return directory[:-len(suffix)]
    return directory


def load_artifacts(path):
    """Load the TSV inventory produced by the Actions artifacts pagination."""
    rows = []
    with open(path, encoding="utf-8") as stream:
        header = stream.readline().rstrip("\n").split("\t")
        for line in stream:
            values = line.rstrip("\n").split("\t")
            if len(values) != len(header):
                continue
            row = dict(zip(header, values))
            row["id"] = int(row["id"]) if row.get("id") else None
            row["size"] = int(row["size"]) if row.get("size") else 0
            rows.append(row)
    return rows


def build_index(state):
    """Per-gradient authoritative deployment index from committed state."""
    index = {}

    def bucket(gradient):
        return index.setdefault(gradient, {
            "current_runs": set(), "pending_runs": set(), "success": []})

    for directory, entry in (state.get("deployed") or {}).items():
        if entry.get("run_id"):
            bucket(root_gradient(directory))["current_runs"].add(str(entry["run_id"]))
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
    info = index.get(gradient)
    run = str(artifact.get("run_id") or "")
    if not info:
        result.update(status="unknown",
                      reason="no authoritative deployment record for gradient")
        return result
    if run and run in info["current_runs"]:
        result.update(status="current", reason="current deployed snapshot")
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
    artifacts, page, error = [], 1, None
    while True:
        try:
            data = fetch_page(page)
        except Exception as exc:  # noqa: BLE001 - report, never guess
            error = f"{type(exc).__name__}: {exc}"
            break
        items = data.get("artifacts") or []
        artifacts.extend(items)
        if len(items) < page_size:
            break
        page += 1
    return {"artifacts": artifacts, "complete": error is None, "error": error}


def delete_eligible(records, delete_fn, revalidate_fn):
    """Delete only candidates that still validate; return the audit records."""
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
        }
        if not fresh.get("eligible"):
            entry.update(deletion="skipped",
                         deletion_reason=fresh.get("reason", "no longer eligible"))
            audit.append(entry)
            continue
        try:
            delete_fn(record["artifact_id"])
        except Exception as exc:  # noqa: BLE001
            entry.update(deletion="failed", deletion_reason=str(exc))
        else:
            entry.update(deletion="deleted", deletion_reason="")
        audit.append(entry)
    return audit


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


def fetch_page_api(api_url, repo, token, page, per_page=100, timeout=60):
    import urllib.request
    url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts"
           f"?per_page={per_page}&page={page}")
    request = urllib.request.Request(url, headers=_api_headers(token))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def fetch_artifact_api(api_url, repo, token, artifact_id, timeout=30):
    import urllib.request
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/{artifact_id}"
    request = urllib.request.Request(url, headers=_api_headers(token))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def delete_artifact_api(api_url, repo, token, artifact_id, timeout=30):
    import urllib.request
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/{artifact_id}"
    request = urllib.request.Request(url, method="DELETE",
                                     headers=_api_headers(token))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status


def artifact_row(data):
    run = data.get("workflow_run") or {}
    return {"id": data.get("id"), "name": data.get("name"),
            "size": data.get("size_in_bytes", 0),
            "created": data.get("created_at"),
            "run_id": run.get("id"), "head_sha": run.get("head_sha")}


def write_inventory(path, artifacts):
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
    args = parser.parse_args(argv)

    if args.command == "inventory":
        token = os.environ.get(args.token_env, "")
        if not args.repo or not token:
            print("FAIL: repo and token are required", file=sys.stderr)
            return 2
        result = inventory(
            lambda page: fetch_page_api(args.api_url, args.repo, token, page))
        write_inventory(args.out, result["artifacts"])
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

    def revalidate(record):
        import urllib.error
        try:
            fresh = fetch_artifact_api(args.api_url, args.repo, token,
                                       record["artifact_id"])
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"eligible": False, "reason": "artifact no longer exists"}
            raise
        current_state = (json.loads(Path(args.state).read_text())
                         if Path(args.state).is_file() else {})
        return plan([artifact_row(fresh)], current_state,
                    dt.datetime.now(dt.timezone.utc))[0]

    audit = delete_eligible(
        records,
        lambda artifact_id: delete_artifact_api(
            args.api_url, args.repo, token, artifact_id),
        revalidate)
    write_jsonl(args.audit, audit)
    deleted = sum(1 for entry in audit if entry.get("deletion") == "deleted")
    print(f"cleanup: {len(audit)} candidate(s), {deleted} deleted, "
          f"audit -> {args.audit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
