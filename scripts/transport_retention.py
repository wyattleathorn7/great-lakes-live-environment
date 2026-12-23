#!/usr/bin/env python3
"""Tiered retention plan for retained Pages payload artifacts.

Implements the approved rollback window without a new storage dependency:

* artifacts referenced by the deployment lineage (pending intent, last
  successful payload, recorded history) are ALWAYS kept;
* everything younger than 24 hours is kept;
* between 24 hours and 30 days, the newest artifact of each UTC day is kept;
* older than 30 days: eligible for deletion (never deleted here).

This command is read-only.  It classifies an artifacts inventory against the
durable deployment state and reports the resulting storage budget so the
window can be reviewed before any deletion is authorized.

Usage:
    python scripts/transport_retention.py plan \
        --artifacts artifacts.tsv --state deployment_state.json \
        --out plan.jsonl --summary summary.json [--now ISO8601]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

TRANSPORT_NAME = "github-pages"


def _parse_time(value):
    value = str(value).replace("Z", "+00:00")
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.timezone.utc)
    return stamp.astimezone(dt.timezone.utc)


def load_inventory(path):
    rows = []
    lines = Path(path).read_text().splitlines()
    if not lines:
        return rows
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        values = line.split("\t")
        row = dict(zip(header, values))
        if row.get("name") != TRANSPORT_NAME:
            continue
        row["id"] = str(row.get("id"))
        row["size"] = int(row.get("size") or 0)
        rows.append(row)
    return rows


def protected_ids(state):
    """Artifact ids the deployment lineage depends on; never candidates."""
    ids = set()

    def collect(record):
        artifact = (record or {}).get("transport_artifact") or {}
        if artifact.get("artifact_id"):
            ids.add(str(artifact["artifact_id"]))

    collect(state.get("pending"))
    collect(state.get("last_payload"))
    for record in state.get("history") or []:
        collect(record)
    return ids


def classify(artifacts, state, *, now=None, hours=24, days=30):
    now = now or dt.datetime.now(dt.timezone.utc)
    protected = protected_ids(state)
    recent = now - dt.timedelta(hours=hours)
    window = now - dt.timedelta(days=days)
    dated = sorted(artifacts, key=lambda a: _parse_time(a["created"]),
                   reverse=True)
    newest_per_day = {}
    for artifact in dated:
        created = _parse_time(artifact["created"])
        if window <= created < recent:
            newest_per_day.setdefault(created.date(), artifact["id"])
    decisions = []
    for artifact in dated:
        created = _parse_time(artifact["created"])
        if artifact["id"] in protected:
            tier, decision = "protected", "keep"
        elif created >= recent:
            tier, decision = "recent_24h", "keep"
        elif created >= window:
            if newest_per_day.get(created.date()) == artifact["id"]:
                tier, decision = "daily_30d", "keep"
            else:
                tier, decision = "daily_30d", "candidate"
        else:
            tier, decision = "expired_30d", "candidate"
        decisions.append({
            "id": artifact["id"], "created": artifact["created"],
            "size": artifact["size"], "tier": tier, "decision": decision,
        })
    return decisions


def summarize(decisions, *, hours=24, days=30):
    summary = {
        "policy": {"transport": TRANSPORT_NAME, "hours_kept_fully": hours,
                   "days_window": days},
        "counts": {}, "bytes": {},
        "projected_kept_bytes": 0, "candidate_bytes": 0,
    }
    for item in decisions:
        key = f"{item['tier']}:{item['decision']}"
        summary["counts"][key] = summary["counts"].get(key, 0) + 1
        summary["bytes"][key] = summary["bytes"].get(key, 0) + item["size"]
        if item["decision"] == "keep":
            summary["projected_kept_bytes"] += item["size"]
        else:
            summary["candidate_bytes"] += item["size"]
    summary["projected_kept_gib"] = round(
        summary["projected_kept_bytes"] / 1073741824, 2)
    summary["candidate_gib"] = round(
        summary["candidate_bytes"] / 1073741824, 2)
    return summary


def plan(artifacts_path, state_path, *, now=None, hours=24, days=30):
    artifacts = load_inventory(artifacts_path)
    state = json.loads(Path(state_path).read_text())
    decisions = classify(artifacts, state, now=now, hours=hours, days=days)
    return decisions, summarize(decisions, hours=hours, days=days)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--artifacts", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--now", default=None)
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    now = _parse_time(args.now) if args.now else None
    try:
        decisions, summary = plan(
            args.artifacts, args.state, now=now, hours=args.hours,
            days=args.days)
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(
        "".join(json.dumps(item) + "\n" for item in decisions))
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["policy"]))
    print(f"kept: {summary['projected_kept_gib']} GiB | "
          f"candidates: {summary['candidate_gib']} GiB | "
          f"decisions: {len(decisions)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
