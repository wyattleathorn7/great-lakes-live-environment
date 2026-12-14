#!/usr/bin/env python3
"""Durable deployment lineage state machine.

Repository acceptance (``output/state/publish_ledger.json``) and successful
deployment are separate states.  This module owns the deployed state:

* ``deployed``  -- per product/variant, the last *confirmed deployed* version,
  manifest hash, run id and source commit.
* ``pending``   -- a two-phase deployment intent.  While it exists, no other
  candidate may deploy until it is confirmed or reconciled.
* ``last_deployment`` / ``history`` -- durable evidence of the latest result,
  including rollbacks.

The state file lives on the dedicated ``deployment-state`` Git ref and is
updated with compare-and-swap pushes (see deployment_state_ref.py), so a
concurrent writer can never lose a newer revision.  The live Pages CDN is
never used as state.

CLI:
    check     validate a candidate against repository and deployed state
    begin     write a pending deployment intent
    finish    record success/failure/ambiguity for the pending intent
    reconcile operator decision for an ambiguous pending intent
    show      print the state summary
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import publish_ledger

SCHEMA = 1
DEFAULT_STATE = "deployment_state.json"


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def empty_state():
    return {
        "schema": SCHEMA,
        "revision": 0,
        "updated_utc": None,
        "deployed": {},
        "pending": None,
        "last_deployment": None,
        "history": [],
    }


def load(path):
    path = Path(path)
    if not path.is_file():
        return empty_state()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported deployment state schema")
    if not isinstance(data.get("deployed"), dict):
        raise ValueError(f"{path}: missing deployed mapping")
    if not isinstance(data.get("revision"), int) or data["revision"] < 0:
        raise ValueError(f"{path}: invalid revision")
    return data


def write_atomic(path, state):
    """tmp + fsync + replace; the previous state survives any failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(state, stream, indent=1, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def product_manifest(entry):
    keys = ("source_version", "version_epoch", "processing_epoch",
            "metadata_sha256", "current_png_sha256", "legend_png_sha256")
    payload = {k: entry.get(k) for k in keys}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def manifest(products):
    payload = {d: product_manifest(e) for d, e in sorted(products.items())}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _capture(site):
    return publish_ledger.capture(site)


def compare(state, candidate, ledger=None, allow_rollback=False):
    """Return {'pending', 'missing', 'regressions', 'ledger'} problem lists."""
    result = {"pending": [], "missing": [], "regressions": [], "ledger": []}
    pending = state.get("pending")
    if pending:
        same = pending.get("manifest_sha256") == manifest(candidate)
        if not same:
            result["pending"].append(
                f"pending deployment from run {pending.get('run_id')} "
                f"({pending.get('state')}) must be reconciled first")
    deployed = state.get("deployed", {})
    for directory, entry in sorted(candidate.items()):
        old = deployed.get(directory)
        if old is None:
            continue
        reason = publish_ledger.check_entry(old, entry)
        if reason:
            result["regressions"].append(f"{directory}: {reason}")
    for directory in sorted(deployed):
        if directory not in candidate:
            result["missing"].append(f"{directory}: missing from candidate")
    if ledger is not None:
        for directory, reason in publish_ledger.check_candidate(
                ledger, candidate, require_all=True):
            result["ledger"].append(f"{directory}: {reason}")
    if allow_rollback:
        # An explicit, recorded rollback may move products backwards, but a
        # pending intent and a malformed candidate may never be bypassed.
        result["regressions"] = []
        result["missing"] = []
        result["ledger"] = []
    return result


def check(state, candidate, ledger=None, allow_rollback=False):
    result = compare(state, candidate, ledger, allow_rollback)
    return [p for key in ("pending", "missing", "regressions", "ledger")
            for p in result[key]]


def begin(state, candidate, *, run_id, commit, job, ledger=None,
          allow_rollback=False, reason=None, operator=None):
    problems = check(state, candidate, ledger, allow_rollback)
    if problems:
        raise ValueError("; ".join(problems))
    if allow_rollback and (compare(state, candidate)["regressions"]
                           or compare(state, candidate)["missing"]):
        if not reason or not operator:
            raise ValueError(
                "rollback requires an explicit --reason and --operator")
        rollback = {
            "reason": reason,
            "operator": operator,
            "previous_manifest_sha256": manifest(state.get("deployed", {})),
            "recorded_utc": now_utc(),
        }
    else:
        rollback = None
    new = copy.deepcopy(state)
    new["revision"] = state["revision"] + 1
    new["updated_utc"] = now_utc()
    new["pending"] = {
        "revision": new["revision"],
        "state": "intent",
        "run_id": str(run_id),
        "commit": commit,
        "job": job,
        "created_utc": now_utc(),
        "manifest_sha256": manifest(candidate),
        "products": candidate,
        "rollback": rollback,
    }
    return new


def finish(state, *, status, run_id, page_url=None, note=None):
    pending = state.get("pending")
    if not pending:
        raise ValueError("no pending deployment intent")
    if str(run_id) != pending.get("run_id"):
        raise ValueError(
            f"pending deployment belongs to run {pending.get('run_id')}, "
            f"not {run_id}")
    new = copy.deepcopy(state)
    new["revision"] = state["revision"] + 1
    new["updated_utc"] = now_utc()
    record = {
        "revision": new["revision"],
        "run_id": str(run_id),
        "commit": pending.get("commit"),
        "status": status,
        "manifest_sha256": pending.get("manifest_sha256"),
        "recorded_utc": now_utc(),
        "page_url": page_url,
        "note": note,
    }
    if status == "success":
        previous = {}
        for directory, entry in pending["products"].items():
            if directory in new["deployed"]:
                previous[directory] = new["deployed"][directory]
            new["deployed"][directory] = dict(
                entry, manifest_sha256=product_manifest(entry),
                run_id=str(run_id), commit=pending.get("commit"),
                deployed_utc=now_utc())
        if pending.get("rollback"):
            record["rollback"] = dict(pending["rollback"], previous=previous)
        new["pending"] = None
    elif status == "failed":
        record["note"] = note or "deployment failed"
        new["pending"] = None
    elif status == "ambiguous":
        new["pending"]["state"] = "ambiguous"
        new["pending"]["note"] = note
        record["note"] = note
    else:
        raise ValueError(f"unknown status {status!r}")
    new["last_deployment"] = record
    new["history"] = (new.get("history") or [])[-19:] + [record]
    return new


def reconcile(state, *, decision, run_id, manifest_sha, operator, note,
              page_url=None):
    pending = state.get("pending")
    if not pending:
        raise ValueError("no pending deployment to reconcile")
    if str(run_id) != pending.get("run_id"):
        raise ValueError("run id does not match the pending intent")
    if not operator or not note:
        raise ValueError("reconciliation requires --operator and --note")
    if decision == "keep":
        return state
    if decision == "deployed":
        if manifest_sha != pending.get("manifest_sha256"):
            raise ValueError(
                "evidence manifest does not match the pending candidate; "
                "refusing to mark a different candidate as deployed")
        return finish(state, status="success", run_id=run_id,
                      page_url=page_url,
                      note=f"reconciled by {operator}: {note}")
    if decision == "not-deployed":
        return finish(state, status="failed", run_id=run_id,
                      note=f"reconciled by {operator}: {note}")
    raise ValueError(f"unknown decision {decision!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state", default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check")
    p_check.add_argument("--site", default="site")
    p_check.add_argument("--ledger", default=publish_ledger.DEFAULT_LEDGER)
    p_check.add_argument("--allow-rollback", action="store_true")

    p_begin = sub.add_parser("begin")
    p_begin.add_argument("--site", default="site")
    p_begin.add_argument("--ledger", default=publish_ledger.DEFAULT_LEDGER)
    p_begin.add_argument("--run-id", required=True)
    p_begin.add_argument("--commit", required=True)
    p_begin.add_argument("--job", required=True)
    p_begin.add_argument("--allow-rollback", action="store_true")
    p_begin.add_argument("--reason")
    p_begin.add_argument("--operator")

    p_finish = sub.add_parser("finish")
    p_finish.add_argument("--status", required=True,
                         choices=("success", "failed", "ambiguous"))
    p_finish.add_argument("--run-id", required=True)
    p_finish.add_argument("--page-url")
    p_finish.add_argument("--note")

    p_rec = sub.add_parser("reconcile")
    p_rec.add_argument("--decision", required=True,
                       choices=("deployed", "not-deployed", "keep"))
    p_rec.add_argument("--run-id", required=True)
    p_rec.add_argument("--manifest-sha")
    p_rec.add_argument("--operator", required=True)
    p_rec.add_argument("--note", required=True)
    p_rec.add_argument("--page-url")

    sub.add_parser("show")
    args = parser.parse_args(argv)

    try:
        state = load(args.state)
        if args.command == "check":
            ledger = publish_ledger.load(args.ledger)
            problems = check(state, _capture(args.site), ledger,
                             args.allow_rollback)
            for problem in problems:
                print(f"FAIL {problem}")
            print(f"deployment state: {len(problems)} problem(s), "
                  f"revision {state['revision']}")
            return 1 if problems else 0
        if args.command == "begin":
            ledger = publish_ledger.load(args.ledger)
            new = begin(state, _capture(args.site), run_id=args.run_id,
                        commit=args.commit, job=args.job, ledger=ledger,
                        allow_rollback=args.allow_rollback,
                        reason=args.reason, operator=args.operator)
            write_atomic(args.state, new)
            print(f"deployment intent recorded: revision {new['revision']}, "
                  f"manifest {new['pending']['manifest_sha256'][:16]}")
            return 0
        if args.command == "finish":
            new = finish(state, status=args.status, run_id=args.run_id,
                         page_url=args.page_url, note=args.note)
            write_atomic(args.state, new)
            print(f"deployment result recorded: {args.status}, "
                  f"revision {new['revision']}")
            return 0
        if args.command == "reconcile":
            new = reconcile(state, decision=args.decision, run_id=args.run_id,
                            manifest_sha=args.manifest_sha,
                            operator=args.operator, note=args.note,
                            page_url=args.page_url)
            write_atomic(args.state, new)
            print(f"deployment reconciled: {args.decision}, "
                  f"revision {new['revision']}")
            return 0
        if args.command == "show":
            print(json.dumps({
                "revision": state["revision"],
                "pending": state.get("pending"),
                "last_deployment": state.get("last_deployment"),
                "deployed_products": len(state.get("deployed", {})),
            }, indent=1, sort_keys=True))
            return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
