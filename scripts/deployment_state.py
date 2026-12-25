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
import posixpath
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
        "high_water": {},
        "pending": None,
        "last_deployment": None,
        "last_payload": None,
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
    # Older state files predate high_water; the current deployed set is the
    # best available lower bound and must never be lowered afterwards.
    if not isinstance(data.get("high_water"), dict):
        data["high_water"] = dict(data["deployed"])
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


def _file_digest(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def canonical_payload(entries):
    """Validate, sort and hash [(path, size, sha256)] into a payload manifest."""
    seen = set()
    clean = []
    for path, size, digest in entries:
        if not path or "\\" in path or path.startswith("/"):
            raise ValueError(f"unsafe payload path: {path!r}")
        normalized = posixpath.normpath(path)
        if (normalized != path or normalized == ".."
                or normalized.startswith("../")):
            raise ValueError(f"non-normalized payload path: {path!r}")
        if normalized in seen:
            raise ValueError(f"duplicate normalized payload path: {path!r}")
        seen.add(normalized)
        clean.append({"path": normalized, "bytes": int(size),
                      "sha256": digest})
    clean.sort(key=lambda entry: entry["path"])
    manifest_obj = {"schema": 1, "files": clean}
    canonical = json.dumps(manifest_obj, sort_keys=True,
                           separators=(",", ":")).encode()
    return manifest_obj, hashlib.sha256(canonical).hexdigest()


def payload_manifest(site_root):
    """Cryptographically identify every regular file under site_root."""
    site_root = Path(site_root)
    if not site_root.is_dir():
        raise ValueError(f"{site_root}: site directory does not exist")
    entries = []
    for dirpath, dirnames, filenames in os.walk(site_root, followlinks=False):
        base = Path(dirpath)
        for name in list(dirnames):
            if (base / name).is_symlink():
                raise ValueError(
                    "symlink not allowed in payload: "
                    f"{(base / name).relative_to(site_root).as_posix()}")
        for name in filenames:
            path = base / name
            rel = path.relative_to(site_root).as_posix()
            if path.is_symlink():
                raise ValueError(f"symlink not allowed in payload: {rel}")
            if not path.is_file():
                raise ValueError(f"not a regular file in payload: {rel}")
            size, digest = _file_digest(path)
            entries.append((rel, size, digest))
    return canonical_payload(entries)


def _capture(site):
    return publish_ledger.capture(site)


def compare(state, candidate, ledger=None, allow_rollback=False,
            payload_sha=None, require_all=True):
    """Return {'pending', 'missing', 'regressions', 'ledger'} problem lists.

    Regressions are checked against BOTH the current deployed state and the
    historical high-water mark, so an intentional rollback never disables
    protection against an unrelated stale candidate.
    """
    result = {"pending": [], "missing": [], "regressions": [], "ledger": []}
    pending = state.get("pending")
    if pending:
        if payload_sha is not None:
            same = pending.get("manifest_sha256") == payload_sha
        else:
            same = (pending.get("products_manifest_sha256")
                    == manifest(candidate))
        if not same:
            result["pending"].append(
                f"pending deployment from run {pending.get('run_id')} "
                f"({pending.get('state')}) must be reconciled first")
    floors = {}
    for label in ("deployed", "high_water"):
        for directory, entry in state.get(label, {}).items():
            floors.setdefault(directory, []).append((label, entry))
    for directory, entry in sorted(candidate.items()):
        for label, old in floors.get(directory, []):
            reason = publish_ledger.check_entry(old, entry)
            if reason:
                result["regressions"].append(
                    f"{directory}: {reason} ({label})")
    if require_all:
        for directory in sorted(floors):
            if directory in (state.get("retired") or {}):
                # Explicitly retired products may disappear from the candidate;
                # their high-water entry is retained for stale-resurrection checks.
                continue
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


def check(state, candidate, ledger=None, allow_rollback=False,
          payload_sha=None, require_all=True):
    result = compare(state, candidate, ledger, allow_rollback, payload_sha,
                     require_all=require_all)
    return [p for key in ("pending", "missing", "regressions", "ledger")
            for p in result[key]]


def begin(state, candidate, *, run_id, commit, job, ledger=None,
          allow_rollback=False, reason=None, operator=None,
          payload=None, payload_sha=None, products=None):
    if payload is None or payload_sha is None:
        raise ValueError("complete payload manifest is required")
    # Fast-lane payloads include the full live site as a deployment base, but
    # only validated artifact products are candidates for this publication.
    if products is not None:
        selected = tuple(products)
        candidate = {name: entry for name, entry in candidate.items()
                     if any(name == product or name.startswith(product + "_")
                            for product in selected)}
        if not candidate:
            raise ValueError("scoped deployment contains no selected product metadata")
        ledger = None  # The artifact persistence gate already checked these products.
    problems = check(state, candidate, ledger, allow_rollback, payload_sha,
                     require_all=products is None)
    if problems:
        raise ValueError("; ".join(problems))
    if allow_rollback and (
            compare(state, candidate, require_all=products is None)["regressions"]
            or compare(state, candidate, require_all=products is None)["missing"]):
        if not reason or not operator:
            raise ValueError(
                "rollback requires an explicit --reason and --operator")
        rollback = {
            "reason": reason,
            "operator": operator,
            "previous_manifest_sha256": manifest(state.get("deployed", {})),
            "high_water_manifest_sha256": manifest(state.get("high_water", {})),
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
        "manifest_sha256": payload_sha,
        "payload": payload,
        "products_manifest_sha256": manifest(candidate),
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
    if pending.get("transport_artifact"):
        record["transport_artifact"] = pending["transport_artifact"]
    if status == "success":
        previous = {}
        for directory, entry in pending["products"].items():
            recorded = dict(
                entry, manifest_sha256=product_manifest(entry),
                run_id=str(run_id), commit=pending.get("commit"),
                deployed_utc=now_utc())
            existing = new["deployed"].get(directory)
            if (existing is not None
                    and existing.get("manifest_sha256")
                    == recorded["manifest_sha256"]):
                # This run published the site but did not change the product:
                # keep the identity of the run that actually changed it.
                recorded = existing
            else:
                if existing is not None:
                    previous[directory] = existing
                new["deployed"][directory] = recorded
            high = new["high_water"].get(directory)
            # High-water only ever moves forward: a rollback keeps the
            # historical maximum so an unrelated stale candidate cannot
            # ride on the rollback authorization.
            if high is None or publish_ledger.check_entry(high, recorded) is None:
                new["high_water"][directory] = recorded
        files = pending.get("payload", {}).get("files", [])
        new["last_payload"] = {
            "manifest_sha256": pending.get("manifest_sha256"),
            "file_count": len(files),
            "total_bytes": sum(int(f.get("bytes", 0)) for f in files),
            "run_id": str(run_id),
            "commit": pending.get("commit"),
            "deployed_utc": now_utc(),
        }
        if pending.get("transport_artifact"):
            new["last_payload"]["transport_artifact"] = \
                pending["transport_artifact"]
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


def retire(state, *, product, reason, operator):
    """Retire a discontinued product without lowering high-water or history.

    The product's final deployed/high-water entries are snapshotted under
    ``retired``. Later candidates may omit it, but if it ever reappears the
    normal regression checks still apply against the retained high-water.
    """
    if not product or not reason or not operator:
        raise ValueError("retire requires a product, reason and operator")
    if state.get("pending"):
        raise ValueError("cannot retire a product while a deployment is pending")
    retired = dict(state.get("retired") or {})
    if product in retired:
        return copy.deepcopy(state)
    deployed = (state.get("deployed") or {}).get(product)
    high_water = (state.get("high_water") or {}).get(product)
    if deployed is None and high_water is None:
        raise ValueError(f"{product!r} is not present in deployment state")
    retired[product] = {
        "retired_utc": now_utc(),
        "reason": reason,
        "operator": operator,
        "deployed": deployed,
        "high_water": high_water,
    }
    new = copy.deepcopy(state)
    new["revision"] = state["revision"] + 1
    new["updated_utc"] = now_utc()
    new["retired"] = retired
    return new


def reconcile(state, *, decision, run_id, revision, commit, job, manifest_sha,
              deployment_id=None, evidence_url=None, operator, note,
              page_url=None, artifact_id=None, artifact_digest=None):
    """Resolve a pending intent using recorded, checkable evidence identity.

    ``deployed`` can only mark the exact pending candidate (revision, run,
    commit, job and manifest must all match) and requires a deployment id and
    evidence URL.  It cannot turn an arbitrary deployment record into proof
    of a different artifact, and it never discards the high-water mark.
    """
    pending = state.get("pending")
    if not pending:
        last = state.get("last_deployment") or {}
        if (decision == "deployed" and last.get("status") == "success"
                and str(run_id) == str(last.get("run_id"))
                and manifest_sha == last.get("manifest_sha256")):
            return state  # idempotent retry of an already recorded success
        if (decision == "not-deployed" and last.get("status") == "failed"
                and str(run_id) == str(last.get("run_id"))):
            return state  # idempotent retry of an already recorded failure
        raise ValueError("no pending deployment to reconcile")
    if str(run_id) != pending.get("run_id"):
        raise ValueError("run id does not match the pending intent")
    if revision is None or int(revision) != pending.get("revision"):
        raise ValueError("revision does not match the pending intent")
    if commit != pending.get("commit"):
        raise ValueError("commit does not match the pending intent")
    if job != pending.get("job"):
        raise ValueError("job does not match the pending intent")
    if not operator or not note:
        raise ValueError("reconciliation requires --operator and --note")
    if decision == "keep":
        return state
    if decision == "deployed":
        if manifest_sha != pending.get("manifest_sha256"):
            raise ValueError(
                "evidence manifest does not match the pending candidate; "
                "refusing to mark a different candidate as deployed")
        if not deployment_id or not evidence_url:
            raise ValueError(
                "marking a deployment as successful requires --deployment-id "
                "and --evidence-url")
        transport = pending.get("transport_artifact") or {}
        if not transport:
            raise ValueError(
                "pending intent has no recorded artifact identity; "
                "refusing to mark it deployed")
        if (str(artifact_id) != str(transport.get("artifact_id"))
                or artifact_digest != transport.get("digest")):
            raise ValueError(
                "artifact evidence does not match the recorded transport "
                "identity; refusing to mark a different artifact deployed")
        new = finish(state, status="success", run_id=run_id,
                     page_url=page_url,
                     note=f"reconciled by {operator}: {note}")
        record = new["history"][-1]
        record.update({"operator": operator, "decision": decision,
                       "deployment_id": deployment_id,
                       "evidence_url": evidence_url})
        new["last_deployment"] = record
        return new
    if decision == "not-deployed":
        new = finish(state, status="failed", run_id=run_id,
                     note=f"reconciled by {operator}: {note}")
        record = new["history"][-1]
        record.update({"operator": operator, "decision": decision,
                       "evidence_url": evidence_url})
        new["last_deployment"] = record
        return new
    raise ValueError(f"unknown decision {decision!r}")


def attach_artifact(state, artifact, *, run_id, job):
    """Bind the uploaded Pages artifact identity to the pending intent.

    The artifact record is validated against the exact pending run, job,
    commit and payload manifest.  A retry with the same artifact is
    idempotent; a different artifact can never be associated with an
    existing pending revision.
    """
    pending = state.get("pending")
    if not pending:
        raise ValueError("no pending deployment intent")
    if str(run_id) != pending.get("run_id"):
        raise ValueError("run id does not match the pending intent")
    if job != pending.get("job"):
        raise ValueError("job does not match the pending intent")
    record = {
        "artifact_id": int(artifact["artifact_id"]),
        "name": artifact["name"],
        "digest": artifact["digest"],
        "size_in_bytes": int(artifact["size_in_bytes"]),
        "run_id": str(artifact["run_id"]),
        "run_head_sha": artifact["run_head_sha"],
        "source_commit_sha": artifact["source_commit_sha"],
        "repository_id": str(artifact["repository_id"]),
        "retrieved_utc": artifact.get("retrieved_utc") or now_utc(),
        "pending_revision": pending["revision"],
        "payload_manifest_sha256": pending["manifest_sha256"],
    }
    if record["run_id"] != pending.get("run_id"):
        raise ValueError("artifact belongs to a different workflow run")
    if record["source_commit_sha"] != pending.get("commit"):
        raise ValueError("artifact source commit does not match the pending intent")
    existing = pending.get("transport_artifact")
    if existing:
        if (existing.get("artifact_id") == record["artifact_id"]
                and existing.get("digest") == record["digest"]):
            return state  # idempotent retry of the same artifact
        raise ValueError(
            "a different artifact is already associated with this pending intent")
    new = copy.deepcopy(state)
    new["revision"] = state["revision"] + 1
    new["updated_utc"] = now_utc()
    new["pending"]["transport_artifact"] = record
    return new


def verify_pending(state, site_root):
    """Return [] when the on-disk payload still matches the pending intent."""
    pending = state.get("pending")
    if not pending:
        return ["no pending deployment intent"]
    try:
        _, digest = payload_manifest(site_root)
    except (OSError, ValueError) as exc:
        return [f"payload unreadable: {exc}"]
    if digest != pending.get("manifest_sha256"):
        return [f"deployment payload changed since intent "
                f"({digest[:16]} != {str(pending.get('manifest_sha256'))[:16]})"]
    return []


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
    p_begin.add_argument("--product", action="append", default=[],
                         help="validated changed product directory; repeatable")
    p_begin.add_argument("--allow-rollback", action="store_true")
    p_begin.add_argument("--reason")
    p_begin.add_argument("--operator")

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--site", default="site")

    p_attach = sub.add_parser("attach-artifact")
    p_attach.add_argument("--artifact-json", required=True)
    p_attach.add_argument("--run-id", required=True)
    p_attach.add_argument("--job", required=True)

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
    p_rec.add_argument("--revision", type=int)
    p_rec.add_argument("--commit")
    p_rec.add_argument("--job")
    p_rec.add_argument("--manifest-sha")
    p_rec.add_argument("--deployment-id")
    p_rec.add_argument("--evidence-url")
    p_rec.add_argument("--artifact-id")
    p_rec.add_argument("--artifact-digest")
    p_rec.add_argument("--operator", required=True)
    p_rec.add_argument("--note", required=True)
    p_rec.add_argument("--page-url")

    p_retire = sub.add_parser("retire")
    p_retire.add_argument("--product", required=True)
    p_retire.add_argument("--reason", required=True)
    p_retire.add_argument("--operator", required=True)

    sub.add_parser("show")
    args = parser.parse_args(argv)

    try:
        state = load(args.state)
        if args.command == "check":
            ledger = publish_ledger.load(args.ledger)
            _, payload_sha = payload_manifest(args.site)
            problems = check(state, _capture(args.site), ledger,
                             args.allow_rollback, payload_sha)
            for problem in problems:
                print(f"FAIL {problem}")
            print(f"deployment state: {len(problems)} problem(s), "
                  f"revision {state['revision']}")
            return 1 if problems else 0
        if args.command == "begin":
            ledger = publish_ledger.load(args.ledger)
            payload, payload_sha = payload_manifest(args.site)
            new = begin(state, _capture(args.site), run_id=args.run_id,
                        commit=args.commit, job=args.job, ledger=ledger,
                        allow_rollback=args.allow_rollback,
                        reason=args.reason, operator=args.operator,
                        payload=payload, payload_sha=payload_sha,
                        products=args.product or None)
            write_atomic(args.state, new)
            print(f"deployment intent recorded: revision {new['revision']}, "
                  f"payload {new['pending']['manifest_sha256'][:16]} "
                  f"({len(payload['files'])} files)")
            return 0
        if args.command == "verify":
            problems = verify_pending(state, args.site)
            for problem in problems:
                print(f"FAIL {problem}")
            print(f"payload verify: {len(problems)} problem(s)")
            return 1 if problems else 0
        if args.command == "attach-artifact":
            artifact = json.loads(Path(args.artifact_json).read_text())
            new = attach_artifact(state, artifact, run_id=args.run_id,
                                  job=args.job)
            write_atomic(args.state, new)
            record = new.get("pending", {}).get("transport_artifact", {})
            print(f"artifact identity attached: id={record.get('artifact_id')} "
                  f"digest={str(record.get('digest'))[:19]}… "
                  f"revision {new['revision']}")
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
                            revision=args.revision, commit=args.commit,
                            job=args.job, manifest_sha=args.manifest_sha,
                            deployment_id=args.deployment_id,
                            evidence_url=args.evidence_url,
                            artifact_id=args.artifact_id,
                            artifact_digest=args.artifact_digest,
                            operator=args.operator, note=args.note,
                            page_url=args.page_url)
            write_atomic(args.state, new)
            print(f"deployment reconciled: {args.decision}, "
                  f"revision {new['revision']}")
            return 0
        if args.command == "retire":
            new = retire(state, product=args.product, reason=args.reason,
                         operator=args.operator)
            if new["revision"] == state["revision"]:
                print(f"{args.product} already retired at revision "
                      f"{state['revision']}")
                return 0
            write_atomic(args.state, new)
            print(f"product retired: {args.product}, "
                  f"revision {new['revision']}")
            return 0
        if args.command == "show":
            print(json.dumps({
                "revision": state["revision"],
                "pending": state.get("pending"),
                "last_deployment": state.get("last_deployment"),
                "deployed_products": len(state.get("deployed", {})),
                "retired_products": sorted(state.get("retired") or {}),
            }, indent=1, sort_keys=True))
            return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
