#!/usr/bin/env python3
"""Post-publication cleanup planner for GLLE Actions artifacts.

Removes superseded product/transport artifacts only after a verified
replacement. Dry-run by default. Never kills the process or deletes anything
without --confirm-delete, and never deletes protected/current artifacts.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path


class CleanupError(RuntimeError):
    pass


def load_state(path) -> dict:
    return json.loads(Path(path).read_text()) if path else {}


def validate_evidence(state: dict, evidence: dict | None) -> list[str]:
    problems = []
    if not evidence:
        return ["replacement evidence missing"]
    last = state.get("last_payload") or {}
    transport = last.get("transport_artifact") or {}
    if evidence.get("live_parity_ok") is not True:
        problems.append("live parity not proven")
    if str(evidence.get("manifest_sha256")) != str(last.get("manifest_sha256")):
        problems.append("evidence manifest does not match accepted deployment")
    if str(evidence.get("transport_artifact_id")) != str(transport.get("artifact_id")):
        problems.append("evidence transport artifact does not match accepted deployment")
    if state.get("pending"):
        problems.append("publication is pending or ambiguous")
    return problems


def plan_cleanup(artifacts: list[dict], state: dict, protected_ids: set[str],
                 evidence: dict | None = None, *, inventory_complete: bool = True,
                 recovery_dependencies: set[str] | None = None) -> dict:
    problems = validate_evidence(state, evidence)
    if not inventory_complete:
        problems.append("artifact inventory is incomplete")
    recovery_dependencies = {str(i) for i in (recovery_dependencies or set())}
    last = state.get("last_payload") or {}
    current_transport = str((last.get("transport_artifact") or {}).get("artifact_id"))
    protected_ids = {str(i) for i in protected_ids}
    protected_digests = {a.get("digest") for a in artifacts
                         if str(a.get("id")) in protected_ids and a.get("digest")}
    decisions, diagnostics = [], []
    for artifact in artifacts:
        aid = str(artifact.get("id"))
        name = str(artifact.get("name") or "")
        digest = artifact.get("digest")
        decision = {"artifact_id": aid, "name": name, "size": int(artifact.get("size") or 0),
                    "created": artifact.get("created"), "digest": digest,
                    "action": "keep", "reason": "", "eligible": False}
        if aid in protected_ids:
            decision.update(reason="protected current product baseline")
        elif problems:
            decision.update(reason="cleanup blocked: " + "; ".join(problems))
        elif aid in recovery_dependencies:
            decision.update(reason="recovery dependency discovered: not eligible")
        elif name == "github-pages" or name.startswith("github-pages-"):
            if aid == current_transport:
                decision.update(reason="active transport artifact")
            elif problems:
                decision.update(reason="replacement not verified: " + "; ".join(problems))
            else:
                decision.update(action="delete", eligible=True,
                                reason="superseded transport artifact")
        elif digest and digest in protected_digests:
            decision.update(action="delete", eligible=True,
                            reason="exact digest duplicate of a protected baseline")
        else:
            decision.update(reason="unverified: requires content/deployment verification")
            diagnostics.append({"artifact_id": aid, "name": name,
                                "reason": decision["reason"]})
        decisions.append(decision)
    summary = {
        "total": len(decisions),
        "keep": sum(1 for d in decisions if d["action"] == "keep"),
        "delete": sum(1 for d in decisions if d["action"] == "delete"),
        "delete_bytes": sum(d["size"] for d in decisions if d["action"] == "delete"),
        "blocked": bool(problems),
        "problems": problems,
        "diagnostics": len(diagnostics),
    }
    return {"decisions": decisions, "diagnostics": diagnostics,
            "summary": summary}


@contextlib.contextmanager
def cleanup_lease(path):
    """Exclusive single-cleanup lease; a second attempt fails closed."""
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


def _audit(path, entry):
    if path is None:
        return
    with open(path, "a") as stream:
        stream.write(json.dumps(entry) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _completed(path):
    if path is None or not Path(path).exists():
        return set()
    done = set()
    for line in Path(path).read_text().splitlines():
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if entry.get("status") in ("204", "already-absent"):
            done.add(str(entry.get("artifact_id")))
    return done


def apply_cleanup(result: dict, delete_fn=None, *, confirm=False,
                  lease_path=None, audit_log=None) -> dict:
    if lease_path is not None:
        with cleanup_lease(lease_path):
            return _apply_cleanup(result, delete_fn, confirm=confirm,
                                  audit_log=audit_log)
    return _apply_cleanup(result, delete_fn, confirm=confirm,
                          audit_log=audit_log)


def _apply_cleanup(result: dict, delete_fn=None, *, confirm=False,
                   audit_log=None) -> dict:
    planned = [d for d in result["decisions"] if d["action"] == "delete"]
    summary = {"confirmed": bool(confirm), "planned": len(planned),
               "deleted": 0, "failed": 0, "deleted_bytes": 0, "results": []}
    if not confirm:
        summary["results"] = [{"artifact_id": d["artifact_id"], "status": "dry-run"}
                              for d in planned]
        return summary
    if result["summary"]["blocked"]:
        raise CleanupError("cleanup blocked: replacement is not verified")
    if delete_fn is None:
        raise CleanupError("delete_fn required with --confirm-delete")
    done = _completed(audit_log)
    for decision in planned:
        if str(decision["artifact_id"]) in done:
            summary["results"].append({"artifact_id": decision["artifact_id"],
                                       "status": "resumed-skip"})
            continue
        entry = {"artifact_id": decision["artifact_id"],
                 "name": decision["name"], "size": decision["size"]}
        try:
            entry["status"] = str(delete_fn(decision["artifact_id"]))
            summary["deleted"] += 1
            summary["deleted_bytes"] += decision["size"]
        except Exception as exc:  # noqa: BLE001
            entry["status"] = f"failed: {type(exc).__name__}: {exc}"[:200]
            summary["failed"] += 1
            _audit(audit_log, entry)
            summary["results"].append(entry)
            continue
        _audit(audit_log, entry)
        summary["results"].append(entry)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", required=True,
                        help="JSON list of artifacts")
    parser.add_argument("--state", required=True)
    parser.add_argument("--preserved", required=True,
                        help="JSON {name: {id: ...}} protected baseline")
    parser.add_argument("--evidence", default=None,
                        help="JSON live-parity evidence")
    parser.add_argument("--out", required=True)
    parser.add_argument("--confirm-delete", action="store_true")
    args = parser.parse_args(argv)
    artifacts = json.loads(Path(args.artifacts).read_text())
    state = load_state(args.state)
    preserved = json.loads(Path(args.preserved).read_text())
    protected = {str(v["id"]) for v in preserved.values()}
    evidence = (json.loads(Path(args.evidence).read_text())
                if args.evidence else None)
    result = plan_cleanup(artifacts, state, protected, evidence)
    Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=1, sort_keys=True))
    if args.confirm_delete:
        print("FAIL: deletion is not authorized in this session", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
