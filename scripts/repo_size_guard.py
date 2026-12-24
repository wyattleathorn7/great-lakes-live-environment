#!/usr/bin/env python3
"""Enforce the permanent Git growth policy for GLLE.

Checks explicit staged paths, committed content, blob sizes, and packed-history
ceilings. Exit 0 = pass (warnings allowed), 1 = violation, 2 = usage/policy error.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "config" / "git_policy.json"


class PolicyError(RuntimeError):
    pass


def git(repo, *args, check=True, text=True):
    result = subprocess.run(["git", "-C", str(repo), *args],
                            capture_output=True, text=text)
    if check and result.returncode != 0:
        raise PolicyError(result.stderr.strip() if text else "git failed")
    return result


def load_policy(path):
    policy = json.loads(Path(path).read_text())
    exceptions = []
    for item in policy.get("allowed_exceptions") or []:
        if not item.get("authorized") or not item.get("reason"):
            raise PolicyError(
                "every allowed exception needs authorized=true and a reason")
        exceptions.append(item["path"])
    policy["_exception_paths"] = exceptions
    return policy


def is_generated(path, policy):
    normalized = str(path).replace("\\", "/").lstrip("./")
    for exception in policy.get("_exception_paths", []):
        if normalized == exception or normalized.startswith(exception.rstrip("/") + "/"):
            return False
    if normalized in set(policy.get("generated_exact") or []):
        return True
    suffixes = tuple(policy.get("generated_suffixes") or [])
    if suffixes and normalized.endswith(suffixes):
        return True
    return any(normalized.startswith(p)
               for p in policy.get("generated_prefixes") or [])


def path_violations(paths, policy):
    return sorted({str(p) for p in paths if is_generated(p, policy)})


def staged_paths(repo):
    return [line for line in git(repo, "diff", "--cached", "--name-only",
                                "--diff-filter=ACMRT").stdout.splitlines() if line]


def staged_blob_sizes(repo):
    rows = []
    for line in git(repo, "ls-files", "-s").stdout.splitlines():
        meta, path = line.split("\t", 1)
        mode, sha, stage = meta.split()
        if stage != "0":
            continue
        rows.append((path, sha))
    if not rows:
        return []
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file",
         "--batch-check=%(objectname) %(objectsize)"],
        input="\n".join(sha for _, sha in rows), capture_output=True,
        text=True, check=True)
    sizes = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            sizes[parts[0]] = int(parts[1])
    return [(path, sizes.get(sha, 0)) for path, sha in rows]


def check_staged(repo, policy):
    paths = staged_paths(repo)
    generated = path_violations(paths, policy)
    oversized = [(p, s) for p, s in staged_blob_sizes(repo)
                 if s > int(policy["limits"]["max_blob_bytes"])]
    return {"generated": generated,
            "oversized": [{"path": p, "bytes": s} for p, s in oversized]}


def _head_parent(repo):
    result = git(repo, "rev-parse", "--verify", "HEAD^", check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def check_committed(repo, policy):
    generated = []
    parent = _head_parent(repo)
    if parent:
        changed = git(repo, "diff", "--name-only", parent, "HEAD").stdout.splitlines()
        generated = path_violations(changed, policy)
    # A generated path may have only one blob version in the baseline commit.
    objects = git(repo, "rev-list", "--objects", "--all").stdout.splitlines()
    path_shas = {}
    all_shas = []
    for line in objects:
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        sha, path = parts
        all_shas.append(sha)
        if is_generated(path, policy):
            path_shas.setdefault(path, set()).add(sha)
    accumulated = sorted(path for path, shas in path_shas.items() if len(shas) > 1)
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file",
         "--batch-check=%(objecttype) %(objectsize)"],
        input="\n".join(dict.fromkeys(all_shas)), capture_output=True,
        text=True, check=True)
    max_blob = max((int(line.split()[1]) for line in proc.stdout.splitlines()
                    if line.split() and line.split()[0] == "blob"), default=0)
    return {"generated": generated, "accumulated": accumulated,
            "max_blob_bytes": max_blob,
            "oversized": max_blob > int(policy["limits"]["max_blob_bytes"])}


def check_pack(repo, policy):
    output = git(repo, "count-objects", "-v").stdout
    values = {}
    for line in output.splitlines():
        key, _, value = line.partition(": ")
        values[key] = value
    size = (int(values.get("size-pack", "0")) + int(values.get("size", "0"))) * 1024
    limits = policy["limits"]
    warnings = []
    if size > int(limits["hard_packed_bytes"]):
        warnings.append("hard packed-history ceiling exceeded")
    elif size > int(limits["warn_packed_bytes"]):
        warnings.append("packed history above warning threshold")
    return {"packed_bytes": size, "warn_bytes": int(limits["warn_packed_bytes"]),
            "hard_bytes": int(limits["hard_packed_bytes"]),
            "warnings": warnings,
            "hard_exceeded": size > int(limits["hard_packed_bytes"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".")
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--pack-size", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        policy = load_policy(args.policy)
        if not any((args.staged, args.history, args.pack_size)):
            args.staged = args.history = args.pack_size = True
        report = {}
        if args.staged:
            report["staged"] = check_staged(args.repo, policy)
        if args.history:
            report["history"] = check_committed(args.repo, policy)
        if args.pack_size:
            report["pack"] = check_pack(args.repo, policy)
    except (OSError, ValueError, PolicyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    violations = []
    if report.get("staged", {}).get("generated"):
        violations.append("generated staged paths")
    if report.get("staged", {}).get("oversized"):
        violations.append("oversized staged blob")
    if report.get("history", {}).get("generated"):
        violations.append("generated content in the new commit")
    if report.get("history", {}).get("accumulated"):
        violations.append("accumulated generated blob versions")
    if report.get("history", {}).get("oversized"):
        violations.append("oversized blob in history")
    if report.get("pack", {}).get("hard_exceeded"):
        violations.append("packed-history ceiling exceeded")
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        for key, value in report.items():
            print(f"{key}: {json.dumps(value, sort_keys=True)}")
    for warning in report.get("pack", {}).get("warnings", []):
        print(f"WARNING: {warning}", file=sys.stderr)
    if violations:
        for item in violations:
            print(f"POLICY VIOLATION: {item}", file=sys.stderr)
        return 1
    print("git growth policy: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
