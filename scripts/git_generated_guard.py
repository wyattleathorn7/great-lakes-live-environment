#!/usr/bin/env python3
"""Reject generated publication payloads from entering Git commits.

Exit 0 = no generated paths; 1 = generated path present; 2 = usage error.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

GENERATED_PREFIXES = ("site/", "kml/", "output/")
GENERATED_SUFFIXES = (".npy",)
GENERATED_EXACT = {"deployment_state.json"}


def is_generated(path: str) -> bool:
    normalized = str(path).replace("\\", "/").lstrip("./")
    if normalized in GENERATED_EXACT:
        return True
    if normalized.endswith(GENERATED_SUFFIXES):
        return True
    return any(normalized.startswith(prefix) for prefix in GENERATED_PREFIXES)


def violations(paths) -> list[str]:
    return sorted({str(path) for path in paths if is_generated(path)})


def staged_paths(repo=".") -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--name-only", "--diff-filter=ACMRT"],
        capture_output=True, text=True, check=True)
    return [line for line in result.stdout.splitlines() if line]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".")
    parser.add_argument("--staged", action="store_true",
                        help="check staged paths instead of explicit paths")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    paths = staged_paths(args.repo) if args.staged else args.paths
    bad = violations(paths)
    if bad:
        print("ERROR: generated publication payloads must not enter Git:",
              file=sys.stderr)
        for path in bad:
            print(f"  {path}", file=sys.stderr)
        print("Deliver these through artifacts/durable publication storage.",
              file=sys.stderr)
        return 1
    print(f"generated-path guard: OK ({len(paths)} path(s) checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
