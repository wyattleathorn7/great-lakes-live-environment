#!/usr/bin/env python3
"""Read and compare-and-swap write the ``deployment-state`` Git ref.

The ref contains a single file, ``deployment_state.json``.  Every write is a
new commit whose parent is the exact ref value that was read and is pushed as
a plain fast-forward: if the ref moved, Git rejects the non-fast-forward
update.  This is a compare-and-swap without requiring force-push permission,
so a ruleset can block force pushes and deletion on the ref.

Commands (run from inside the repository checkout):
    fetch --out FILE [--sha-out FILE] [--ref NAME]
    push  --file FILE --message MSG [--expected-sha SHA] [--sha-out FILE]

An absent ref is represented by no --out file and an empty expected SHA.
Exit 0 = ok, 1 = stale/conflicting state (fail closed), 2 = usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_REF = "deployment-state"
FILENAME = "deployment_state.json"
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


def git(*args, input_text=None, env=None):
    result = subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True,
        input=input_text, env=env)
    return result.stdout


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _checked_ref(ref):
    if ref.split("/")[-1] != DEFAULT_REF:
        raise SystemExit(
            f"refusing to operate on non-{DEFAULT_REF} ref: {ref!r}")
    return ref


def fetch(ref, out, sha_out):
    ref = _checked_ref(ref)
    try:
        git("fetch", "--quiet", "origin", f"refs/heads/{ref}")
        sha = git("rev-parse", "FETCH_HEAD").strip()
        try:
            content = git("show", f"{sha}:{FILENAME}")
        except subprocess.CalledProcessError:
            content = ""
    except subprocess.CalledProcessError:
        sha, content = "", ""
    if content:
        _atomic_text(out, content)
    else:
        Path(out).unlink(missing_ok=True)
    if sha_out:
        _atomic_text(sha_out, sha)
    print(f"deployment state fetched: ref={ref} sha={sha or '(absent)'}")


def push(ref, file, expected_sha, message, sha_out):
    ref = _checked_ref(ref)
    try:
        state = json.loads(Path(file).read_text())
    except (OSError, ValueError) as exc:
        print(f"FAIL: refusing to push unreadable deployment state: {exc}",
              file=sys.stderr)
        return 1
    if (not isinstance(state, dict) or state.get("schema") != 1
            or not isinstance(state.get("revision"), int)
            or not isinstance(state.get("deployed"), dict)):
        print("FAIL: refusing to push invalid deployment state", file=sys.stderr)
        return 1
    blob = git("hash-object", "-w", str(file)).strip()
    tree = git("mktree",
               input_text=f"100644 blob {blob}\t{FILENAME}\n").strip()
    env = dict(os.environ)
    env.update({
        "GIT_AUTHOR_NAME": BOT_NAME, "GIT_AUTHOR_EMAIL": BOT_EMAIL,
        "GIT_COMMITTER_NAME": BOT_NAME, "GIT_COMMITTER_EMAIL": BOT_EMAIL,
    })
    command = ["commit-tree", tree, "-m", message]
    if expected_sha:
        command += ["-p", expected_sha]
    commit = git(*command, env=env).strip()
    try:
        git("push", "--quiet", "origin", f"{commit}:refs/heads/{ref}")
    except subprocess.CalledProcessError as exc:
        print(f"FAIL: deployment-state push rejected (stale revision): "
              f"{exc.stderr.strip()}", file=sys.stderr)
        return 1
    if sha_out:
        _atomic_text(sha_out, commit)
    print(f"deployment state pushed: ref={ref} sha={commit}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default=DEFAULT_REF)
    sub = parser.add_subparsers(dest="command", required=True)
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--out", required=True)
    p_fetch.add_argument("--sha-out")
    p_push = sub.add_parser("push")
    p_push.add_argument("--file", required=True)
    p_push.add_argument("--message", required=True)
    p_push.add_argument("--expected-sha", default="")
    p_push.add_argument("--sha-out")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.ref, args.out, args.sha_out)
        return 0
    return push(args.ref, args.file, args.expected_sha, args.message,
                args.sha_out)


if __name__ == "__main__":
    sys.exit(main())
