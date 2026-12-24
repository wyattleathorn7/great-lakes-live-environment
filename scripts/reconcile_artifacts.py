#!/usr/bin/env python3
"""Reconcile every Actions artifact into a per-artifact eligibility table.

Does not infer obsolescence from age. An artifact is eligible only when it is
a transport superseded by a verified replacement or an exact digest duplicate
of a protected baseline. Everything else requires verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_tsv(path):
    lines = Path(path).read_text().splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]
    for row in rows:
        row["size"] = int(row.get("size") or 0)
    return rows


def product_of(name: str) -> str:
    if str(name).startswith("site-"):
        return str(name)[5:].replace("-", "_")
    return "none"


def reconcile(artifacts, preserved, state=None):
    protected = {str(v["id"]): name for name, v in preserved.items()}
    protected_digests = {}
    for artifact in artifacts:
        if str(artifact.get("id")) in protected:
            digest = artifact.get("digest")
            if digest:
                protected_digests.setdefault(digest, str(artifact.get("id")))
    last = (state or {}).get("last_payload") or {}
    current_transport = str((last.get("transport_artifact") or {}).get("artifact_id"))
    rows = []
    for artifact in artifacts:
        aid = str(artifact.get("id"))
        name = str(artifact.get("name"))
        digest = artifact.get("digest")
        is_transport = name == "github-pages" or name.startswith("github-pages-")
        if aid in protected:
            status, required, independent, eligibility = (
                "current_verified_baseline", "yes", "yes", "never_delete")
        elif digest and digest in protected_digests:
            status, required, independent, eligibility = (
                "exact_duplicate_of_current", "no", "yes_via_baseline",
                "eligible_only_after_explicit_authorization")
        elif is_transport and aid == current_transport:
            status, required, independent, eligibility = (
                "active_transport", "yes", "no", "never_delete")
        elif is_transport:
            status, required, independent, eligibility = (
                "transport_unverified", "no", "no",
                "requires_verified_replacement_evidence")
        else:
            status, required, independent, eligibility = (
                "unverified", "unknown", "no", "requires_content_verification")
        rows.append({
            "artifact_id": aid, "name": name, "product": product_of(name),
            "size": artifact.get("size"), "created": artifact.get("created"),
            "expires": artifact.get("expires"), "digest": digest,
            "run_id": artifact.get("run_id"),
            "status": status, "required_for_current_publication": required,
            "independently_protected": independent,
            "deletion_eligibility": eligibility,
        })
    return rows


def summarize(rows):
    summary = {"total": len(rows), "bytes": sum(r["size"] for r in rows),
               "by_status": {}, "by_eligibility": {}, "by_product": {}}
    for row in rows:
        for key, field in (("by_status", "status"),
                           ("by_eligibility", "deletion_eligibility")):
            bucket = summary[key].setdefault(row[field], {"count": 0, "bytes": 0})
            bucket["count"] += 1
            bucket["bytes"] += row["size"]
        bucket = summary["by_product"].setdefault(
            row["product"], {"count": 0, "bytes": 0})
        bucket["count"] += 1
        bucket["bytes"] += row["size"]
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--preserved", required=True)
    parser.add_argument("--state", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)
    artifacts = load_tsv(args.artifacts)
    preserved = json.loads(Path(args.preserved).read_text())
    state = json.loads(Path(args.state).read_text()) if args.state else None
    rows = reconcile(artifacts, preserved, state)
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    Path(args.summary).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in ("total", "bytes", "by_status")},
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
