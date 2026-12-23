#!/usr/bin/env python3
"""Regression tests for the tiered Pages payload retention policy."""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import transport_retention  # noqa: E402

NOW = dt.datetime(2026, 12, 19, 22, 0, tzinfo=dt.timezone.utc)
HEADER = ("id\tname\tsize\tcreated\texpires\texpired\tdigest\trun_id\t"
          "head_sha\thead_branch\n")


def row(artifact_id, created, size=1000, name="github-pages"):
    return (f"{artifact_id}\t{name}\t{size}\t{created}\t"
            f"2099-01-01T00:00:00Z\tFalse\tsha256:x\t1\tabc\tmain\n")


class TieringTests(unittest.TestCase):
    def _plan(self, rows, state=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        inventory = root / "artifacts.tsv"
        inventory.write_text(HEADER + "".join(rows))
        state_path = root / "state.json"
        state_path.write_text(json.dumps(state or {}))
        decisions, summary = transport_retention.plan(
            inventory, state_path, now=NOW)
        return {d["id"]: d for d in decisions}, summary

    def test_recent_kept_and_old_candidates(self):
        decisions, summary = self._plan([
            row("1", "2026-12-19T21:00:00Z"),   # 1 h old
            row("2", "2026-12-18T10:00:00Z"),   # > 24 h
            row("3", "2026-11-01T10:00:00Z"),   # > 30 d
        ])
        self.assertEqual(decisions["1"]["tier"], "recent_24h")
        self.assertEqual(decisions["1"]["decision"], "keep")
        self.assertEqual(decisions["3"]["tier"], "expired_30d")
        self.assertEqual(decisions["3"]["decision"], "candidate")
        self.assertEqual(summary["counts"]["expired_30d:candidate"], 1)

    def test_newest_per_day_kept_in_window(self):
        decisions, _ = self._plan([
            row("old", "2026-12-17T01:00:00Z"),
            row("new", "2026-12-17T20:00:00Z"),
            row("other-day", "2026-12-16T05:00:00Z"),
        ])
        self.assertEqual(decisions["new"]["decision"], "keep")
        self.assertEqual(decisions["old"]["decision"], "candidate")
        self.assertEqual(decisions["other-day"]["decision"], "keep")

    def test_lineage_artifacts_are_always_protected(self):
        state = {
            "last_payload": {"transport_artifact": {"artifact_id": "9"}},
            "history": [{"transport_artifact": {"artifact_id": "8"}}],
        }
        decisions, _ = self._plan([
            row("9", "2026-11-01T00:00:00Z"),
            row("8", "2026-11-02T00:00:00Z"),
        ], state=state)
        self.assertEqual(decisions["9"]["tier"], "protected")
        self.assertEqual(decisions["9"]["decision"], "keep")
        self.assertEqual(decisions["8"]["tier"], "protected")

    def test_non_transport_artifacts_are_ignored(self):
        decisions, _ = self._plan([
            row("5", "2026-11-01T00:00:00Z", name="site-wind_na"),
        ])
        self.assertNotIn("5", decisions)

    def test_summary_accounts_bytes(self):
        _, summary = self._plan([
            row("1", "2026-12-19T21:00:00Z", size=100),
            row("2", "2026-11-01T00:00:00Z", size=400),
        ])
        self.assertEqual(summary["projected_kept_bytes"], 100)
        self.assertEqual(summary["candidate_bytes"], 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
