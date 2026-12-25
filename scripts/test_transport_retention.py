#!/usr/bin/env python3
"""Regression tests for zero-history Pages transport retention policy."""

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


class ZeroHistoryTests(unittest.TestCase):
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

    def test_no_transport_history_accumulates(self):
        decisions, summary = self._plan([
            row("1", "2026-12-19T21:00:00Z"),   # 1 h old
            row("2", "2026-12-18T10:00:00Z"),   # > 24 h
            row("3", "2026-11-01T10:00:00Z"),   # > 30 d
        ])
        for aid in ("1", "2", "3"):
            self.assertEqual(decisions[aid]["decision"], "candidate", aid)
        self.assertEqual(summary["projected_kept_bytes"], 0)
        self.assertEqual(summary["candidate_bytes"], 3000)
        self.assertEqual(summary["policy"]["hours_kept_fully"], 0)
        self.assertEqual(summary["policy"]["days_window"], 0)

    def test_only_pending_intent_transport_protected(self):
        state = {
            "pending": {"transport_artifact": {"artifact_id": "9"}},
            "last_payload": {"transport_artifact": {"artifact_id": "7"}},
            "history": [{"transport_artifact": {"artifact_id": "8"}}],
        }
        decisions, summary = self._plan([
            row("9", "2026-12-19T21:00:00Z"),
            row("8", "2026-12-18T10:00:00Z"),
            row("7", "2026-12-19T20:00:00Z"),
        ], state=state)
        self.assertEqual(decisions["9"]["tier"], "protected")
        self.assertEqual(decisions["9"]["decision"], "keep")
        self.assertEqual(decisions["8"]["decision"], "candidate")
        self.assertEqual(decisions["7"]["decision"], "candidate")
        self.assertEqual(summary["projected_kept_bytes"], 1000)

    def test_non_transport_artifacts_are_ignored(self):
        decisions, _ = self._plan([
            row("5", "2026-11-01T00:00:00Z", name="site-wind_na"),
        ])
        self.assertNotIn("5", decisions)

    def test_summary_accounts_bytes(self):
        state = {"pending": {"transport_artifact": {"artifact_id": "1"}}}
        _, summary = self._plan([
            row("1", "2026-12-19T21:00:00Z", size=100),
            row("2", "2026-11-01T00:00:00Z", size=400),
        ], state=state)
        self.assertEqual(summary["projected_kept_bytes"], 100)
        self.assertEqual(summary["candidate_bytes"], 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
