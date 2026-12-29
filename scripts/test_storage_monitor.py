#!/usr/bin/env python3
"""Regression tests for automatic storage-exhaustion prevention."""
from __future__ import annotations

import datetime as dt
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import storage_monitor as sm  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
NOW = dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone.utc)
GIB = 1024 ** 3


def base_metrics(**overrides):
    metrics = {"repo_bytes": 100 * 1024 * 1024, "artifact_bytes": 2 * GIB,
               "artifact_count": 100, "artifact_oldest_hours": 5.0, "artifact_stale_count": 0, "runs_24h": 100,
               "generation_24h_bytes": 1 * GIB, "cache_bytes": 0,
               "release_bytes": 0, "transport_count": 0,
               "dep_state_bytes": 100 * 1024, "dep_state_commits": 100,
               "run_count": 1000}
    metrics.update(overrides)
    return metrics


class ThresholdTests(unittest.TestCase):
    def test_healthy_storage_is_ok(self):
        verdict = sm.classify(base_metrics())
        self.assertEqual(verdict["overall"], "ok")
        self.assertEqual(set(verdict["layers"].values()), {"ok"})

    def test_git_history_layer_warns_and_crits(self):
        self.assertEqual(
            sm.classify(base_metrics(repo_bytes=2 * GIB))["layers"]["git-history"],
            "warn")
        self.assertEqual(
            sm.classify(base_metrics(repo_bytes=20 * GIB))["layers"]["git-history"],
            "critical")

    def test_artifact_growth_layers(self):
        verdict = sm.classify(base_metrics(
            artifact_bytes=25 * GIB, artifact_count=6000,
            artifact_stale_count=600, generation_24h_bytes=25 * GIB))
        self.assertEqual(verdict["layers"]["artifacts"], "warn")
        self.assertEqual(verdict["layers"]["artifact-age"], "warn")
        self.assertEqual(verdict["layers"]["generation-rate"], "warn")
        critical = sm.classify(base_metrics(artifact_bytes=50 * GIB))
        self.assertEqual(critical["layers"]["artifacts"], "critical")
        self.assertEqual(critical["overall"], "critical")

    def test_dep_state_commit_history_layer(self):
        verdict = sm.classify(base_metrics(dep_state_commits=3000))
        self.assertEqual(verdict["layers"]["dep-state"], "warn")
        verdict = sm.classify(base_metrics(dep_state_commits=6000))
        self.assertEqual(verdict["layers"]["dep-state"], "critical")

    def test_cache_eviction_plan_oldest_first_until_below_target(self):
        rows = [
            {"id": 1, "size_in_bytes": 100, "last_accessed_at": "2026-12-20T00:00:00Z"},
            {"id": 2, "size_in_bytes": 100, "last_accessed_at": "2026-12-28T00:00:00Z"},
            {"id": 3, "size_in_bytes": 100, "last_accessed_at": "2026-12-25T00:00:00Z"},
        ]
        self.assertEqual(sm.plan_cache_eviction(rows, 150), ["1", "3"])
        self.assertEqual(sm.plan_cache_eviction(rows, 500), [])

    def test_cache_release_transport_depstate_run_layers(self):
        verdict = sm.classify(base_metrics(
            cache_bytes=6 * GIB, release_bytes=10, transport_count=50,
            dep_state_bytes=300 * 1024, runs_24h=3000))
        for layer in ("caches", "releases", "transport", "dep-state", "runs"):
            self.assertEqual(verdict["layers"][layer], "warn", layer)


class SummarizeTests(unittest.TestCase):
    def test_generation_and_oldest_age_trend(self):
        artifacts = [
            {"name": "site-wind_na", "size_in_bytes": 100,
             "created_at": "2026-12-29T11:00:00Z"},
            {"name": "github-pages", "size_in_bytes": 200,
             "created_at": "2026-12-20T00:00:00Z"},
            {"name": "site-cloud_cover_na", "size_in_bytes": 300,
             "created_at": "2026-12-28T13:00:00Z"},
        ]
        summary = sm.summarize_artifacts(artifacts, now=NOW)
        self.assertEqual(summary["artifact_count"], 3)
        self.assertEqual(summary["artifact_bytes"], 600)
        self.assertEqual(summary["transport_count"], 1)
        self.assertEqual(summary["generation_24h_bytes"], 400)  # 11:00 (100) + 23h-old (300)
        self.assertGreater(summary["artifact_oldest_hours"], 200)
        self.assertEqual(summary["artifact_stale_count"], 1)


class WorkflowLog90dTests(unittest.TestCase):
    def test_count_day_paginates_past_total_count_cap(self):
        # Day total saturates at the 2,500 cap; exact-hour buckets (125/h)
        # sum past it without truncation.
        day = dt.date(2026, 12, 27)

        def fake_get(url):
            import re as _re
            if _re.search(r"created=\d{4}-\d{2}-\d{2}T\d{2}(?![0-9:])", url):
                return {"total_count": 125}
            return {"total_count": 2500}

        self.assertEqual(
            sm.count_runs_on_day(fake_get, "/runs", day), 3000)

    def test_count_hour_paginates_when_hour_at_cap(self):
        day = dt.date(2026, 12, 27)

        def fake_get(url):
            import re as _re
            m = _re.search(r"[?&]page=(\d+)", url)
            if m:
                page = int(m.group(1))
                # 26 pages of 100 in-hour runs, then a next-hour page.
                entries = ([{"created_at": "2026-12-27T05:10:00Z"}] * 100
                           if page <= 26 else
                           [{"created_at": "2026-12-27T06:00:00Z"}] * 100)
                return {"total_count": 2500, "workflow_runs": entries}
            if _re.search(r"created=\d{4}-\d{2}-\d{2}T05(?![0-9:])", url):
                return {"total_count": 2500}
            if _re.search(r"created=\d{4}-\d{2}-\d{2}T\d{2}", url):
                return {"total_count": 0}
            return {"total_count": 2500}

        self.assertEqual(
            sm.count_runs_on_day(fake_get, "/runs", day), 2600)

    def test_count_day_uses_total_count_below_cap(self):
        day = dt.date(2026, 12, 27)
        got = sm.count_runs_on_day(
            lambda url: {"total_count": 730}, "/runs", day)
        self.assertEqual(got, 730)

    def test_runs_90d_window_excludes_older_days(self):
        now = dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone.utc)

        def fake_get(url):
            return {"total_count": 10}

        total = sm.runs_90d_population(fake_get, "/runs", now, days=90)
        self.assertEqual(total, 900)

    def test_estimate_math_and_missing_samples(self):
        estimate, detail = sm.estimate_log_bytes(
            10000, {"a.yml": 75, "b.yml": 25},
            {"a.yml": [100, 300], "b.yml": [400]})
        # a: avg 200 x 7500 = 1,500,000; b: avg 400 x 2500 = 1,000,000
        self.assertEqual(estimate, 2500000)
        self.assertEqual(detail["log_measurement"], "estimated_from_samples")
        estimate2, detail2 = sm.estimate_log_bytes(10000, {"a.yml": 1}, {})
        self.assertIsNone(estimate2)
        self.assertEqual(detail2["log_measurement"], "unavailable")

    def test_classify_log_layer_uses_population_proxy_without_samples(self):
        verdict = sm.classify(base_metrics(runs_90d=50000,
                                           estimated_90d_log_bytes=None))
        self.assertEqual(verdict["layers"]["workflow-logs"], "warn")
        verdict = sm.classify(base_metrics(runs_90d=90000,
                                           estimated_90d_log_bytes=None))
        self.assertEqual(verdict["layers"]["workflow-logs"], "critical")
        verdict = sm.classify(base_metrics(
            runs_90d=1000, estimated_90d_log_bytes=30 * GIB))
        self.assertEqual(verdict["layers"]["workflow-logs"], "critical")

    def test_collect_api_failure_raises(self):
        original = sm._get

        def boom(url, token, **kwargs):
            raise sm.MonitorError("boom")

        sm._get = boom
        try:
            with self.assertRaises(sm.MonitorError):
                sm.collect("https://api.github.com", "o/r", "tok")
        finally:
            sm._get = original


class WorkflowPreventionTests(unittest.TestCase):
    def text(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_monitor_workflow_triggers_protective_sweep_then_fails_safely(self):
        text = self.text("storage_monitor.yml")
        self.assertIn("storage_monitor.py", text)
        self.assertIn("--mode sweep", text)
        self.assertIn("--max-deletes 500", text)
        self.assertIn("for pass in 1 2 3", text)
        self.assertIn("--confirm-delete", text)
        self.assertIn("group: artifact-cleanup", text)
        self.assertIn("schedule:", text)
        # Re-measure before declaring failure; failure message preserves live data.
        self.assertGreater(text.count("storage_monitor.py"), 1)
        self.assertIn("Live snapshots preserved", text)
        self.assertIn("deleted_count", text)
        self.assertIn("backlog is draining", text)
        self.assertIn("compact_deployment_state.py", text)
        self.assertIn("--evict-caches", text)
        self.assertIn("contents: write", text)
        # Automatic log-growth prevention disables only optional diagnostic
        # workflows, never essential product publishers.
        self.assertIn("shadow_payload_audit.yml", text)
        self.assertIn("/disable", text)
        self.assertNotIn("update_environment.yml/disable", text)
        self.assertNotIn("update_fast_live.yml/disable", text)

    def test_monitor_never_deletes_directly(self):
        source = (REPO / "scripts" / "storage_monitor.py").read_text()
        # The only DELETE in the monitor is cache eviction; artifact and
        # snapshot deletion remains exclusively in zero_history_cleanup.py.
        self.assertEqual(source.count('method="DELETE"'), 1)
        evict = source[source.index("def evict_caches"):]
        self.assertIn("actions/caches/", evict.split("def dep_state")[0])
        self.assertNotIn("actions/artifacts/", evict.split("def dep_state")[0])
        self.assertIn("zero_history_cleanup.py", source)

    def test_no_workflow_creates_releases(self):
        for path in (REPO / ".github" / "workflows").glob("*.yml"):
            text = path.read_text()
            self.assertNotIn("create-release", text, path.name)
            self.assertNotIn("upload-release-asset", text, path.name)
            self.assertNotIn("gh release", text, path.name)

    def test_every_layer_has_a_policy_or_monitor(self):
        layers = sm.classify(base_metrics())["layers"]
        for layer in ("git-history", "artifacts", "caches", "releases",
                      "transport", "dep-state", "runs"):
            self.assertIn(layer, layers)
        policy = (REPO / "STORAGE_POLICY.md").read_text()
        for marker in ("Actions caches", "Releases", "deployment-state",
                       "Workflow run logs", "Temporary files"):
            self.assertIn(marker, policy, marker)


class CompactionTests(unittest.TestCase):
    def setUp(self):
        import subprocess
        import tempfile as _tf

        self._tmp = _tf.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.remote = self.root / "remote.git"
        self.seed = self.root / "seed"
        subprocess.run(["git", "init", "-q", "--bare", str(self.remote)],
                       check=True)
        subprocess.run(["git", "clone", "-q", str(self.remote), str(self.seed)],
                       check=True)
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("checkout", "-q", "-b", "deployment-state")

    def git(self, *args, **kwargs):
        import subprocess
        return subprocess.run(["git", "-C", str(self.seed), *args],
                              check=True, capture_output=True, text=True,
                              **kwargs)

    def _commit_state(self, revision, pending=None):
        payload = {"schema": 1, "revision": revision, "pending": pending,
                   "deployed": {}, "high_water": {}, "history": []}
        (self.seed / "deployment_state.json").write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        self.git("add", "deployment_state.json")
        self.git("commit", "-q", "-m", f"revision {revision}")
        self.git("push", "-q", "origin", "deployment-state")

    def _run_compact(self, threshold=2):
        import os
        import compact_deployment_state as cds

        previous = os.getcwd()
        os.chdir(self.seed)
        try:
            return cds.compact(str(self.remote), threshold=threshold)
        finally:
            os.chdir(previous)

    def test_compaction_replaces_chain_with_identical_blob(self):
        import subprocess

        for rev in (1, 2, 3):
            self._commit_state(rev)
        before = subprocess.run(
            ["git", "-C", str(self.seed), "show",
             "origin/deployment-state:deployment_state.json"],
            capture_output=True, text=True, check=True).stdout
        status, detail = self._run_compact(threshold=2)
        self.assertEqual(status, "compacted", detail)
        count = subprocess.run(
            ["git", "-C", str(self.seed), "rev-list", "--count",
             "origin/deployment-state"], capture_output=True, text=True,
            check=True).stdout.strip()
        # Remote ref moved; fetch fresh in seed to verify.
        self.git("fetch", "-q", "origin", "deployment-state")
        count = self.git("rev-list", "--count", "FETCH_HEAD").stdout.strip()
        self.assertEqual(count, "1")
        after = self.git("show", "FETCH_HEAD:deployment_state.json").stdout
        self.assertEqual(after, before)

    def test_compaction_refuses_while_pending(self):
        self._commit_state(1)
        self._commit_state(2, pending={"run_id": "9", "state": "intent"})
        status, detail = self._run_compact(threshold=2)
        self.assertEqual(status, "refused")
        self.assertIn("pending", detail)

    def test_compaction_noops_below_threshold(self):
        self._commit_state(1)
        status, detail = self._run_compact(threshold=2000)
        self.assertEqual(status, "noop")
        self.assertIn("below threshold", detail)


    def test_main_collection_failure_returns_2_not_zero(self):
        import os
        from unittest import mock

        original_collect = sm.collect

        def boom(*args, **kwargs):
            raise sm.MonitorError("api down")

        sm.collect = boom
        try:
            with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "tok",
                                              "GITHUB_REPOSITORY": "o/r"}):
                self.assertEqual(sm.main([]), 2)
        finally:
            sm.collect = original_collect


if __name__ == "__main__":
    unittest.main(verbosity=2)
