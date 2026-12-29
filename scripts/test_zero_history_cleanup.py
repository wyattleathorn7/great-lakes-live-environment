#!/usr/bin/env python3
"""Regression tests for automatic zero-history artifact enforcement."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import zero_history_cleanup as zh  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def artifact(aid, name, run_id, size=1000, created=None):
    item = {"id": aid, "name": name, "size_in_bytes": size,
            "workflow_run": {"id": run_id}}
    if created:
        item["created_at"] = created
    return item


def make_meta(directory, **overrides):
    meta = {"product": directory,
            "coverage_mode": "global" if directory.endswith("_global") else "basin",
            "crs": "EPSG:4326",
            "render_bounds": {"lon_min": -93.0, "lon_max": -73.5,
                              "lat_min": 40.5, "lat_max": 49.5},
            "na_bounds": {"lon_min": -93.0, "lon_max": -73.5,
                          "lat_min": 40.5, "lat_max": 49.5,
                          "canvas_width": 1800, "canvas_height": 1175}}
    meta.update(overrides)
    return meta


def deployed_entry(directory, run_id, deployed_utc="2026-12-25T00:00:00Z",
                   meta=None):
    meta = meta or make_meta(directory)
    meta_bytes = json.dumps(meta, sort_keys=True).encode()
    png = b"png:" + directory.encode()
    entry = {"run_id": str(run_id), "deployed_utc": deployed_utc,
             "commit": "deadbeef", "manifest_sha256": "manifest-" + directory,
             "source_version": f"v-{directory}",
             "metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
             "current_png_sha256": hashlib.sha256(png).hexdigest(),
             "legend_png_sha256": hashlib.sha256(b"legend").hexdigest()}
    return entry, {f"{directory}/metadata.json": meta_bytes,
                   f"{directory}/current.png": png}


def state_with(replacements):
    """replacements: {directory: run_id}; returns (state, live_fetcher)."""
    deployed, live = {}, {}
    for directory, run_id in replacements.items():
        entry, files = deployed_entry(directory, run_id)
        deployed[directory] = entry
        live.update(files)
    merged = state()
    merged["deployed"] = deployed
    return merged, (lambda rel: (rel in live, live.get(rel, b"")))


def state(*, pending=None, manifest="m1", transport="900"):
    return {"pending": pending,
            "last_deployment": {"status": "success",
                                "manifest_sha256": manifest,
                                "transport_artifact": {"artifact_id": transport}},
            "last_payload": {"manifest_sha256": manifest,
                             "commit": "abc123"}}


class ZeroHistoryCleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parity = self.root / "parity.json"
        self.parity.write_text(json.dumps(
            {"ok": True, "manifest_sha256": "m1", "source_commit": "abc123"}))

    def test_publisher_deletes_only_its_own_verified_artifacts(self):
        artifacts = [artifact(1, "site-wind_na", 100),
                     artifact(2, "site-precipitation_na", 200),
                     artifact(900, "github-pages", 100),
                     artifact(901, "github-pages", 50)]
        merged, live = state_with({"wind_na": 100})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="publisher", run_id=100,
            parity_report=self.parity, base_url="https://example.invalid",
            live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {"wind_na": make_meta("wind_na")})
        by_id = {str(d["artifact_id"]): d["action"] for d in decisions}
        self.assertEqual(by_id, {"1": "delete", "2": "keep",
                                 "900": "delete", "901": "keep"})
        self.assertEqual(summary["delete"], 2)
        self.assertFalse(summary["blocked"])

    def test_legacy_string_and_null_run_cache_entries_are_safe(self):
        cache = {"1": "success", "2": "failure", "3": None,
                 "4": {"status": "in_progress", "conclusion": None}}
        self.assertEqual(zh.run_status("", "", "", "1", cache=cache),
                         (True, "completed", "success"))
        self.assertEqual(zh.run_status("", "", "", "2", cache=cache),
                         (True, "completed", "failure"))
        self.assertEqual(zh.run_status("", "", "", "3", cache=cache),
                         (False, None, None))
        self.assertEqual(zh.run_status("", "", "", "4", cache=cache),
                         (False, "in_progress", None))

    def test_sweep_respects_oldest_first_deletion_budget(self):
        artifacts = [artifact(1, "retention-plan-a", 1),
                     artifact(2, "retention-plan-b", 1),
                     artifact(3, "retention-plan-c", 1)]
        for item, created in zip(artifacts, ("2026-12-03T00:00:00Z",
                                              "2026-12-02T00:00:00Z",
                                              "2026-12-01T00:00:00Z")):
            item["created_at"] = created
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="sweep",
            runs_cache={"1": {"status": "completed", "conclusion": "success"}},
            max_deletes=2)
        by_id = {str(d["artifact_id"]): d["action"] for d in decisions}
        self.assertEqual(by_id, {"1": "keep", "2": "delete", "3": "delete"})
        self.assertEqual(summary["delete"], 2)

    def test_sweep_budget_stops_evaluating_extra_snapshots(self):
        artifacts = [artifact(i, "site-wind_na", 300,
                              created=f"2026-12-0{i}T00:00:00Z")
                     for i in range(1, 6)]
        cache = {"300": {"status": "completed", "conclusion": "failure"}}
        merged, live = state_with({"wind_na": 999})
        calls = []

        def counting_fetcher(aid):
            calls.append(aid)
            return {"wind_na": make_meta("wind_na")}

        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            max_deletes=2, base_url="https://example.invalid",
            live_fetcher=live, artifact_meta_fetcher=counting_fetcher)
        self.assertEqual(summary["delete"], 2)
        self.assertEqual(len(calls), 2)
        deferred = [d for d in decisions
                    if d["reason"] == "deferred by per-sweep deletion budget"]
        self.assertEqual(len(deferred), 3)

    def test_publisher_blocks_without_verified_parity(self):
        artifacts = [artifact(1, "site-wind_na", 100)]
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="publisher", run_id=100,
            parity_report=None)
        self.assertEqual(summary["delete"], 0)
        self.assertTrue(summary["blocked"])
        self.assertIn("live parity report missing", summary["problems"])

    def test_publisher_blocks_on_pending_intent(self):
        pending = {"run_id": 999,
                   "transport_artifact": {"artifact_id": 999}}
        artifacts = [artifact(1, "site-wind_na", 100),
                     artifact(999, "github-pages", 999)]
        decisions, summary = zh.plan_cleanup(
            artifacts, state(pending=pending), mode="publisher", run_id=100,
            parity_report=self.parity)
        self.assertEqual(summary["delete"], 0)
        self.assertTrue(summary["blocked"])
        self.assertEqual({str(d["artifact_id"]): d["action"] for d in decisions},
                         {"1": "keep", "999": "keep"})

    def test_failed_run_deletes_only_current_run_snapshots(self):
        artifacts = [artifact(1, "site-wind_na", 100),
                     artifact(2, "site-cloud_cover_na", 100),
                     artifact(3, "site-wind_na", 101)]
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="failed-run", run_id=100)
        self.assertEqual({str(d["artifact_id"]): d["action"] for d in decisions},
                         {"1": "delete", "2": "delete", "3": "keep"})
        self.assertEqual(summary["delete"], 2)

    def test_active_run_artifacts_protected_in_sweep(self):
        artifacts = [artifact(10, "site-wind_na", 200),
                     artifact(11, "retention-plan-201", 201)]
        cache = {"200": {"status": "in_progress", "conclusion": None},
                 "201": {"status": "completed", "conclusion": "failure"}}
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="sweep", runs_cache=cache)
        self.assertEqual({str(d["artifact_id"]): d["action"] for d in decisions},
                         {"10": "keep", "11": "delete"})
        self.assertIn("nonterminal", decisions[0]["reason"])

    def test_sweep_removes_retention_plans_and_diagnostics(self):
        artifacts = [artifact(1, "retention-plan-123", 300),
                     artifact(2, "artifact-retention-audit-123", 300),
                     artifact(3, "shadow-audit-123", 300),
                     artifact(4, "site-wind_na", 300)]
        cache = {"300": {"status": "completed", "conclusion": "failure"}}
        merged, live = state_with({"wind_na": 999})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            base_url="https://example.invalid", live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {"wind_na": make_meta("wind_na")})
        self.assertEqual(summary["delete"], 4)
        self.assertEqual(summary["blocked"], False)

    def test_sweep_retains_snapshot_without_verified_live_replacement(self):
        artifacts = [artifact(4, "site-wind_na", 300)]
        cache = {"300": {"status": "completed", "conclusion": "failure"}}
        merged, live = state_with({"wind_na": 999})

        def bad_live(rel):
            ok, body = live(rel)
            return ok, (b"stale" if rel.endswith("current.png") else body)

        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            base_url="https://example.invalid", live_fetcher=bad_live,
            artifact_meta_fetcher=lambda aid: {"wind_na": make_meta("wind_na")})
        self.assertEqual(summary["delete"], 0)
        self.assertIn("not verified live", decisions[0]["reason"])
        self.assertNotIn("product_dirs", decisions[0])

    def test_sweep_retains_snapshot_on_coverage_mismatch(self):
        artifacts = [artifact(4, "site-wind_na", 300)]
        cache = {"300": {"status": "completed", "conclusion": "failure"}}
        merged, live = state_with({"wind_na": 999})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            base_url="https://example.invalid", live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {
                "wind_na": make_meta("wind_na", coverage_mode="global")})
        self.assertEqual(summary["delete"], 0)
        self.assertIn("coverage signature mismatch", decisions[0]["reason"])

    def test_sweep_retains_current_live_snapshot(self):
        artifacts = [artifact(4, "site-wind_na", 999)]
        cache = {"999": {"status": "completed", "conclusion": "success"}}
        merged, live = state_with({"wind_na": 999})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            base_url="https://example.invalid", live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {"wind_na": make_meta("wind_na")})
        self.assertEqual(summary["delete"], 0)
        self.assertIn("current live snapshot", decisions[0]["reason"])

    def test_sweep_retains_unknown_product_snapshot(self):
        artifacts = [artifact(4, "site-unknown_thing", 300)]
        cache = {"300": {"status": "completed", "conclusion": "failure"}}
        merged, live = state_with({"wind_na": 999})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="sweep", runs_cache=cache,
            base_url="https://example.invalid", live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {"unknown_thing": make_meta("unknown_thing")})
        self.assertEqual(summary["delete"], 0)
        self.assertIn("replacement cannot be established", decisions[0]["reason"])

    def test_failed_run_retains_artifact_that_became_live(self):
        artifacts = [artifact(1, "site-wind_na", 100)]
        merged, _live = state_with({"wind_na": 100})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="failed-run", run_id=100)
        self.assertEqual(summary["delete"], 0)
        self.assertIn("current live snapshot", decisions[0]["reason"])

    def test_publisher_retains_snapshot_not_deployed_by_current_run(self):
        artifacts = [artifact(1, "site-wind_na", 100)]
        merged, live = state_with({"wind_na": 55})
        decisions, summary = zh.plan_cleanup(
            artifacts, merged, mode="publisher", run_id=100,
            parity_report=self.parity, base_url="https://example.invalid",
            live_fetcher=live,
            artifact_meta_fetcher=lambda aid: {"wind_na": make_meta("wind_na")})
        self.assertEqual(summary["delete"], 0)
        self.assertIn("not from current verified run", decisions[0]["reason"])

    def test_apply_cleanup_is_idempotent_and_audited(self):
        decisions = [{"artifact_id": "1", "name": "site-wind_na",
                      "size": 10, "run_id": "100", "action": "delete"}]
        audit = io.StringIO()
        called = []
        original_api = zh.api

        def stub_api(url, token, **kwargs):
            called.append(url)
            return (404, None) if len(called) > 1 else (204, None)

        zh.api = stub_api
        try:
            first = zh.apply_cleanup(decisions, "https://api.github.com",
                                     "o/r", "tok", confirm=True,
                                     audit_sink=audit)
            self.assertEqual(first["deleted"], 1)
            # A repeat run seeing HTTP 404 must be idempotent (already-absent).
            second = zh.apply_cleanup(decisions, "https://api.github.com",
                                      "o/r", "tok", confirm=True,
                                      audit_sink=audit)
        finally:
            zh.api = original_api
        self.assertEqual(second["already_absent"], 1)
        self.assertEqual(second["failed"], 0)
        lines = [json.loads(l) for l in audit.getvalue().splitlines()]
        self.assertEqual([e["status"] for e in lines],
                         ["attempted", "deleted", "attempted", "already-absent"])

    def test_fetch_inventory_retries_when_total_moves_mid_pagination(self):
        original = zh.api
        calls = {"n": 0}

        def stub(url, token, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # First listing: total claims 3 but only 2 rows arrive
                # (a new artifact was created mid-pagination).
                return 200, {"total_count": 3,
                             "artifacts": [{"id": 1}, {"id": 2}]}
            return 200, {"total_count": 3,
                         "artifacts": [{"id": 1}, {"id": 2}, {"id": 3}]}

        zh.api = stub
        try:
            items = zh.fetch_inventory("https://api.github.com", "o/r", "tok",
                                       sleep=lambda *_a: None)
        finally:
            zh.api = original
        self.assertEqual([i["id"] for i in items], [1, 2, 3])

    def test_lease_excludes_concurrent_cleanup(self):
        lease = self.root / "cleanup.lease"
        with zh.cleanup_lease(lease):
            with self.assertRaises(zh.CleanupError):
                with zh.cleanup_lease(lease):
                    pass
        with zh.cleanup_lease(lease):
            pass

    def test_non_historical_artifacts_never_deleted(self):
        self.assertFalse(zh.is_historical("README.md"))
        self.assertFalse(zh.is_historical("workflow-summary.json"))
        self.assertTrue(zh.is_historical("site-wind_na"))
        self.assertTrue(zh.is_historical("github-pages"))
        self.assertTrue(zh.is_historical("retention-plan-42"))


class WorkflowEnforcementTests(unittest.TestCase):
    def text(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_all_publishers_enforce_zero_history(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml", "deploy_artifact_only.yml"):
            text = self.text(name)
            self.assertIn("zero_history_cleanup.py", text, name)
            self.assertIn("--mode publisher", text, name)
            self.assertIn("--confirm-delete", text, name)
            self.assertIn("--parity-report", text, name)
            self.assertIn("verify_live_site.py", text, name)

    def test_failed_snapshot_cleanup_is_run_scoped_and_outside_publish_lock(self):
        for name, prerequisite in (("update_environment.yml", "needs.publish.result != 'success'"),
                                   ("update_fast_live.yml", "needs.persist.result != 'success'")):
            text = self.text(name)
            block = text[text.index("  zero_history_failed_cleanup:"):]
            self.assertIn("--mode failed-run", block, name)
            self.assertIn(prerequisite, block, name)
            self.assertNotIn("group: pages-publish", block, name)
        # Recovery deploy workflows serialize at workflow level, so their
        # failed-run cleanup jobs need no job-level lock but must exist.
        for name in ("deploy_pages_only.yml", "deploy_artifact_only.yml"):
            text = self.text(name)
            block = text[text.index("  zero_history_failed_cleanup:"):]
            self.assertIn("--mode failed-run", block, name)
            self.assertIn("needs.deploy.result != 'success'", block, name)
            self.assertIn("group: pages-publish", text.split("jobs:")[0], name)

    def test_no_historical_report_uploads(self):
        for name in ("cleanup_artifacts.yml", "shadow_payload_audit.yml"):
            text = self.text(name)
            self.assertNotIn("actions/upload-artifact", text, name)
        self.assertIn("--mode sweep", self.text("cleanup_artifacts.yml"))
        self.assertIn("compact_deployment_state.py", self.text("cleanup_artifacts.yml"))
        self.assertIn("contents: write", self.text("cleanup_artifacts.yml"))
        self.assertIn("--confirm-delete", self.text("cleanup_artifacts.yml"))

    def test_no_product_schedules_and_external_dispatch_intact(self):
        for name in ("update_environment.yml", "update_fast_live.yml"):
            text = self.text(name)
            self.assertNotIn("  schedule:", text, name)
            self.assertIn("workflow_dispatch:", text, name)
        self.assertIn("product:", self.text("update_environment.yml"))
        self.assertIn("force_cloud:", self.text("update_fast_live.yml"))
        # Only cleanup and storage-monitor workflows retain schedules.
        scheduled = [p.name for p in (REPO / ".github" / "workflows").glob("*.yml")
                     if "  schedule:" in p.read_text()]
        self.assertEqual(sorted(scheduled), ["cleanup_artifacts.yml", "storage_monitor.yml"])

    def test_compaction_callers_have_contents_write(self):
        for path in (REPO / ".github" / "workflows").glob("*.yml"):
            if "compact_deployment_state.py" in path.read_text():
                self.assertIn("contents: write", path.read_text(), path.name)

    def test_every_cleanup_caller_has_delete_permission(self):
        for path in (REPO / ".github" / "workflows").glob("*.yml"):
            text = path.read_text()
            if "zero_history_cleanup.py" in text and "--confirm-delete" in text:
                self.assertIn("actions: write", text, path.name)

    def test_snapshot_deletion_requires_verified_live_replacement(self):
        source = (REPO / "scripts" / "zero_history_cleanup.py").read_text()
        for marker in ("evaluate_snapshot_replacement",
                       "evaluate_transport_replacement",
                       "coverage_signature",
                       "live metadata hash mismatch",
                       "current live snapshot"):
            self.assertIn(marker, source, marker)
        # CLI derives the live base URL from the repository when not given.
        self.assertIn('github.io/{repo_name}', source)

    def test_generated_products_never_enter_git(self):
        text = (REPO / ".githooks" / "pre-commit").read_text()
        self.assertIn("git_generated_guard.py --staged", text)
        self.assertIn("repo_size_guard.py --staged", text)
        policy = json.loads((REPO / "config" / "git_policy.json").read_text())
        self.assertIn("site/", policy["generated_prefixes"])
        self.assertIn(".npy", policy["generated_suffixes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
