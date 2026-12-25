#!/usr/bin/env python3
"""Regression tests for automatic zero-history artifact enforcement."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import zero_history_cleanup as zh  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def artifact(aid, name, run_id, size=1000):
    return {"id": aid, "name": name, "size_in_bytes": size,
            "workflow_run": {"id": run_id}}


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

    def test_publisher_deletes_verified_product_and_transport(self):
        artifacts = [artifact(1, "site-wind_na", 100),
                     artifact(2, "site-precipitation_na", 200),
                     artifact(900, "github-pages", 100),
                     artifact(901, "github-pages", 50)]
        cache = {"200": {"status": "completed", "conclusion": "success"},
                 "50": {"status": "completed", "conclusion": "failure"}}
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="publisher", run_id=100,
            parity_report=self.parity, runs_cache=cache)
        by_id = {str(d["artifact_id"]): d["action"] for d in decisions}
        self.assertEqual(by_id, {"1": "delete", "2": "delete",
                                 "900": "delete", "901": "delete"})
        self.assertEqual(summary["delete"], 4)
        self.assertFalse(summary["blocked"])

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
                     artifact(11, "github-pages", 201)]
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
        decisions, summary = zh.plan_cleanup(
            artifacts, state(), mode="sweep", runs_cache=cache)
        self.assertEqual(summary["delete"], 4)
        self.assertEqual(summary["blocked"], False)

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

    def test_failed_snapshots_do_not_accumulate(self):
        for name in ("update_environment.yml", "update_fast_live.yml"):
            text = self.text(name)
            self.assertIn("zero_history_failed_cleanup:", text, name)
            self.assertIn("--mode failed-run", text, name)
            self.assertIn("group: pages-publish", text, name)

    def test_no_historical_report_uploads(self):
        for name in ("cleanup_artifacts.yml", "shadow_payload_audit.yml"):
            text = self.text(name)
            self.assertNotIn("actions/upload-artifact", text, name)
        self.assertIn("--mode sweep", self.text("cleanup_artifacts.yml"))
        self.assertIn("--confirm-delete", self.text("cleanup_artifacts.yml"))

    def test_no_product_schedules_and_external_dispatch_intact(self):
        for name in ("update_environment.yml", "update_fast_live.yml"):
            text = self.text(name)
            self.assertNotIn("  schedule:", text, name)
            self.assertIn("workflow_dispatch:", text, name)
        self.assertIn("product:", self.text("update_environment.yml"))
        self.assertIn("force_cloud:", self.text("update_fast_live.yml"))
        # Only the cleanup workflow retains a schedule.
        scheduled = [p.name for p in (REPO / ".github" / "workflows").glob("*.yml")
                     if "  schedule:" in p.read_text()]
        self.assertEqual(scheduled, ["cleanup_artifacts.yml"])

    def test_generated_products_never_enter_git(self):
        text = (REPO / ".githooks" / "pre-commit").read_text()
        self.assertIn("git_generated_guard.py --staged", text)
        self.assertIn("repo_size_guard.py --staged", text)
        policy = json.loads((REPO / "config" / "git_policy.json").read_text())
        self.assertIn("site/", policy["generated_prefixes"])
        self.assertIn(".npy", policy["generated_suffixes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
