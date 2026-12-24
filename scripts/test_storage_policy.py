#!/usr/bin/env python3
"""Tests for post-publication cleanup, artifact reconciliation and hooks."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import post_publication_cleanup as cleanup
import reconcile_artifacts as reconcile

REPO = Path(__file__).resolve().parent.parent


def artifact(aid, name="site-cloud_cover_na", size=100, digest=None,
            created="2026-12-20T00:00:00Z"):
    return {"id": str(aid), "name": name, "size": size,
            "digest": digest or f"d{aid}", "created": created,
            "expires": "2027-03-20T00:00:00Z", "run_id": "1",
            "expired": "False"}


def state(pending=None, transport="10"):
    return {"pending": pending,
            "last_payload": {"manifest_sha256": "m",
                             "transport_artifact": {"artifact_id": transport}}}


def evidence(**overrides):
    data = {"live_parity_ok": True, "manifest_sha256": "m",
            "transport_artifact_id": "10"}
    data.update(overrides)
    return data


class PostPublicationCleanupTests(unittest.TestCase):
    def test_verified_replacement_prunes_only_superseded_and_duplicates(self):
        artifacts = [
            artifact(1, digest="same"), artifact(2, digest="same"),
            artifact(3), artifact(9, name="github-pages", digest="t9"),
            artifact(10, name="github-pages", digest="t10"),
        ]
        result = cleanup.plan_cleanup(
            artifacts, state(), {"1"}, evidence())
        actions = {d["artifact_id"]: d["action"] for d in result["decisions"]}
        self.assertEqual(actions["1"], "keep")
        self.assertEqual(actions["2"], "delete")
        self.assertEqual(actions["3"], "keep")
        self.assertEqual(actions["9"], "delete")
        self.assertEqual(actions["10"], "keep")

    def test_pending_publication_blocks_transport_deletion(self):
        result = cleanup.plan_cleanup(
            [artifact(9, name="github-pages"), artifact(10, name="github-pages")],
            state(pending={"state": "ambiguous"}), set(), evidence())
        actions = {d["artifact_id"]: d["action"] for d in result["decisions"]}
        self.assertEqual(actions["9"], "keep")
        self.assertEqual(actions["10"], "keep")

    def test_missing_or_failed_parity_evidence_blocks(self):
        for ev in (None, evidence(live_parity_ok=False),
                   evidence(manifest_sha256="other"),
                   evidence(transport_artifact_id="99")):
            result = cleanup.plan_cleanup(
                [artifact(9, name="github-pages")], state(), set(), ev)
            self.assertEqual(result["decisions"][0]["action"], "keep")
            self.assertTrue(result["summary"]["blocked"])

    def test_protected_transport_is_never_deleted(self):
        result = cleanup.plan_cleanup(
            [artifact(10, name="github-pages")], state(),
            {"10"}, evidence())
        self.assertEqual(result["decisions"][0]["action"], "keep")

    def test_dry_run_and_confirmed_apply(self):
        result = cleanup.plan_cleanup(
            [artifact(1, digest="same"), artifact(2, digest="same")],
            state(), {"1"}, evidence())
        called = []
        dry = cleanup.apply_cleanup(result, called.append)
        self.assertEqual(called, [])
        done = cleanup.apply_cleanup(result, called.append, confirm=True)
        self.assertEqual(called, ["2"])
        self.assertEqual(done["deleted"], 1)

    def test_blocked_apply_refuses(self):
        result = cleanup.plan_cleanup(
            [artifact(9, name="github-pages")], state(), set(), None)
        with self.assertRaises(cleanup.CleanupError):
            cleanup.apply_cleanup(result, lambda _: 204, confirm=True)

    def test_delete_failure_recorded(self):
        result = cleanup.plan_cleanup(
            [artifact(1, digest="same"), artifact(2, digest="same")],
            state(), {"1"}, evidence())
        def fail(_):
            raise RuntimeError("boom")
        summary = cleanup.apply_cleanup(result, fail, confirm=True)
        self.assertEqual(summary["failed"], 1)


class AdversarialCleanupTests(unittest.TestCase):
    def _result(self):
        return cleanup.plan_cleanup(
            [artifact(1, digest="same"), artifact(2, digest="same"),
             artifact(3, digest="other")], state(), {"1"}, evidence())

    def test_concurrent_cleanup_cannot_enter(self):
        import tempfile, threading
        with tempfile.TemporaryDirectory() as tmp:
            lease = Path(tmp) / "cleanup.lease"
            entered, release = threading.Event(), threading.Event()
            errors = []
            def holder():
                with cleanup.cleanup_lease(lease):
                    entered.set(); release.wait(5)
            thread = threading.Thread(target=holder); thread.start()
            self.assertTrue(entered.wait(5))
            try:
                with self.assertRaises(cleanup.CleanupError):
                    with cleanup.cleanup_lease(lease):
                        pass
            finally:
                release.set(); thread.join(5)
            self.assertFalse(errors)

    def test_interrupted_cleanup_restarts_idempotently(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            calls = []
            def interrupt(artifact_id):
                calls.append(artifact_id)
                if len(calls) == 2:
                    raise KeyboardInterrupt
                return 204
            result = cleanup.plan_cleanup(
                [artifact(1, digest="a"), artifact(2, digest="a"),
                 artifact(3, digest="b"), artifact(4, digest="b")],
                state(), {"1", "3"}, evidence())
            with self.assertRaises(KeyboardInterrupt):
                cleanup.apply_cleanup(result, interrupt, confirm=True,
                                      audit_log=audit)
            self.assertEqual(len(calls), 2)
            calls.clear()
            summary = cleanup.apply_cleanup(
                result, lambda i: calls.append(i) or 204, confirm=True,
                audit_log=audit)
            self.assertEqual(calls, ["4"])
            self.assertTrue(any(r["status"] == "resumed-skip"
                                for r in summary["results"]))

    def test_incomplete_inventory_cannot_produce_executable_plan(self):
        result = cleanup.plan_cleanup(
            [artifact(1, digest="same"), artifact(2, digest="same")],
            state(), {"1"}, evidence(), inventory_complete=False)
        self.assertTrue(result["summary"]["blocked"])
        self.assertIn("inventory is incomplete",
                      " ".join(result["summary"]["problems"]))
        self.assertFalse(any(d["action"] == "delete" for d in result["decisions"]))
        with self.assertRaises(cleanup.CleanupError):
            cleanup.apply_cleanup(result, lambda _: 204, confirm=True)

    def test_recovery_dependency_revokes_prior_eligibility(self):
        before = self._result()
        self.assertEqual(
            next(d for d in before["decisions"]
                 if d["artifact_id"] == "2")["action"], "delete")
        after = cleanup.plan_cleanup(
            [artifact(1, digest="same"), artifact(2, digest="same")],
            state(), {"1"}, evidence(), recovery_dependencies={"2"})
        entry = next(d for d in after["decisions"] if d["artifact_id"] == "2")
        self.assertEqual(entry["action"], "keep")
        self.assertIn("recovery dependency", entry["reason"])


class ReconcileTests(unittest.TestCase):
    def test_rows_distinguish_current_duplicate_unverified_transport(self):
        artifacts = [artifact(1, digest="same"), artifact(2, digest="same"),
                     artifact(3), artifact(10, name="github-pages"),
                     artifact(9, name="github-pages")]
        rows = reconcile.reconcile(artifacts, {"site-cloud_cover_na": {
            "id": "1", "digest": "same"}}, state())
        by = {r["artifact_id"]: r for r in rows}
        self.assertEqual(by["1"]["status"], "current_verified_baseline")
        self.assertEqual(by["1"]["deletion_eligibility"], "never_delete")
        self.assertEqual(by["2"]["status"], "exact_duplicate_of_current")
        self.assertEqual(by["3"]["status"], "unverified")
        self.assertEqual(by["10"]["status"], "active_transport")
        self.assertEqual(by["9"]["status"], "transport_unverified")

    def test_age_never_creates_eligibility(self):
        rows = reconcile.reconcile(
            [artifact(1, created="2020-01-01T00:00:00Z")], {}, {})
        self.assertEqual(rows[0]["deletion_eligibility"],
                         "requires_content_verification")

    def test_product_association(self):
        self.assertEqual(reconcile.product_of("site-gamefish-walleye"),
                         "gamefish_walleye")
        self.assertEqual(reconcile.product_of("retention-plan-1"), "none")


class HookInstallationTests(unittest.TestCase):
    def test_fresh_repo_installs_hooks_and_rejects_generated_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e"], check=True)
            shutil.copytree(REPO / ".githooks", repo / ".githooks")
            (repo / "scripts").mkdir()
            for name in ("git_generated_guard.py", "repo_size_guard.py",
                         "install_git_hooks.sh"):
                shutil.copy2(REPO / "scripts" / name, repo / "scripts" / name)
            (repo / "config").mkdir()
            shutil.copy2(REPO / "config" / "git_policy.json",
                         repo / "config" / "git_policy.json")
            subprocess.run(["sh", "scripts/install_git_hooks.sh"], cwd=repo,
                           check=True, capture_output=True)
            configured = subprocess.run(
                ["git", "-C", str(repo), "config", "--get", "core.hooksPath"],
                capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(configured, ".githooks")
            (repo / "site").mkdir()
            (repo / "site" / "bad.png").write_bytes(b"x")
            subprocess.run(["git", "-C", str(repo), "add", "-f", "site/bad.png"],
                           check=True)
            result = subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "bad"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            subprocess.run(["git", "-C", str(repo), "reset", "-q"], check=True)
            (repo / "source.py").write_text("print('ok')\n")
            subprocess.run(["git", "-C", str(repo), "add", "source.py"], check=True)
            ok = subprocess.run(["git", "-C", str(repo), "commit", "-m", "good"],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
