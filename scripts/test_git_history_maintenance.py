#!/usr/bin/env python3
"""Tests for Git history maintenance and generated-path guard."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import git_generated_guard as guard
import git_history_maintenance as maintenance


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=True).stdout


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "build.py").write_text("print('ok')\n")
    (repo / "config").mkdir()
    (repo / "config" / "a.json").write_text('{"a": 1}\n')
    for rel, data in (("site/a.png", b"png-one"), ("kml/a.kml", b"<kml/>"),
                      ("output/state/s.json", b"{}"),
                      ("deployment_state.json", b'{"revision": 1}')):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "initial")
    (repo / "site" / "a.png").write_bytes(b"png-two")
    (repo / "output" / "state" / "s.json").write_bytes(b'{"two": 2}')
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "generated update")
    return repo


class MaintenanceTests(unittest.TestCase):
    def test_scan_plan_prepare_verify_resume_and_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = make_repo(root)
            scan = maintenance.scan_generated_history(repo)
            self.assertGreaterEqual(scan["generated_paths"], 4)
            self.assertGreaterEqual(scan["unique_generated_blobs"], 4)

            info = maintenance.plan(repo)
            self.assertEqual(info["source_files"], 2)
            self.assertGreater(info["old_git_bytes"], 0)
            self.assertFalse((root / "fresh").exists())

            state = maintenance.prepare(repo, root / "fresh")
            self.assertTrue(state["verified"])
            self.assertEqual(state["fresh_files"], 2)
            fresh = Path(state["fresh_repo"])
            self.assertFalse((fresh / "site").exists())
            self.assertTrue((fresh / "scripts" / "build.py").exists())
            self.assertEqual(maintenance.verify(fresh)["ok"], True)

            resumed = maintenance.prepare(repo, root / "fresh")
            self.assertTrue(resumed.get("resumed"))
            self.assertEqual(resumed["fresh_commit"], state["fresh_commit"])

            status = maintenance.resume(root / "maintenance_state.json")
            self.assertIn("ready", status["resume"])

            with self.assertRaises(PermissionError):
                maintenance.replace_remote(
                    root / "maintenance_state.json", remote=str(root / "remote.git"),
                    branch="main", authorize=False, confirm=False)

            remote = root / "remote.git"
            subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
            replaced = maintenance.replace_remote(
                root / "maintenance_state.json", remote=str(remote),
                branch="main", authorize=True, confirm=True)
            self.assertTrue(replaced["remote_replaced"])
            log = git(remote, "log", "--oneline", "main")
            self.assertIn("Fresh history", log)
            names = git(remote, "ls-tree", "-r", "--name-only", "main")
            self.assertNotIn("site/", names)
            self.assertNotIn("kml/", names)
            self.assertNotIn("output/", names)

    def test_tampered_fresh_history_fails_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = make_repo(root)
            state = maintenance.prepare(repo, root / "fresh")
            fresh = Path(state["fresh_repo"])
            (fresh / "site").mkdir()
            (fresh / "site" / "bad.png").write_bytes(b"bad")
            git(fresh, "add", "-A")
            git(fresh, "commit", "-q", "-m", "tamper")
            self.assertFalse(maintenance.verify(fresh)["ok"])


class GuardTests(unittest.TestCase):
    def test_generated_detection(self):
        self.assertTrue(guard.is_generated("site/index.html"))
        self.assertTrue(guard.is_generated("kml/a.kml"))
        self.assertTrue(guard.is_generated("output/state/s.json"))
        self.assertTrue(guard.is_generated("deployment_state.json"))
        self.assertFalse(guard.is_generated("scripts/build.py"))
        self.assertFalse(guard.is_generated("config/a.json"))
        self.assertEqual(
            guard.violations(["scripts/a.py", "site/a.png", "kml/a.kml"]),
            ["kml/a.kml", "site/a.png"])

    def test_guard_cli_rejects_and_allows(self):
        self.assertEqual(guard.main(["scripts/a.py", "config/a.json"]), 0)
        self.assertEqual(guard.main(["site/a.png"]), 1)

    def test_guard_staged_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git(repo, "init", "-q")
            git(repo, "config", "user.name", "Test")
            git(repo, "config", "user.email", "test@example.invalid")
            (repo / "site").mkdir()
            (repo / "site" / "a.png").write_bytes(b"x")
            git(repo, "add", "-A")
            self.assertEqual(guard.main(["--repo", str(repo), "--staged"]), 1)


class CommitPathTests(unittest.TestCase):
    def test_both_generated_commit_paths_are_guarded(self):
        import persist_fast_outputs
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git(repo, "init", "-q")
            with self.assertRaises(persist_fast_outputs.PersistError):
                persist_fast_outputs.apply_plan(
                    repo, {"site/a.png": Path("unused")}, "msg", False)
        root = Path(__file__).resolve().parent.parent
        workflow = (root / ".github" / "workflows" /
                    "update_environment.yml").read_text()
        # Artifact-only publication: no workflow writes generated products to Git.
        for forbidden in ("git add site", "git commit -m", "git push origin"):
            self.assertNotIn(forbidden, workflow, forbidden)
        hook = (root / ".githooks" / "pre-commit").read_text()
        self.assertIn("git_generated_guard.py --staged", hook)
        ci = (root / ".github" / "workflows" / "validate_pipeline.yml").read_text()
        self.assertIn("test_git_policy.py", ci)


class DeployPathTests(unittest.TestCase):
    def test_deploy_only_workflows_never_commit_or_push(self):
        repo = Path(__file__).resolve().parent.parent
        for name in ("deploy_pages_only.yml", "deploy_artifact_only.yml"):
            text = (repo / ".github" / "workflows" / name).read_text()
            self.assertNotIn("git commit", text, name)
            self.assertNotIn("git push", text, name)


class PolicyTests(unittest.TestCase):
    def test_policy_file_documents_permanent_rule(self):
        policy = Path(__file__).resolve().parent.parent / "GIT_HISTORY_POLICY.md"
        text = policy.read_text()
        for phrase in ("authoritative", "generated", "not retained",
                       "site", "KML", "dry-run"):
            self.assertIn(phrase.lower(), text.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
