#!/usr/bin/env python3
"""Regression tests for permanent Git growth safeguards."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import repo_size_guard as guard
import git_generated_guard as staged_guard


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
    (repo / "scripts" / "a.py").write_text("print('ok')\n")
    (repo / "site").mkdir()
    (repo / "site" / "a.png").write_bytes(b"baseline-png")
    (repo / ".gitignore").write_text("site/\n")
    git(repo, "add", "-A")
    git(repo, "add", "-f", "site/a.png")
    git(repo, "commit", "-q", "-m", "baseline")
    return repo


def policy(root: Path, **overrides) -> Path:
    data = json.loads(guard.DEFAULT_POLICY.read_text())
    data.update(overrides)
    path = root / f"policy-{len(list(root.glob('policy-*')))}.json"
    path.write_text(json.dumps(data))
    return path


class GitPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = make_repo(self.root)
        self.policy = guard.load_policy(guard.DEFAULT_POLICY)

    def tearDown(self):
        self.tmp.cleanup()

    def test_legitimate_source_commit_succeeds(self):
        (self.repo / "scripts" / "b.py").write_text("print('b')\n")
        git(self.repo, "add", "scripts/b.py")
        self.assertEqual(guard.check_staged(self.repo, self.policy)["generated"], [])
        git(self.repo, "commit", "-q", "-m", "source")
        self.assertEqual(guard.check_committed(self.repo, self.policy)["generated"], [])

    def test_generated_staged_file_is_rejected_even_if_ignored(self):
        (self.repo / "site" / "new.bin").write_bytes(b"x")
        git(self.repo, "add", "-f", "site/new.bin")
        result = guard.check_staged(self.repo, self.policy)
        self.assertIn("site/new.bin", result["generated"])

    def test_generated_change_accumulates_in_history(self):
        (self.repo / "site" / "a.png").write_bytes(b"changed-png")
        git(self.repo, "add", "-f", "site/a.png")
        git(self.repo, "commit", "-q", "-m", "generated")
        result = guard.check_committed(self.repo, self.policy)
        self.assertIn("site/a.png", result["generated"])
        self.assertIn("site/a.png", result["accumulated"])

    def test_root_baseline_is_allowed_but_no_second_version(self):
        result = guard.check_committed(self.repo, self.policy)
        self.assertEqual(result["generated"], [])
        self.assertEqual(result["accumulated"], [])

    def test_oversized_blob_rejected(self):
        pol = guard.load_policy(policy(self.root, limits={
            "warn_packed_bytes": 10 ** 9, "hard_packed_bytes": 10 ** 10,
            "max_blob_bytes": 10}))
        (self.repo / "scripts" / "big.bin").write_bytes(b"x" * 100)
        git(self.repo, "add", "scripts/big.bin")
        self.assertTrue(guard.check_staged(self.repo, pol)["oversized"])

    def test_pack_warning_and_hard_ceiling(self):
        warn = guard.load_policy(policy(self.root, limits={
            "warn_packed_bytes": 1, "hard_packed_bytes": 10 ** 12,
            "max_blob_bytes": 10 ** 9}))
        result = guard.check_pack(self.repo, warn)
        self.assertTrue(result["warnings"])
        self.assertFalse(result["hard_exceeded"])
        hard = guard.load_policy(policy(self.root, limits={
            "warn_packed_bytes": 1, "hard_packed_bytes": 1,
            "max_blob_bytes": 10 ** 9}))
        self.assertTrue(guard.check_pack(self.repo, hard)["hard_exceeded"])

    def test_unauthorized_exception_rejected(self):
        path = self.root / "bad-exception.json"
        data = json.loads(guard.DEFAULT_POLICY.read_text())
        data["allowed_exceptions"] = [{"path": "site/", "reason": "x"}]
        path.write_text(json.dumps(data))
        with self.assertRaises(guard.PolicyError):
            guard.load_policy(path)

    def test_authorized_exception_allows_exact_path(self):
        path = self.root / "exception.json"
        data = json.loads(guard.DEFAULT_POLICY.read_text())
        data["allowed_exceptions"] = [{"path": "site/a.png",
                                       "authorized": True,
                                       "reason": "protected baseline"}]
        path.write_text(json.dumps(data))
        pol = guard.load_policy(path)
        self.assertEqual(guard.path_violations(["site/a.png"], pol), [])
        self.assertEqual(guard.path_violations(["site/b.png"], pol),
                         ["site/b.png"])

    def test_generated_detected_regardless_of_extension(self):
        self.assertTrue(guard.is_generated("site/whatever.data", self.policy))
        self.assertTrue(guard.is_generated("output/state/x.npy", self.policy))
        self.assertFalse(guard.is_generated("assets/mask.png", self.policy))

    def test_generated_mask_caches_rejected_anywhere(self):
        self.assertTrue(guard.is_generated("assets/global_landonly.npy", self.policy))
        self.assertTrue(guard.is_generated("assets/north_america_lakes.npy", self.policy))
        self.assertEqual(
            guard.path_violations(["assets/global_landonly.npy", "assets/mask.png"],
                                  self.policy),
            ["assets/global_landonly.npy"])
        self.assertEqual(staged_guard.violations(
            ["assets/global_landonly.npy", "assets/mask.png"]),
            ["assets/global_landonly.npy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
