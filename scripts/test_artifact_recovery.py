#!/usr/bin/env python3
"""Regression tests for artifact-mode recovery (isolated, no live services).

Covers:
* resolving a retained Pages payload artifact by id (mock API),
* staging with content validation and rejection of hostile archives,
* verifying a staged payload against the durable deployment lineage,
* a full N -> N-1 -> N rollback cycle on the deployment state machine,
* compare-and-swap rejection of a stale deployment-state writer against a
  real local Git ref (an isolated test repository).

Run: python scripts/test_artifact_recovery.py
"""

from __future__ import annotations

import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import artifact_recovery  # noqa: E402
import deployment_state  # noqa: E402

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

META = {
    "product": "example",
    "title": "Example",
    "source_version": "v1",
    "data_time_utc": "2026-12-14 00:00 UTC",
    "processing_time_utc": "2026-12-14 00:05 UTC",
    "observation_time_utc": "2026-12-14 00:00 UTC",
    "legend_size": [640, 210],
}
VALID_KML = (b'<?xml version="1.0" encoding="utf-8"?>'
             b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
             b'<name>Example</name></Document></kml>')


def make_png(size=(8, 8)):
    buffer = io.BytesIO()
    Image.new("RGBA", size, (20, 120, 200, 180)).save(buffer, "PNG")
    return buffer.getvalue()


VERSIONS = {
    "v1": ("20261214T0000", "2026-12-14 12:05 AM UTC"),
    "v2": ("20261215T0000", "2026-12-15 12:05 AM UTC"),
    "v3": ("20261216T0000", "2026-12-16 12:05 AM UTC"),
}


def product_dir(root, name, version="v1", png=None):
    directory = Path(root) / name
    directory.mkdir(parents=True, exist_ok=True)
    source_version, processing = VERSIONS[version]
    meta = dict(META, product=name, source_version=source_version,
                processing_time_utc=processing)
    (directory / "metadata.json").write_text(json.dumps(meta))
    (directory / "current.png").write_bytes(png if png is not None else make_png())
    (directory / "legend.png").write_bytes(make_png())
    return directory


def build_zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def state_for(payload, *, run_id="100", commit="aaa", job="publish",
              allow_rollback=False, reason=None, operator=None, state=None):
    payload_obj, payload_sha = deployment_state.payload_manifest(payload)
    candidate = deployment_state._capture(payload)
    base = state if state is not None else deployment_state.empty_state()
    begun = deployment_state.begin(
        base, candidate, run_id=run_id, commit=commit, job=job,
        allow_rollback=allow_rollback, reason=reason, operator=operator,
        payload=payload_obj, payload_sha=payload_sha)
    return deployment_state.finish(
        begun, status="success", run_id=run_id, page_url="https://example")


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        status, body, ctype = self.server.routes.get(
            path, (404, b"", "text/plain"))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, *args):
        pass


class _ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.routes = {}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)


class ResolveTests(_ServerCase):
    def _artifact(self, **overrides):
        artifact = {
            "id": 42,
            "name": "github-pages",
            "size_in_bytes": 1234,
            "expired": False,
            "digest": "sha256:" + "a" * 64,
            "created_at": "2026-12-19T00:00:00Z",
            "expires_at": "2027-03-19T00:00:00Z",
            "workflow_run": {"id": 77, "head_sha": "abc123",
                             "repository_id": 9, "head_repository_id": 9},
        }
        artifact.update(overrides)
        self.server.routes["/repos/o/r/actions/artifacts/42"] = (
            200, json.dumps(artifact).encode(), "application/json")
        return artifact

    def _resolve(self):
        return artifact_recovery.resolve(
            repo="o/r", artifact_id=42, token="t", api_url=self.base,
            sleep=lambda _s: None)

    def test_valid_artifact_resolves(self):
        self._artifact()
        identity = self._resolve()
        self.assertEqual(identity["artifact_id"], 42)
        self.assertEqual(identity["run_id"], "77")
        self.assertEqual(identity["run_head_sha"], "abc123")
        self.assertEqual(identity["digest"], "sha256:" + "a" * 64)

    def test_expired_artifact_is_refused(self):
        self._artifact(expired=True)
        with self.assertRaises(artifact_recovery.RecoveryError):
            self._resolve()

    def test_wrong_name_is_refused(self):
        self._artifact(name="site-wind_na")
        with self.assertRaises(artifact_recovery.RecoveryError):
            self._resolve()

    def test_invalid_digest_is_refused(self):
        self._artifact(digest="md5:xyz")
        with self.assertRaises(artifact_recovery.RecoveryError):
            self._resolve()

    def test_missing_run_identity_is_refused(self):
        self._artifact(workflow_run={})
        with self.assertRaises(artifact_recovery.RecoveryError):
            self._resolve()


class StageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _members(self):
        return {
            "index.html": b"<html>ok</html>",
            "a/metadata.json": json.dumps(META).encode(),
            "a/current.png": make_png(),
            "a/legend.png": make_png(),
            "kml/x.kml": VALID_KML,
        }

    def test_valid_payload_stages_with_manifest(self):
        zip_path = build_zip(self.root / "good.zip", self._members())
        result = artifact_recovery.stage(zip_path, self.root / "payload")
        self.assertEqual(result["files"], 5)
        self.assertRegex(result["manifest_sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue((self.root / "payload" / "a" / "current.png").is_file())

    def test_path_traversal_is_rejected(self):
        zip_path = build_zip(self.root / "evil.zip",
                             {"../evil.txt": b"x"})
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.stage(zip_path, self.root / "payload")

    def test_symlink_member_is_rejected(self):
        zip_path = self.root / "link.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            info = zipfile.ZipInfo("a/link.png")
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, "target")
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.stage(zip_path, self.root / "payload")

    def test_corrupt_png_is_rejected(self):
        members = self._members()
        members["a/current.png"] = b"not a png"
        zip_path = build_zip(self.root / "bad.zip", members)
        with self.assertRaises(Exception):
            artifact_recovery.stage(zip_path, self.root / "payload")

    def test_invalid_metadata_is_rejected(self):
        members = self._members()
        members["a/metadata.json"] = b"{"
        zip_path = build_zip(self.root / "badmeta.zip", members)
        with self.assertRaises(Exception):
            artifact_recovery.stage(zip_path, self.root / "payload")

    def test_empty_file_is_rejected(self):
        members = self._members()
        members["a/extra.bin"] = b""
        zip_path = build_zip(self.root / "empty.zip", members)
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.stage(zip_path, self.root / "payload")


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _payload(self, name, version, product="a"):
        directory = self.root / name
        product_dir(directory, product, version=version)
        return directory

    def _write_state(self, state, name="state.json"):
        path = self.root / name
        path.write_text(json.dumps(state))
        return path

    def test_matching_payload_verifies(self):
        payload = self._payload("n", "v2")
        state = state_for(payload)
        report = artifact_recovery.verify(payload, self._write_state(state))
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["lineage_match"], "last_payload")

    def test_tampered_raster_is_rejected(self):
        payload = self._payload("n", "v2")
        state = state_for(payload)
        (payload / "a" / "current.png").write_bytes(make_png(size=(9, 9)))
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.verify(payload, self._write_state(state))

    def test_missing_product_is_rejected(self):
        payload = self._payload("n", "v2")
        state = state_for(payload)
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.verify(empty, self._write_state(state))

    def test_pending_intent_blocks_a_different_payload(self):
        payload = self._payload("n", "v2")
        state = state_for(payload)
        payload_obj, payload_sha = deployment_state.payload_manifest(payload)
        pending = deployment_state.begin(
            state, deployment_state._capture(payload), run_id="200",
            commit="bbb", job="publish", payload=payload_obj,
            payload_sha=payload_sha)
        state_path = self._write_state(pending)
        other = self._payload("other", "v3", product="b")
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.verify(other, state_path)
        # The exact pending payload may be resumed.
        report = artifact_recovery.verify(payload, state_path)
        self.assertEqual(report["manifest_sha256"], payload_sha)

    def test_rollback_requires_explicit_authorization(self):
        old = self._payload("old", "v1")
        new = self._payload("new", "v2")
        state = state_for(new)
        state_path = self._write_state(state)
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.verify(old, state_path)
        report = artifact_recovery.verify(old, state_path, allow_rollback=True)
        self.assertTrue(report["allow_rollback"])

    def test_lineage_resolves_transport_artifact(self):
        payload = self._payload("n", "v2")
        state = state_for(payload)
        state["last_payload"]["transport_artifact"] = {
            "artifact_id": "777", "digest": "sha256:" + "b" * 64}
        record = artifact_recovery.lineage(state, "777")
        self.assertEqual(record["artifact_digest"], "sha256:" + "b" * 64)
        self.assertEqual(record["commit"], "aaa")
        with self.assertRaises(artifact_recovery.RecoveryError):
            artifact_recovery.lineage(state, "999")

    def test_n_to_n_minus_1_to_n_cycle(self):
        v1 = self._payload("v1", "v1")
        v2 = self._payload("v2", "v2")
        s1 = state_for(v2, run_id="10")
        # N-1 rollback with an explicit operator decision.
        s2 = state_for(v1, run_id="11", allow_rollback=True,
                       reason="verify rollback drill", operator="audit",
                       state=s1)
        self.assertEqual(s2["deployed"]["a"]["source_version"],
                         VERSIONS["v1"][0])
        self.assertEqual(s2["high_water"]["a"]["source_version"],
                         VERSIONS["v2"][0])
        self.assertIn("rollback", s2["last_deployment"])
        self.assertEqual(s2["last_deployment"]["rollback"]["operator"], "audit")
        # Back to N: high-water already knows v2, so this is a normal forward.
        s3 = state_for(v2, run_id="12", state=s2)
        self.assertEqual(s3["deployed"]["a"]["source_version"],
                         VERSIONS["v2"][0])
        self.assertEqual(s3["last_deployment"]["status"], "success")
        self.assertIsNone(s3["pending"])
        report = artifact_recovery.verify(v2, self._write_state(s3))
        self.assertEqual(report["problems"], [])


class CompareAndSwapRefTests(unittest.TestCase):
    """Push the deployment-state ref in an isolated local Git repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.remote = root / "remote.git"
        self.work = root / "work"
        subprocess.run(["git", "init", "--bare", "-q", str(self.remote)],
                       check=True)
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        subprocess.run(["git", "-C", str(self.work), "remote", "add",
                        "origin", str(self.remote)], check=True)
        self.state = root / "deployment_state.json"
        self.state.write_text(json.dumps(deployment_state.empty_state()))

    def _push(self, expected_sha):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "deployment_state_ref.py"),
             "--ref", "deployment-state", "push", "--file", str(self.state),
             "--message", "test", "--expected-sha", expected_sha,
             "--sha-out", str(self.state) + ".sha"],
            cwd=self.work, capture_output=True, text=True)

    def test_stale_writer_is_rejected(self):
        first = self._push("")
        self.assertEqual(first.returncode, 0, first.stderr)
        sha1 = Path(str(self.state) + ".sha").read_text().strip()
        self.state.write_text(json.dumps(
            dict(deployment_state.empty_state(), revision=1)))
        second = self._push(sha1)
        self.assertEqual(second.returncode, 0, second.stderr)
        sha2 = Path(str(self.state) + ".sha").read_text().strip()
        self.assertNotEqual(sha1, sha2)
        # A writer that still believes sha1 is current must be rejected.
        self.state.write_text(json.dumps(
            dict(deployment_state.empty_state(), revision=2)))
        stale = self._push(sha1)
        self.assertEqual(stale.returncode, 1)
        self.assertIn("stale revision", stale.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
