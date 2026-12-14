#!/usr/bin/env python3
"""Regression tests for the Pages publishing safety fixes.

Runs against the real production modules (publish_guard, remote_content,
live_sync_audit, verify_site_integrity) using a local fake HTTP server and
temporary directories.  The real Pages site is never contacted or modified.

Run: python scripts/test_publish_safety.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import live_sync_audit  # noqa: E402
import publish_guard  # noqa: E402
import remote_content  # noqa: E402
import verify_site_integrity  # noqa: E402
from remote_content import InvalidRemoteContent  # noqa: E402

BASE = "https://example.github.io/repo"
META = {
    "product": "example",
    "title": "Example",
    "source_version": "v1",
    "data_time_utc": "2026-12-14 00:00 UTC",
    "processing_time_utc": "2026-12-14 00:05 UTC",
    "observation_time_utc": "2026-12-14 00:00 UTC",
}
VALID_KML = (b'<?xml version="1.0" encoding="utf-8"?>'
             b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
             b'<name>Example</name></Document></kml>')


def make_png(color=(20, 120, 200, 180), size=(8, 8)):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, "PNG")
    return buffer.getvalue()


class _Handler(BaseHTTPRequestHandler):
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


class _ServerTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.routes = {}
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

    def route(self, path, status=200, body=b"", ctype="application/octet-stream"):
        self.server.routes[path] = (status, body, ctype)
        return self.base + path


class RemoteResponseTests(_ServerTestCase):
    def test_http_200_empty_body_is_rejected_by_json_validator(self):
        url = self.route("/empty.json", body=b"", ctype="application/json")
        raw = publish_guard._request_bytes(url, timeout=5)
        self.assertEqual(raw, b"")
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_json_bytes(raw)

    def test_http_200_truncated_png_is_rejected(self):
        png = make_png()
        url = self.route("/truncated.png", body=png[: len(png) // 2],
                         ctype="image/png")
        raw = publish_guard._request_bytes(url, timeout=5)
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_png_bytes(raw)

    def test_http_200_malformed_json_is_rejected(self):
        url = self.route("/bad.json", body=b'{"product": ',
                         ctype="application/json")
        raw = publish_guard._request_bytes(url, timeout=5)
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_json_bytes(raw)

    def test_http_200_html_error_page_is_rejected(self):
        html = b"<!DOCTYPE html><html><body>503 upstream</body></html>"
        url = self.route("/html.json", body=html, ctype="text/html")
        raw = publish_guard._request_bytes(url, timeout=5)
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_json_bytes(raw)
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_kml_bytes(raw)

    def test_http_200_malformed_kml_is_rejected(self):
        url = self.route("/bad.kml", body=b"<kml><Document>",
                         ctype="application/xml")
        raw = publish_guard._request_bytes(url, timeout=5)
        with self.assertRaises(InvalidRemoteContent):
            remote_content.validate_kml_bytes(raw)

    def test_http_404_returns_none(self):
        self.assertIsNone(
            publish_guard._request_bytes(self.base + "/absent.json", timeout=5))

    def test_http_503_retries_then_fails_without_content(self):
        url = self.route("/down.json", status=503, body=b"")
        original_sleep = publish_guard.time.sleep
        publish_guard.time.sleep = lambda _seconds: None
        try:
            with self.assertRaises(urllib.error.HTTPError):
                publish_guard._request_bytes(url, timeout=5)
        finally:
            publish_guard.time.sleep = original_sleep

    def test_valid_formats_pass(self):
        png = make_png()
        self.assertEqual(remote_content.validate_png_bytes(png), (8, 8))
        meta = remote_content.validate_metadata_json_bytes(
            json.dumps(META).encode())
        self.assertEqual(meta["product"], "example")
        root = remote_content.validate_kml_bytes(VALID_KML)
        self.assertTrue(root.tag.endswith("kml"))


class LiveSyncAuditTests(_ServerTestCase):
    MEMBERS = ("cloud_cover_na_basin", "cloud_cover_na_continental",
               "cloud_cover_na_global", "North_America_Live_Cloud_Cover.kml")

    def _routes(self, override=None):
        routes = {}
        png = make_png()
        meta = json.dumps(META).encode()
        for directory in ("cloud_cover_na",) + self.MEMBERS[:3]:
            routes[f"/{directory}/metadata.json"] = (200, meta, "application/json")
            routes[f"/{directory}/current.png"] = (200, png, "image/png")
            routes[f"/{directory}/legend.png"] = (200, png, "image/png")
        routes["/cloud_cover_na/provenance.png"] = (200, png, "image/png")
        for sub in ("kml", "kml/live"):
            routes[f"/{sub}/{self.MEMBERS[3]}"] = (200, VALID_KML, "application/xml")
        if override:
            routes.update(override)
        return routes

    def test_valid_family_is_written_to_isolated_dir(self):
        self.server.routes = self._routes()
        out = self.root / "audit"
        written = live_sync_audit.sync_family(
            self.base, "cloud_cover_na", out, timeout=5)
        self.assertIn("cloud_cover_na/metadata.json", written)
        self.assertTrue((out / "cloud_cover_na" / "metadata.json").is_file())
        self.assertTrue((out / "kml" / self.MEMBERS[3]).is_file())
        self.assertEqual(list(out.rglob("*.sync-part")), [])

    def test_invalid_asset_writes_nothing_and_keeps_existing_bytes(self):
        routes = self._routes(
            {"/cloud_cover_na_basin/current.png": (200, b"", "image/png")})
        self.server.routes = routes
        out = self.root / "audit"
        sentinel = out / "cloud_cover_na" / "metadata.json"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b"known-good-sentinel")
        before = hashlib.sha256(sentinel.read_bytes()).hexdigest()
        with self.assertRaises(Exception):
            live_sync_audit.sync_family(
                self.base, "cloud_cover_na", out, timeout=5)
        self.assertEqual(hashlib.sha256(sentinel.read_bytes()).hexdigest(), before)
        self.assertEqual(sorted(p for p in out.rglob("*") if p.is_file()), [sentinel])
        self.assertEqual(list(out.rglob("*.sync-part")), [])

    def test_refuses_to_write_inside_repository(self):
        with self.assertRaises(SystemExit):
            live_sync_audit.ensure_isolated(REPO / "site" / "audit")
        with self.assertRaises(SystemExit):
            live_sync_audit.ensure_isolated(REPO)


class SiteIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = self.root / "site"
        self.site.mkdir()

    def _metadata(self, product="example"):
        return json.dumps({**META, "product": product}).encode()

    def _write_valid_site(self):
        png = make_png()
        (self.site / ".nojekyll").write_bytes(b"")
        (self.site / "index.html").write_text("<html>ok</html>")
        for directory in ("a", "a_basin"):
            (self.site / directory).mkdir()
            (self.site / directory / "metadata.json").write_bytes(self._metadata())
            (self.site / directory / "current.png").write_bytes(png)
            (self.site / directory / "legend.png").write_bytes(png)
        (self.site / "kml").mkdir()
        (self.site / "kml" / "x.kml").write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f'<GroundOverlay><Icon><href>{BASE}/a/current.png</href></Icon>'
            '</GroundOverlay><description><![CDATA['
            f'<img src="{BASE}/a/legend.png">]]></description></Document></kml>')

    def test_valid_fixture_passes(self):
        self._write_valid_site()
        failures = verify_site_integrity.check_site(
            self.site, BASE, repo_root=self.root)
        self.assertEqual(failures, [])

    def test_zero_byte_coverage_variant_blocks_validation(self):
        self._write_valid_site()
        (self.site / "a_basin" / "current.png").write_bytes(b"")
        failures = verify_site_integrity.check_site(
            self.site, BASE, repo_root=self.root)
        self.assertTrue(any(rel == "a_basin/current.png" and "zero-byte" in why
                            for rel, why in failures), failures)

    def test_one_invalid_asset_blocks_complete_deployment(self):
        self._write_valid_site()
        (self.site / "a_basin" / "current.png").write_bytes(b"not a png")
        self.assertNotEqual(
            verify_site_integrity.main(
                ["--site", str(self.site), "--base-url", BASE,
                 "--repo-root", str(self.root)]),
            0)

    def test_broken_kml_reference_is_reported(self):
        self._write_valid_site()
        (self.site / "kml" / "x.kml").write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f'<GroundOverlay><Icon><href>{BASE}/a/missing.png</href></Icon>'
            '</GroundOverlay></Document></kml>')
        failures = verify_site_integrity.check_site(
            self.site, BASE, repo_root=self.root)
        self.assertTrue(any("does not resolve" in why for _, why in failures),
                        failures)

    def test_zero_byte_unexpected_file_is_rejected(self):
        self._write_valid_site()
        (self.site / "stray.bin").write_bytes(b"")
        failures = verify_site_integrity.check_site(
            self.site, BASE, repo_root=self.root)
        self.assertIn(("stray.bin", "zero-byte file"), failures)

    def test_nojekyll_placeholder_is_allowed(self):
        self._write_valid_site()
        failures = verify_site_integrity.check_site(
            self.site, BASE, repo_root=self.root)
        self.assertFalse(any(rel == ".nojekyll" for rel, _ in failures))

    def test_missing_tracked_asset_fails(self):
        try:
            subprocess.run(["git", "init", "-q", str(self.root)],
                           check=True, capture_output=True)
            tracked = self.site / "a" / "current.png"
            tracked.parent.mkdir(parents=True, exist_ok=True)
            tracked.write_bytes(make_png())
            subprocess.run(["git", "-C", str(self.root), "add",
                            "site/a/current.png"], check=True)
            subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t",
                            "-c", "user.email=t@t", "commit", "-qm", "fixture"],
                           check=True)
            tracked.unlink()
            failures = verify_site_integrity.check_site(
                self.site, None, repo_root=self.root)
            self.assertTrue(any(rel == "site/a/current.png"
                                and "missing" in why for rel, why in failures),
                            failures)
        except (OSError, subprocess.CalledProcessError) as exc:
            self.skipTest(f"git unavailable: {exc}")


class WorkflowSafetyTests(unittest.TestCase):
    def read(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_no_destructive_live_sync_in_deploy_workflows(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            self.assertNotIn("sync-live-fast", self.read(name), name)

    def test_no_script_still_offers_destructive_sync(self):
        for path in sorted((REPO / "scripts").glob("*.py")):
            if path.name == Path(__file__).name:
                continue
            text = path.read_text()
            self.assertNotIn("--sync-live-fast", text, path.name)
            self.assertNotIn("sync_live_fast", text, path.name)

    def test_recovery_workflow_is_repository_only(self):
        text = self.read("deploy_pages_only.yml")
        for forbidden in ("publish_guard", "sync-live-fast",
                          "download-artifact", "git commit", "git push",
                          "live_sync_audit"):
            self.assertNotIn(forbidden, text, forbidden)
        self.assertIn("verify_site_integrity.py", text)
        self.assertIn("deploy-pages", text)

    def test_main_commit_and_push_follow_integrity_gate(self):
        text = self.read("update_environment.yml")
        gate = text.index("Verify complete site integrity")
        self.assertLess(gate, text.index("git add site"))
        self.assertLess(gate, text.index("git push origin"))

    def test_every_publishing_workflow_uses_shared_lock(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            self.assertIn("group: pages-publish", self.read(name), name)

    def test_fast_lane_validates_before_upload(self):
        text = self.read("update_fast_live.yml")
        self.assertEqual(text.count("Verify complete site integrity"), 2)
        self.assertLess(text.index("Verify complete site integrity"),
                        text.index("upload-pages-artifact"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
