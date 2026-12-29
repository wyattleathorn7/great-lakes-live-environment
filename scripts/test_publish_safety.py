#!/usr/bin/env python3
"""Regression tests for the Pages publishing safety fixes.

Runs against the real production modules (publish_guard, remote_content,
live_sync_audit, verify_site_integrity) using a local fake HTTP server and
temporary directories.  The real Pages site is never contacted or modified.

Run: python scripts/test_publish_safety.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import re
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

import artifact_identity  # noqa: E402
import deployment_state  # noqa: E402
import gradient_retention  # noqa: E402
import deployment_state_ref  # noqa: E402
import live_sync_audit  # noqa: E402
import publish_guard  # noqa: E402
import forward_dispatch  # noqa: E402
import dispatch_deployment  # noqa: E402
from geospatial_utils import product_freshness_problem  # noqa: E402
import persist_fast_outputs  # noqa: E402
import publish_ledger  # noqa: E402
import sync_pages_recovery  # noqa: E402
import remote_content  # noqa: E402
import verify_live_site  # noqa: E402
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
# Persist-lane fixture: the live KML must carry the same token as the
# coverage metadata (META["source_version"]).
TOKENIZED_KML = (b'<?xml version="1.0" encoding="utf-8"?>'
                 b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                 b'<name>Example</name><GroundOverlay><name>Global Coverage</name>'
                 b'<Icon><href>https://example.invalid/precipitation_na/current.png?v=v1</href></Icon>'
                 b'</GroundOverlay></Document></kml>')


def make_png(color=(20, 120, 200, 180), size=(8, 8)):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, "PNG")
    return buffer.getvalue()


class _Handler(BaseHTTPRequestHandler):
    def _route(self):
        path = self.path.split("?", 1)[0]
        self.server.hits[path] = self.server.hits.get(path, 0) + 1
        route = self.server.routes.get(path, (404, b"", "text/plain"))
        if isinstance(route, list):
            route = route.pop(0) if len(route) > 1 else route[0]
        return route

    def do_GET(self):
        status, body, ctype = self._route()
        path = self.path.split("?", 1)[0]
        if self.headers.get("Range") and path in self.server.ranges:
            mode = self.server.ranges[path]
            if mode == "ok":
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-0/{len(body)}")
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(body[:1] or b"X")
                return
            if mode == "unsat":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(body)}")
                self.end_headers()
                return
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "2")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_DELETE(self):
        self._route()
        self.server.deleted.append(self.path)
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.server.post_bodies.append(self.rfile.read(length).decode())
        status, body, ctype = self._route()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_PATCH(self):
        length = int(self.headers.get("Content-Length", 0))
        self.server.patch_bodies.append(self.rfile.read(length).decode())
        status, body, ctype = self._route()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "2")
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
        cls.server.deleted = []
        cls.server.hits = {}
        cls.server.ranges = {}
        cls.server.patch_bodies = []
        cls.server.post_bodies = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.routes = {}
        self.server.hits = {}
        self.server.ranges = {}
        self.server.patch_bodies = []
        self.server.post_bodies = []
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
    MEMBERS = ("cloud_cover_na_basin",
               "cloud_cover_na_global", "North_America_Live_Cloud_Cover.kml")

    def _routes(self, override=None):
        routes = {}
        png = make_png()
        meta = json.dumps(META).encode()
        for directory in ("cloud_cover_na",) + self.MEMBERS[:2]:
            routes[f"/{directory}/metadata.json"] = (200, meta, "application/json")
            routes[f"/{directory}/current.png"] = (200, png, "image/png")
            routes[f"/{directory}/legend.png"] = (200, png, "image/png")
        routes["/cloud_cover_na/provenance.png"] = (200, png, "image/png")
        for sub in ("kml", "kml/live"):
            routes[f"/{sub}/{self.MEMBERS[2]}"] = (200, VALID_KML, "application/xml")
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
        self.assertTrue((out / "kml" / self.MEMBERS[2]).is_file())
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
        raster = make_png(size=(1800, 1175))
        (self.site / ".nojekyll").write_bytes(b"")
        (self.site / "index.html").write_text("<html>ok</html>")
        for directory in ("a", "a_basin"):
            (self.site / directory).mkdir()
            (self.site / directory / "metadata.json").write_bytes(self._metadata())
            (self.site / directory / "current.png").write_bytes(raster)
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


class Stage4CorrectionTests(_ServerTestCase):
    """The four integrity-gate defects found in Stage 4."""

    def _site(self, legend_size=None):
        site = self.root / "site"
        (site / "a").mkdir(parents=True)
        (site / ".nojekyll").write_bytes(b"")
        meta = dict(META)
        if legend_size is not None:
            meta["legend_size"] = list(legend_size)
        (site / "a" / "metadata.json").write_text(json.dumps(meta))
        (site / "a" / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (site / "a" / "legend.png").write_bytes(make_png())
        (site / "kml").mkdir()
        (site / "kml" / "x.kml").write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f'<GroundOverlay><Icon><href>{BASE}/a/current.png</href></Icon>'
            '</GroundOverlay></Document></kml>')
        return site

    def test_symlinked_file_outside_is_rejected(self):
        site = self._site()
        outside = self.root / "outside.png"
        outside.write_bytes(make_png())
        os.symlink(outside, site / "a" / "linked.png")
        failures = verify_site_integrity.check_site(site, BASE, self.root)
        self.assertTrue(any(rel == "a/linked.png" and "symlink" in why
                            for rel, why in failures), failures)

    def test_symlinked_directory_outside_is_rejected(self):
        site = self._site()
        outside_dir = self.root / "outside-dir"
        outside_dir.mkdir()
        (outside_dir / "secret.png").write_bytes(make_png())
        os.symlink(outside_dir, site / "external")
        failures = verify_site_integrity.check_site(site, BASE, self.root)
        self.assertTrue(any(rel == "external" and "symlink" in why
                            for rel, why in failures), failures)

    def test_symlink_loop_terminates_and_is_rejected(self):
        site = self._site()
        os.symlink("loop-b", site / "loop-a")
        os.symlink("loop-a", site / "loop-b")
        failures = verify_site_integrity.check_site(site, BASE, self.root)
        reported = {rel for rel, _ in failures}
        self.assertIn("loop-a", reported)
        self.assertIn("loop-b", reported)

    def test_symlink_inside_site_is_rejected_by_policy(self):
        site = self._site()
        os.symlink(site / "a" / "current.png", site / "a" / "alias.png")
        failures = verify_site_integrity.check_site(site, BASE, self.root)
        self.assertTrue(any(rel == "a/alias.png" and "symlink" in why
                            for rel, why in failures), failures)

    def test_reference_traversal_cannot_use_outside_file(self):
        site = self._site()
        outside = self.root / "outside.png"
        outside.write_bytes(make_png())
        (site / "kml" / "x.kml").write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f'<GroundOverlay><Icon><href>{BASE}/../outside.png</href></Icon>'
            '</GroundOverlay></Document></kml>')
        failures = verify_site_integrity.check_site(site, BASE, self.root)
        self.assertTrue(any("escapes deployment root" in why
                            for _, why in failures), failures)

    def test_encoded_space_query_and_fragment_resolve(self):
        site = self._site()
        spaced = site / "a dir"
        spaced.mkdir()
        target = spaced / "current.png"
        target.write_bytes(make_png())
        resolved = verify_site_integrity._resolve_reference(
            f"{BASE}/a%20dir/current.png?v=1#frag", site / "kml" / "x.kml",
            site, BASE)
        self.assertEqual(resolved, target.resolve())

    def test_encoded_separator_resolves(self):
        site = self._site()
        resolved = verify_site_integrity._resolve_reference(
            f"{BASE}/a%2Fcurrent.png", site / "kml" / "x.kml", site, BASE)
        self.assertEqual(resolved, (site / "a" / "current.png").resolve())

    def test_encoded_traversal_is_rejected(self):
        site = self._site()
        with self.assertRaises(verify_site_integrity.ReferenceError):
            verify_site_integrity._resolve_reference(
                f"{BASE}/%2e%2e/outside.png", site / "kml" / "x.kml", site, BASE)

    def test_malformed_escape_is_rejected(self):
        site = self._site()
        with self.assertRaises(verify_site_integrity.ReferenceError):
            verify_site_integrity._resolve_reference(
                f"{BASE}/a/%zz.png", site / "kml" / "x.kml", site, BASE)

    def test_external_domain_is_not_resolved(self):
        site = self._site()
        self.assertIsNone(verify_site_integrity._resolve_reference(
            "https://example.com/x.png", site / "kml" / "x.kml", site, BASE))
        self.assertIsNone(verify_site_integrity._resolve_reference(
            "https://example.github.io/other-repo/x.png",
            site / "kml" / "x.kml", site, BASE))

    def test_relative_reference_resolves(self):
        site = self._site()
        self.assertEqual(
            verify_site_integrity._resolve_reference(
                "../a/current.png", site / "kml" / "x.kml", site, BASE),
            (site / "a" / "current.png").resolve())


class RequiredAssetContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = self.root / "site"

    def _dir(self, name="a", current=True, legend=True, meta=True,
             legend_size=(8, 8), legend_px=None, raster=(1800, 1175)):
        directory = self.site / name
        directory.mkdir(parents=True)
        metadata = dict(META)
        if legend_size is not None:
            metadata["legend_size"] = list(legend_size)
        if meta:
            (directory / "metadata.json").write_text(json.dumps(metadata))
        if current:
            (directory / "current.png").write_bytes(make_png(size=raster))
        if legend:
            (directory / "legend.png").write_bytes(make_png(size=legend_px or legend_size or (8, 8)))

    def test_missing_current_fails(self):
        self._dir(current=False)
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any(rel == "a/current.png" and "missing" in why
                            for rel, why in failures), failures)

    def test_missing_metadata_fails(self):
        self._dir(meta=False)
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any(rel == "a/metadata.json" and "missing" in why
                            for rel, why in failures), failures)

    def test_missing_declared_legend_fails(self):
        self._dir(legend=False)
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any(rel == "a/legend.png" and "legend required" in why
                            for rel, why in failures), failures)

    def test_legend_size_mismatch_fails(self):
        self._dir(legend=True, legend_size=(8, 8), legend_px=(99, 99))
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any("legend size" in why for _, why in failures), failures)

    def test_tiny_valid_png_fails_minimum(self):
        self._dir(raster=(1, 1))
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any("smaller than minimum" in why for _, why in failures),
                        failures)

    def test_variant_only_current_fails(self):
        variant = self.site / "a_basin"
        variant.mkdir(parents=True)
        (variant / "current.png").write_bytes(make_png(size=(1800, 1175)))
        failures = verify_site_integrity.check_site(self.site, None, self.root)
        self.assertTrue(any(rel == "a_basin/metadata.json"
                            for rel, _ in failures), failures)

    def test_valid_fixture_with_optional_provenance_passes(self):
        self._dir()
        (self.site / "a" / "provenance.png").write_bytes(make_png())
        self.assertEqual(
            verify_site_integrity.check_site(self.site, None, self.root), [])

    def test_legend_optional_without_legend_size(self):
        self._dir(legend=False, legend_size=None)
        self.assertEqual(
            verify_site_integrity.check_site(self.site, None, self.root), [])

    def test_real_site_tree_passes(self):
        base = "https://wyattleathorn7.github.io/great-lakes-live-environment"
        self.assertEqual(
            verify_site_integrity.check_site(REPO / "site", base, REPO), [])


class PublishLedgerTests(_ServerTestCase):
    PRODUCT = "cloud_cover_na"

    def setUp(self):
        super().setUp()
        self.site = self.root / "site"
        self.ledger = self.root / "ledger.json"

    def _product(self, version="v1", proc="2026-12-13 07:00 PM EST"):
        directory = self.site / self.PRODUCT
        directory.mkdir(parents=True, exist_ok=True)
        meta = dict(META, product=self.PRODUCT, source_version=version,
                    processing_time_utc=proc)
        (directory / "metadata.json").write_text(json.dumps(meta))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())
        return directory

    def _seed_ledger(self):
        candidate = publish_ledger.capture(self.site)
        publish_ledger.write_atomic(
            self.ledger, publish_ledger.merge(
                {"schema": 1, "updated_utc": None, "products": {}}, candidate))

    def _guard(self, extra=()):
        old = sys.argv
        sys.argv = ["publish_guard.py", "--base", self.base, "--site",
                    str(self.site), "--product", self.PRODUCT,
                    "--ledger", str(self.ledger), *extra]
        try:
            return publish_guard.main()
        finally:
            sys.argv = old

    def _serve(self, body, status=200):
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            status, body, "application/json")

    def test_healthy_live_passes(self):
        self._product(); self._seed_ledger()
        self._serve(json.dumps(dict(META, source_version="v1")).encode())
        self.assertEqual(self._guard(), 0)

    def test_empty_live_does_not_deadlock(self):
        self._product(); self._seed_ledger()
        self._serve(b"")
        self.assertEqual(self._guard(), 0)

    def test_malformed_live_does_not_deadlock(self):
        self._product(); self._seed_ledger()
        self._serve(b'{"product":')
        self.assertEqual(self._guard(), 0)

    def test_503_does_not_deadlock(self):
        self._product(); self._seed_ledger()
        self._serve(b"", status=503)
        original = publish_guard.time.sleep
        publish_guard.time.sleep = lambda _s: None
        try:
            self.assertEqual(self._guard(), 0)
        finally:
            publish_guard.time.sleep = original

    def test_stale_but_valid_live_passes(self):
        self._product(); self._seed_ledger()
        self._serve(json.dumps(dict(
            META, source_version="v0",
            observation_time_utc="2026-12-13 00:00 UTC")).encode())
        self.assertEqual(self._guard(), 0)

    def test_newer_valid_live_blocks(self):
        self._product(); self._seed_ledger()
        self._serve(json.dumps(dict(
            META, source_version="v9",
            observation_time_utc="2026-12-20 00:00 UTC")).encode())
        self.assertEqual(self._guard(), 1)

    def test_candidate_older_than_ledger_blocks_even_with_empty_live(self):
        self._product(version="v2", proc="2026-12-13 09:00 PM EST")
        self._seed_ledger()
        self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        self._serve(b"")
        self.assertEqual(self._guard(), 1)

    def test_candidate_newer_than_ledger_passes(self):
        self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        self._seed_ledger()
        self._product(version="v2", proc="2026-12-13 09:00 PM EST")
        self._serve(b"")
        self.assertEqual(self._guard(), 0)

    def test_missing_candidate_metadata_blocks(self):
        self._product(); self._seed_ledger()
        (self.site / self.PRODUCT / "metadata.json").unlink()
        self._serve(b"")
        self.assertEqual(self._guard(), 1)

    def test_recovery_then_normal_publish(self):
        self._product(); self._seed_ledger()
        before = self.ledger.read_bytes()
        # repository-only recovery deploys the site; the ledger is unchanged
        self.assertEqual(
            verify_site_integrity.check_site(self.site, None, self.root), [])
        self._serve(json.dumps(dict(META, source_version="v1")).encode())
        self.assertEqual(self._guard(), 0)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_repeated_ledger_updates_are_stable(self):
        self._product()
        self.assertEqual(publish_ledger.main(
            ["--site", str(self.site), "--ledger", str(self.ledger)]), 0)
        first = publish_ledger.load(self.ledger)
        self.assertEqual(publish_ledger.main(
            ["--site", str(self.site), "--ledger", str(self.ledger)]), 0)
        self.assertEqual(first["products"], publish_ledger.load(self.ledger)["products"])

    def test_interrupted_ledger_write_preserves_old_file(self):
        self._product(); self._seed_ledger()
        before = self.ledger.read_bytes()
        original = publish_ledger.os.replace
        publish_ledger.os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("boom"))
        try:
            with self.assertRaises(OSError):
                publish_ledger.write_atomic(self.ledger, {"schema": 1, "products": {}})
        finally:
            publish_ledger.os.replace = original
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertEqual(list(self.root.glob("*.tmp-part")), [])

    def test_ledger_cli_blocks_regression_and_does_not_write(self):
        self._product(version="v2", proc="2026-12-13 09:00 PM EST")
        self._seed_ledger()
        before = self.ledger.read_bytes()
        self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        self.assertEqual(publish_ledger.main(
            ["--site", str(self.site), "--ledger", str(self.ledger)]), 1)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_all_products_mode_checks_non_fast_entry(self):
        self._product()
        other = self.site / "water_temperature"
        other.mkdir()
        meta = dict(META, product="water_temperature",
                    source_version="v2",
                    processing_time_utc="2026-12-13 09:00 PM EST")
        (other / "metadata.json").write_text(json.dumps(meta))
        (other / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (other / "legend.png").write_bytes(make_png())
        self._seed_ledger()
        meta["source_version"] = "v1"
        meta["processing_time_utc"] = "2026-12-13 07:00 PM EST"
        (other / "metadata.json").write_text(json.dumps(meta))
        self._serve(b"")
        old = sys.argv
        sys.argv = ["publish_guard.py", "--base", self.base, "--site",
                    str(self.site), "--ledger", str(self.ledger),
                    "--all-products"]
        try:
            self.assertEqual(publish_guard.main(), 1)
        finally:
            sys.argv = old


    def _carry_guard(self):
        old = sys.argv
        sys.argv = ["publish_guard.py", "--base", self.base, "--site",
                    str(self.site), "--product", self.PRODUCT,
                    "--ledger", str(self.ledger),
                    "--carry-forward-fast-live"]
        try:
            return publish_guard.main()
        finally:
            sys.argv = old

    def _serve_live_layer(self, version, obs, png=None):
        live_meta = dict(META, product=self.PRODUCT, source_version=version,
                         observation_time_utc=obs,
                         processing_time_utc="2026-12-13 09:00 PM EST")
        self._serve(json.dumps(live_meta).encode())
        self.server.routes[f"/{self.PRODUCT}/current.png"] = (
            200, png if png is not None else make_png(size=(1800, 1175)),
            "image/png")
        self.server.routes[f"/{self.PRODUCT}/legend.png"] = (
            200, make_png(), "image/png")
        self.server.routes[f"/{self.PRODUCT}/provenance.png"] = (
            200, make_png(), "image/png")
        kml = TOKENIZED_KML.replace(b"?v=v1", ("?v=" + version).encode())
        for rel in ("kml/North_America_Live_Cloud_Cover.kml",
                    "kml/live/North_America_Live_Cloud_Cover.kml"):
            self.server.routes["/" + rel] = (
                200, kml, "application/xml")

    def test_carry_forward_replaces_older_fast_candidate(self):
        directory = self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        meta = json.loads((directory / "metadata.json").read_text())
        meta["observation_time_utc"] = "2026-12-13 00:00 UTC"
        (directory / "metadata.json").write_text(json.dumps(meta))
        self._seed_ledger()
        self._serve_live_layer("v9", "2026-12-13 04:00 UTC")
        self.assertEqual(self._carry_guard(), 0)
        replaced = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(replaced["source_version"], "v9")

    def test_carry_forward_rolls_back_on_interrupted_write(self):
        directory = self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        meta = json.loads((directory / "metadata.json").read_text())
        meta["observation_time_utc"] = "2026-12-13 00:00 UTC"
        (directory / "metadata.json").write_text(json.dumps(meta))
        before_meta = (directory / "metadata.json").read_bytes()
        before_png = (directory / "current.png").read_bytes()
        self._seed_ledger()
        self._serve_live_layer("v9", "2026-12-13 04:00 UTC")
        original_write = publish_guard._write_atomic
        calls = {"n": 0}

        def failing_write(path, data):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
            return original_write(path, data)

        publish_guard._write_atomic = failing_write
        try:
            rc = self._carry_guard()
        finally:
            publish_guard._write_atomic = original_write
        self.assertEqual(rc, 1)
        self.assertEqual((directory / "metadata.json").read_bytes(),
                         before_meta)
        self.assertEqual((directory / "current.png").read_bytes(),
                         before_png)

    def test_carry_forward_moves_kml_tokens_with_metadata(self):
        directory = self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        meta = json.loads((directory / "metadata.json").read_text())
        meta["observation_time_utc"] = "2026-12-13 00:00 UTC"
        (directory / "metadata.json").write_text(json.dumps(meta))
        kml = TOKENIZED_KML.replace(
            b"precipitation_na", b"cloud_cover_na")
        for rel in ("kml/North_America_Live_Cloud_Cover.kml",
                    "kml/live/North_America_Live_Cloud_Cover.kml"):
            target = self.site / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(kml)
        self._seed_ledger()
        self._serve_live_layer("v9", "2026-12-13 04:00 UTC")
        self.assertEqual(self._carry_guard(), 0)
        for rel in ("kml/North_America_Live_Cloud_Cover.kml",
                    "kml/live/North_America_Live_Cloud_Cover.kml"):
            self.assertIn(b"?v=v9", (self.site / rel).read_bytes())

    def test_carry_forward_aborts_on_invalid_live_png(self):
        directory = self._product(version="v1", proc="2026-12-13 07:00 PM EST")
        meta = json.loads((directory / "metadata.json").read_text())
        meta["observation_time_utc"] = "2026-12-13 00:00 UTC"
        (directory / "metadata.json").write_text(json.dumps(meta))
        self._seed_ledger()
        self._serve_live_layer("v9", "2026-12-13 04:00 UTC", png=b"not-a-png")
        self.assertEqual(self._carry_guard(), 1)
        unchanged = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(unchanged["source_version"], "v1")


class DeploymentLineageTests(_ServerTestCase):
    """A -> B -> C deployment lineage enforced by the deployment-state protocol.

    A is the accepted repository ledger entry, B is a newer fast artifact that
    deployed successfully *without* updating the repository ledger, and C is
    an artifact newer than A but older than B (queued behind B).
    """

    PRODUCT = "cloud_cover_na"

    A = {"version": "vA", "proc": "2026-12-13 07:00 PM EST",
         "obs": "2026-12-14 00:00 UTC"}
    B = {"version": "vB", "proc": "2026-12-13 08:00 PM EST",
         "obs": "2026-12-14 01:00 UTC"}
    C = {"version": "vC", "proc": "2026-12-13 07:30 PM EST",
         "obs": "2026-12-14 00:30 UTC"}

    def setUp(self):
        super().setUp()
        self.site = self.root / "site"
        self.ledger = self.root / "ledger.json"
        self.state = self.root / "deployment_state.json"

    def _meta(self, version, proc, obs):
        return dict(META, product=self.PRODUCT, source_version=version,
                    processing_time_utc=proc, observation_time_utc=obs)

    def _write_candidate(self, meta):
        directory = self.site / self.PRODUCT
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metadata.json").write_text(json.dumps(meta))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())

    def _seed_ledger(self):
        candidate = publish_ledger.capture(self.site)
        publish_ledger.write_atomic(
            self.ledger, publish_ledger.merge(
                {"schema": 1, "updated_utc": None, "products": {}}, candidate))

    def _guard(self):
        old = sys.argv
        sys.argv = ["publish_guard.py", "--base", self.base, "--site",
                    str(self.site), "--product", self.PRODUCT,
                    "--ledger", str(self.ledger)]
        try:
            return publish_guard.main()
        finally:
            sys.argv = old

    def _state_check(self):
        return deployment_state.check(
            deployment_state.load(self.state),
            publish_ledger.capture(self.site),
            publish_ledger.load(self.ledger))

    def _deploy(self, meta, run_id):
        """Model one successful deployment: intent -> Pages -> success state."""
        self._write_candidate(meta)
        payload, payload_sha = deployment_state.payload_manifest(self.site)
        state = deployment_state.begin(
            deployment_state.load(self.state),
            publish_ledger.capture(self.site), run_id=run_id,
            commit=f"commit-{run_id}", job="test",
            ledger=publish_ledger.load(self.ledger),
            payload=payload, payload_sha=payload_sha)
        deployment_state.write_atomic(self.state, state)
        state = deployment_state.finish(
            deployment_state.load(self.state), status="success", run_id=run_id)
        deployment_state.write_atomic(self.state, state)

    def _serve(self, meta):
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            200, json.dumps(meta).encode(), "application/json")

    def _serve_empty(self):
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            200, b"", "application/json")

    def _workflow(self, live="empty", status=None):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._deploy(self._meta(**self.A), "100")
        self._deploy(self._meta(**self.B), "101")
        self._write_candidate(self._meta(**self.C))
        if status is not None:
            self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
                status, b"", "text/plain")
        elif live == "empty":
            self._serve_empty()
        elif live == "malformed":
            self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
                200, b'{"product":', "application/json")
        else:
            self._serve(self._meta(**live))
        return self._guard(), self._state_check()

    def test_ledger_does_not_advance_after_successful_fast_deployment(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        before = self.ledger.read_bytes()
        self._deploy(self._meta(**self.B), "200")
        self.assertEqual(self.ledger.read_bytes(), before)
        deployed = deployment_state.load(self.state)["deployed"]
        self.assertEqual(deployed[self.PRODUCT]["source_version"], "vB")

    def test_C_cannot_replace_B_when_live_unreadable(self):
        guard, problems = self._workflow(live="empty")
        self.assertEqual(guard, 0)   # the guard alone cannot see B
        self.assertTrue(problems, problems)

    def test_C_cannot_replace_B_when_live_returns_503(self):
        original = publish_guard.time.sleep
        publish_guard.time.sleep = lambda _s: None
        try:
            guard, problems = self._workflow(status=503)
        finally:
            publish_guard.time.sleep = original
        self.assertEqual(guard, 0)
        self.assertTrue(problems, problems)

    def test_C_cannot_replace_B_when_live_malformed(self):
        guard, problems = self._workflow(live="malformed")
        self.assertEqual(guard, 0)
        self.assertTrue(problems, problems)

    def test_C_cannot_replace_B_when_live_only_slightly_newer(self):
        guard, problems = self._workflow(
            live=dict(self.B, obs="2026-12-14 00:35 UTC"))
        self.assertEqual(guard, 0)
        self.assertTrue(problems, problems)

    def test_C_is_blocked_when_live_substantially_newer(self):
        guard, problems = self._workflow(live=self.B)
        self.assertEqual(guard, 1)
        self.assertTrue(problems, problems)

    def test_guard_alone_accepts_C_which_is_why_state_is_required(self):
        guard, _ = self._workflow(live="empty")
        self.assertEqual(guard, 0)

    def test_recovery_deployment_reconciles_live_and_allows_publish(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._deploy(self._meta(**self.A), "300")
        self._serve(self._meta(**self.A))
        self.assertEqual(self._guard(), 0)
        self.assertEqual(self._state_check(), [])

    def test_failed_deployment_leaves_deployed_state_unchanged(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._deploy(self._meta(**self.A), "400")
        self._write_candidate(self._meta(**self.B))
        payload, payload_sha = deployment_state.payload_manifest(self.site)
        state = deployment_state.begin(
            deployment_state.load(self.state),
            publish_ledger.capture(self.site), run_id="401",
            commit="commit-401", job="test",
            ledger=publish_ledger.load(self.ledger),
            payload=payload, payload_sha=payload_sha)
        deployment_state.write_atomic(self.state, state)
        state = deployment_state.finish(
            deployment_state.load(self.state), status="failed", run_id="401")
        deployment_state.write_atomic(self.state, state)
        self.assertEqual(
            deployment_state.load(self.state)["deployed"][self.PRODUCT]
            ["source_version"], "vA")
        self.assertIsNone(deployment_state.load(self.state)["pending"])

    def test_retry_is_deterministic(self):
        _, first = self._workflow(live="empty")
        self._write_candidate(self._meta(**self.C))
        self._serve_empty()
        _, second = self._guard(), self._state_check()
        self.assertEqual(bool(first), bool(second))

    def test_removed_product_directory_is_detected(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._deploy(self._meta(**self.A), "500")
        (self.site / self.PRODUCT / "metadata.json").unlink()
        self._serve_empty()
        self.assertEqual(self._guard(), 1)
        self.assertTrue(self._state_check())

    def test_new_product_directory_is_allowed(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._deploy(self._meta(**self.A), "600")
        meta = self._meta(**self.B)
        meta["product"] = "brand_new_layer"
        new_dir = self.site / "brand_new_layer"
        new_dir.mkdir()
        (new_dir / "metadata.json").write_text(json.dumps(meta))
        (new_dir / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (new_dir / "legend.png").write_bytes(make_png())
        self._serve_empty()
        self.assertEqual(self._state_check(), [])

class DeploymentStateProtocolTests(unittest.TestCase):
    PRODUCT = "cloud_cover_na"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = self.root / "site"
        self.ledger = self.root / "ledger.json"
        self.state = self.root / "deployment_state.json"

    def _meta(self, version="v1", proc="2026-12-13 07:00 PM EST",
              obs="2026-12-14 00:00 UTC"):
        return dict(META, product=self.PRODUCT, source_version=version,
                    processing_time_utc=proc, observation_time_utc=obs)

    def _write(self, meta):
        directory = self.site / self.PRODUCT
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metadata.json").write_text(json.dumps(meta))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())

    def _candidate(self, meta):
        self._write(meta)
        return publish_ledger.capture(self.site)

    def _ledger(self):
        return publish_ledger.load(self.ledger)

    def _begin(self, meta, run="1", allow_rollback=False, reason=None,
               operator=None):
        candidate = self._candidate(meta)
        payload, payload_sha = deployment_state.payload_manifest(self.site)
        return deployment_state.begin(
            deployment_state.load(self.state), candidate,
            run_id=run, commit=f"commit-{run}", job="test",
            ledger=self._ledger(), allow_rollback=allow_rollback,
            reason=reason, operator=operator,
            payload=payload, payload_sha=payload_sha)

    def _deploy(self, meta, run="1"):
        deployment_state.write_atomic(self.state, self._begin(meta, run))
        deployment_state.write_atomic(
            self.state, deployment_state.finish(
                deployment_state.load(self.state), status="success",
                run_id=run))

    def test_revision_advances_monotonically(self):
        state = self._begin(self._meta())
        self.assertEqual(state["revision"], 1)
        state = deployment_state.finish(state, status="success", run_id="1")
        self.assertEqual(state["revision"], 2)
        self.assertEqual(state["deployed"][self.PRODUCT]["source_version"], "v1")

    def test_retired_product_may_disappear_without_lowering_high_water(self):
        self._deploy(self._meta(), "1")
        before = deployment_state.load(self.state)
        retired = deployment_state.retire(
            before, product=self.PRODUCT, reason="product discontinued",
            operator="operator")
        self.assertEqual(retired["revision"], before["revision"] + 1)
        self.assertEqual(retired["deployed"][self.PRODUCT],
                         before["deployed"][self.PRODUCT])
        self.assertEqual(retired["high_water"][self.PRODUCT],
                         before["high_water"][self.PRODUCT])
        self.assertEqual(retired["last_deployment"],
                         before["last_deployment"])
        self.assertIsNone(retired["pending"])
        self.assertEqual(
            retired["retired"][self.PRODUCT]["high_water"],
            before["high_water"][self.PRODUCT])
        # A candidate without the retired product is no longer "missing".
        self.assertEqual(deployment_state.check(retired, {}), [])
        # Reappearing stale content is still checked against high-water.
        stale = dict(before["high_water"][self.PRODUCT],
                     source_version="v0", processing_epoch=1)
        self.assertTrue(
            deployment_state.check(retired, {self.PRODUCT: stale}))

    def test_retire_requires_operator_reason_and_absent_pending(self):
        self._deploy(self._meta(), "1")
        state = deployment_state.load(self.state)
        for kwargs in ({"reason": "", "operator": "op"},
                       {"reason": "done", "operator": ""}):
            with self.assertRaises(ValueError):
                deployment_state.retire(state, product=self.PRODUCT, **kwargs)
        with self.assertRaises(ValueError):
            deployment_state.retire(
                deployment_state.empty_state(), product=self.PRODUCT,
                reason="done", operator="op")
        pending = self._begin(self._meta(version="v2",
                                        proc="2026-12-13 08:00 PM EST"), "2")
        with self.assertRaises(ValueError):
            deployment_state.retire(pending, product=self.PRODUCT,
                                    reason="done", operator="op")
        once = deployment_state.retire(state, product=self.PRODUCT,
                                       reason="done", operator="op")
        twice = deployment_state.retire(once, product=self.PRODUCT,
                                        reason="done", operator="op")
        self.assertEqual(once, twice)

    def test_pending_blocks_different_candidate(self):
        deployment_state.write_atomic(self.state, self._begin(self._meta(), "1"))
        with self.assertRaises(ValueError) as ctx:
            self._begin(self._meta(version="v2", proc="2026-12-13 08:00 PM EST"), "2")
        self.assertIn("pending", str(ctx.exception))

    def test_same_manifest_retry_is_allowed(self):
        deployment_state.write_atomic(self.state, self._begin(self._meta(), "1"))
        retry = self._begin(self._meta(), "2")
        self.assertEqual(retry["pending"]["run_id"], "2")

    def test_finish_requires_matching_run(self):
        deployment_state.write_atomic(self.state, self._begin(self._meta(), "1"))
        with self.assertRaises(ValueError):
            deployment_state.finish(
                deployment_state.load(self.state), status="success", run_id="2")

    def test_failed_deployment_does_not_advance_state(self):
        self._deploy(self._meta(), "1")
        state = self._begin(self._meta(
            version="v2", proc="2026-12-13 08:00 PM EST"), "2")
        state = deployment_state.finish(state, status="failed", run_id="2")
        self.assertEqual(state["deployed"][self.PRODUCT]["source_version"], "v1")
        self.assertIsNone(state["pending"])
        self.assertEqual(state["last_deployment"]["status"], "failed")

    def test_ambiguous_outcome_keeps_pending_and_blocks(self):
        deployment_state.write_atomic(self.state, self._begin(self._meta(), "1"))
        state = deployment_state.finish(
            deployment_state.load(self.state), status="ambiguous", run_id="1",
            note="runner died during deploy")
        deployment_state.write_atomic(self.state, state)
        self.assertEqual(deployment_state.load(self.state)["pending"]["state"],
                         "ambiguous")
        problems = deployment_state.check(
            deployment_state.load(self.state),
            self._candidate(self._meta(version="v2",
                                       proc="2026-12-13 08:00 PM EST")))
        self.assertTrue(problems)

    def test_reconcile_deployed_requires_matching_manifest(self):
        state = self._attach(self._begin(self._meta(), "1"))
        deployment_state.write_atomic(self.state, state)
        pending = state["pending"]["manifest_sha256"]
        wrong = deployment_state.manifest(self._candidate(
            self._meta(version="v2", proc="2026-12-13 08:00 PM EST")))
        pending_rec = state["pending"]
        common = dict(run_id="1", revision=pending_rec["revision"],
                      commit=pending_rec["commit"], job=pending_rec["job"])
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                deployment_state.load(self.state), decision="deployed",
                manifest_sha=wrong, deployment_id="d1",
                evidence_url="https://example/1", operator="op",
                note="checked", **common)
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                deployment_state.load(self.state), decision="deployed",
                manifest_sha=pending, operator="op", note="no evidence",
                **common)
        reconciled = deployment_state.reconcile(
            deployment_state.load(self.state), decision="deployed",
            manifest_sha=pending, deployment_id="d1",
            evidence_url="https://example/1", operator="op",
            artifact_id=123, artifact_digest=self.ARTIFACT["digest"],
            note="deployment record 123 success", **common)
        self.assertEqual(reconciled["deployed"][self.PRODUCT]
                         ["source_version"], "v1")
        self.assertIsNone(reconciled["pending"])

    def test_reconcile_not_deployed_clears_without_advancing(self):
        deployment_state.write_atomic(self.state, self._begin(self._meta(), "1"))
        pending = deployment_state.load(self.state)["pending"]
        state = deployment_state.reconcile(
            deployment_state.load(self.state), decision="not-deployed",
            run_id="1", revision=pending["revision"],
            commit=pending["commit"], job=pending["job"],
            manifest_sha=None, operator="op", note="deploy failed")
        self.assertEqual(state["deployed"], {})
        self.assertIsNone(state["pending"])

    def test_rollback_requires_reason_and_operator(self):
        self._deploy(self._meta(version="v2",
                                proc="2026-12-13 08:00 PM EST"), "1")
        with self.assertRaises(ValueError):
            self._begin(self._meta(), "2", allow_rollback=True)
        state = self._begin(self._meta(), "2", allow_rollback=True,
                            reason="recover known-good", operator="op")
        state = deployment_state.finish(state, status="success", run_id="2")
        self.assertEqual(state["deployed"][self.PRODUCT]["source_version"], "v1")
        self.assertEqual(state["last_deployment"]["rollback"]["operator"], "op")

    def test_missing_deployed_product_blocks(self):
        self._deploy(self._meta(), "1")
        (self.site / self.PRODUCT / "metadata.json").unlink()
        problems = deployment_state.check(
            deployment_state.load(self.state),
            publish_ledger.capture(self.site))
        self.assertTrue(any("missing from candidate" in p for p in problems))

    def test_new_product_directory_is_allowed(self):
        self._deploy(self._meta(), "1")
        meta = self._meta(version="v2", proc="2026-12-13 08:00 PM EST")
        meta["product"] = "brand_new_layer"
        directory = self.site / "brand_new_layer"
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps(meta))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())
        self.assertEqual(
            deployment_state.check(deployment_state.load(self.state),
                                   publish_ledger.capture(self.site)), [])

    def test_corrupt_state_is_rejected(self):
        self.state.write_text("{not json")
        with self.assertRaises(ValueError):
            deployment_state.load(self.state)
        self.state.write_text(json.dumps({"schema": 99, "deployed": {}}))
        with self.assertRaises(ValueError):
            deployment_state.load(self.state)

    def test_interrupted_atomic_write_preserves_state(self):
        self._deploy(self._meta(), "1")
        before = self.state.read_bytes()
        original = deployment_state.os.replace
        deployment_state.os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("boom"))
        try:
            with self.assertRaises(OSError):
                deployment_state.write_atomic(self.state,
                                              deployment_state.empty_state())
        finally:
            deployment_state.os.replace = original
        self.assertEqual(self.state.read_bytes(), before)
        self.assertEqual(list(self.root.glob("*.tmp-part")), [])

    def test_manifest_covers_exact_file_hashes(self):
        first = self._candidate(self._meta())
        changed = dict(first[self.PRODUCT], legend_png_sha256="0" * 64)
        self.assertNotEqual(
            deployment_state.product_manifest(first[self.PRODUCT]),
            deployment_state.product_manifest(changed))
        self.assertNotEqual(deployment_state.manifest(first),
                            deployment_state.manifest({self.PRODUCT: changed}))

    def test_equal_version_timestamp_different_version_blocks(self):
        old = {"source_version": "a", "version_epoch": 100,
               "processing_epoch": 100}
        new = {"source_version": "b", "version_epoch": 100,
               "processing_epoch": 200}
        self.assertIn("identical timestamp",
                      publish_ledger.check_entry(old, new))


    def test_pending_manifest_matches_candidate_bytes(self):
        state = self._begin(self._meta(), "1")
        self.assertEqual(
            state["pending"]["manifest_sha256"],
            deployment_state.payload_manifest(self.site)[1])

    def test_rollback_preserves_high_water_and_blocks_unrelated_C(self):
        self._deploy(self._meta(version="vB",
                                proc="2026-12-13 08:00 PM EST",
                                obs="2026-12-14 01:00 UTC"), "1")
        state = self._begin(self._meta(), "2", allow_rollback=True,
                            reason="recover known-good", operator="op")
        state = deployment_state.finish(state, status="success", run_id="2")
        self.assertEqual(state["deployed"][self.PRODUCT]["source_version"], "v1")
        self.assertEqual(state["high_water"][self.PRODUCT]["source_version"], "vB")
        c_meta = self._meta(version="vC",
                            proc="2026-12-13 07:30 PM EST",
                            obs="2026-12-14 00:30 UTC")
        problems = deployment_state.check(state, self._candidate(c_meta))
        self.assertTrue(any("high_water" in p for p in problems), problems)

    def test_reconcile_is_idempotent(self):
        state = self._attach(self._begin(self._meta(), "1"))
        deployment_state.write_atomic(self.state, state)
        pending = state["pending"]
        args = dict(decision="deployed", run_id="1",
                    revision=pending["revision"], commit=pending["commit"],
                    job=pending["job"], manifest_sha=pending["manifest_sha256"],
                    deployment_id="d1", evidence_url="https://example/1",
                    operator="op", note="verified")
        args.update(artifact_id=123, artifact_digest=self.ARTIFACT["digest"])
        first = deployment_state.reconcile(
            deployment_state.load(self.state), **args)
        deployment_state.write_atomic(self.state, first)
        second = deployment_state.reconcile(
            deployment_state.load(self.state), **args)
        self.assertEqual(first["deployed"], second["deployed"])
        self.assertEqual(first["revision"], second["revision"])

    def test_reconcile_requires_exact_identity(self):
        state = self._begin(self._meta(), "1")
        deployment_state.write_atomic(self.state, state)
        pending = state["pending"]
        base = dict(decision="deployed", run_id="1",
                    revision=pending["revision"], commit=pending["commit"],
                    job=pending["job"], manifest_sha=pending["manifest_sha256"],
                    deployment_id="d1", evidence_url="https://example/1",
                    operator="op", note="verified")
        for key, value in (("revision", pending["revision"] + 1),
                           ("commit", "other"), ("job", "other_job"),
                           ("run_id", "999")):
            with self.assertRaises(ValueError):
                deployment_state.reconcile(
                    deployment_state.load(self.state),
                    **dict(base, **{key: value}))


    ARTIFACT = {"artifact_id": 123, "name": "github-pages",
                "digest": "sha256:" + "b" * 64, "size_in_bytes": 1000,
                "run_id": "1", "run_head_sha": "dispatch-sha",
                "source_commit_sha": "commit-1", "repository_id": "42",
                "retrieved_utc": "2026-12-14T00:00:00Z"}

    def _attach(self, state, artifact=None, run="1", job="test"):
        return deployment_state.attach_artifact(
            state, dict(artifact or self.ARTIFACT), run_id=run, job=job)

    def test_attach_artifact_binds_pending_identity(self):
        state = self._begin(self._meta(), "1")
        attached = self._attach(state)
        record = attached["pending"]["transport_artifact"]
        self.assertEqual(record["artifact_id"], 123)
        self.assertEqual(record["pending_revision"], state["pending"]["revision"])
        self.assertEqual(record["payload_manifest_sha256"],
                         state["pending"]["manifest_sha256"])
        self.assertEqual(record["source_commit_sha"], "commit-1")
        self.assertEqual(record["run_head_sha"], "dispatch-sha")
        self.assertEqual(attached["revision"], state["revision"] + 1)

    def test_attach_rejects_wrong_run_or_job(self):
        state = self._begin(self._meta(), "1")
        with self.assertRaises(ValueError):
            self._attach(state, dict(self.ARTIFACT, source_commit_sha="other"), run="1")
        with self.assertRaises(ValueError):
            self._attach(state, run="1", job="other_job")

    def test_attach_is_idempotent_and_rejects_different_artifact(self):
        state = self._attach(self._begin(self._meta(), "1"))
        same = self._attach(state)
        self.assertEqual(same["revision"], state["revision"])
        with self.assertRaises(ValueError):
            self._attach(state, dict(self.ARTIFACT, digest="sha256:" + "c" * 64))

    def test_finish_records_transport_identity(self):
        state = self._attach(self._begin(self._meta(), "1"))
        state = deployment_state.finish(state, status="success", run_id="1")
        self.assertEqual(
            state["last_payload"]["transport_artifact"]["artifact_id"], 123)
        self.assertEqual(
            state["last_deployment"]["transport_artifact"]["digest"],
            self.ARTIFACT["digest"])

    def test_reconcile_requires_matching_artifact_identity(self):
        state = self._attach(self._begin(self._meta(), "1"))
        deployment_state.write_atomic(self.state, state)
        pending = state["pending"]
        common = dict(decision="deployed", run_id="1",
                      revision=pending["revision"], commit=pending["commit"],
                      job=pending["job"], manifest_sha=pending["manifest_sha256"],
                      deployment_id="d1", evidence_url="https://example/1",
                      operator="op", note="checked")
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                deployment_state.load(self.state),
                **dict(common, artifact_id=999,
                       artifact_digest=self.ARTIFACT["digest"]))
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                deployment_state.load(self.state),
                **dict(common, artifact_id=123,
                       artifact_digest="sha256:" + "d" * 64))
        reconciled = deployment_state.reconcile(
            deployment_state.load(self.state),
            **dict(common, artifact_id=123,
                   artifact_digest=self.ARTIFACT["digest"]))
        self.assertEqual(
            reconciled["last_payload"]["transport_artifact"]["artifact_id"], 123)

    def test_cancel_after_artifact_record_blocks_next(self):
        deployment_state.write_atomic(
            self.state, self._attach(self._begin(self._meta(), "1")))
        with self.assertRaises(ValueError):
            self._begin(self._meta(version="v2",
                                   proc="2026-12-13 08:00 PM EST"), "2")

    def test_reconcile_deployed_without_artifact_refused(self):
        state = self._begin(self._meta(), "1")
        pending = state["pending"]
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                state, decision="deployed", run_id="1",
                revision=pending["revision"], commit=pending["commit"],
                job=pending["job"], manifest_sha=pending["manifest_sha256"],
                deployment_id="d1", evidence_url="https://example/1",
                operator="op", note="checked")


    def test_reconcile_idempotency_respects_the_decision(self):
        failed = deployment_state.finish(
            self._begin(self._meta(), "1"), status="failed", run_id="1")
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                failed, decision="deployed", run_id="1",
                revision=failed["last_deployment"]["revision"],
                commit="commit-1", job="test",
                manifest_sha=failed["last_deployment"]["manifest_sha256"],
                deployment_id="d1", evidence_url="https://example/1",
                operator="op", note="x")
        succeeded = deployment_state.finish(
            self._begin(self._meta(), "2"), status="success", run_id="2")
        with self.assertRaises(ValueError):
            deployment_state.reconcile(
                succeeded, decision="not-deployed", run_id="2",
                revision=succeeded["last_deployment"]["revision"],
                commit="commit-2", job="test", manifest_sha=None,
                operator="op", note="x")


class DeploymentStateRefTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.origin = self.root / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(self.origin)],
                       check=True)
        self.work = self.root / "work"
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@t")):
            subprocess.run(["git", "-C", str(self.work), "config", key, value],
                           check=True)
        (self.work / "deployment_state.json").write_text(
            json.dumps(deployment_state.empty_state()))
        subprocess.run(["git", "-C", str(self.work), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.work), "commit", "-qm", "seed"],
                       check=True)
        subprocess.run(["git", "-C", str(self.work), "branch", "-M",
                        "deployment-state"], check=True)
        subprocess.run(["git", "-C", str(self.work), "remote", "add", "origin",
                        str(self.origin)], check=True)
        subprocess.run(["git", "-C", str(self.work), "push", "-qu", "origin",
                        "deployment-state"], check=True)
        self.cwd = os.getcwd()
        os.chdir(self.work)
        self.addCleanup(os.chdir, self.cwd)

    def test_ref_guard_rejects_non_state_refs(self):
        with self.assertRaises(SystemExit):
            deployment_state_ref._checked_ref("main")
        with self.assertRaises(SystemExit):
            deployment_state_ref._checked_ref("refs/heads/main")
        self.assertEqual(
            deployment_state_ref._checked_ref("deployment-state"),
            "deployment-state")

    def test_fetch_roundtrip(self):
        out, sha = self.root / "out.json", self.root / "sha"
        deployment_state_ref.fetch("deployment-state", str(out), str(sha))
        self.assertEqual(json.loads(out.read_text())["schema"], 1)
        expected = subprocess.run(
            ["git", "rev-parse", "deployment-state"], capture_output=True,
            text=True, check=True).stdout.strip()
        self.assertEqual(sha.read_text(), expected)

    def test_stale_compare_and_swap_is_rejected(self):
        out, sha = self.root / "out.json", self.root / "sha"
        deployment_state_ref.fetch("deployment-state", str(out), str(sha))
        old = sha.read_text()
        state = json.loads(out.read_text())
        state["revision"] = 1
        out.write_text(json.dumps(state))
        self.assertEqual(deployment_state_ref.push(
            "deployment-state", str(out), old, "first", str(sha)), 0)
        state["revision"] = 2
        out.write_text(json.dumps(state))
        self.assertEqual(deployment_state_ref.push(
            "deployment-state", str(out), old, "second", str(sha)), 1)

    def test_push_creates_absent_ref(self):
        origin2 = self.root / "origin2.git"
        subprocess.run(["git", "init", "--bare", "-q", str(origin2)], check=True)
        work2 = self.root / "work2"
        subprocess.run(["git", "clone", "-q", str(origin2), str(work2)],
                       check=True)
        subprocess.run(["git", "-C", str(work2), "config", "user.name", "t"],
                       check=True)
        subprocess.run(["git", "-C", str(work2), "config", "user.email", "t@t"],
                       check=True)
        os.chdir(work2)
        out, sha = self.root / "out2.json", self.root / "sha2"
        deployment_state_ref.fetch("deployment-state", str(out), str(sha))
        self.assertFalse(out.exists())
        self.assertEqual(sha.read_text(), "")
        out.write_text(json.dumps(deployment_state.empty_state()))
        self.assertEqual(deployment_state_ref.push(
            "deployment-state", str(out), "", "create", str(sha)), 0)
        deployment_state_ref.fetch("deployment-state", str(out), str(sha))
        self.assertEqual(json.loads(out.read_text())["schema"], 1)


class DeploymentStateWorkflowTests(unittest.TestCase):
    """Run the real begin/finish shell steps against a local bare origin."""

    PRODUCT = "cloud_cover_na"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.origin = self.root / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(self.origin)],
                       check=True)
        self.work = self.root / "work"
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@t")):
            subprocess.run(["git", "-C", str(self.work), "config", key, value],
                           check=True)
        (self.work / "seed.txt").write_text("seed")
        subprocess.run(["git", "-C", str(self.work), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.work), "commit", "-qm", "seed"],
                       check=True)
        subprocess.run(["git", "-C", str(self.work), "remote", "add", "origin",
                        str(self.origin)], check=True)
        subprocess.run(["git", "-C", str(self.work), "push", "-qu", "origin",
                        "HEAD:refs/heads/main"], check=True)
        os.symlink(REPO / "scripts", self.work / "scripts")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        shim = self.bin / "python"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        self.state_dir = self.root / "state"
        self.ledger = self.work / "output" / "state" / "publish_ledger.json"

    def _write_site(self, version, proc, obs):
        directory = self.work / "site" / self.PRODUCT
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metadata.json").write_text(json.dumps(dict(
            META, product=self.PRODUCT, source_version=version,
            processing_time_utc=proc, observation_time_utc=obs)))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())
        if not self.ledger.exists():
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "publish_ledger.py"),
                 "--site", str(self.work / "site"), "--ledger", str(self.ledger)],
                check=True, capture_output=True)

    def _env(self, run_id, extra=None):
        env = dict(os.environ)
        env.update({
            "PATH": f"{self.bin}:{env['PATH']}",
            "STATE_DIR": str(self.state_dir),
            "RUN_ID": str(run_id),
            "JOB_NAME": "test_publish",
        })
        env.update(extra or {})
        return env

    def _run(self, script, *args, run_id, expect=0, extra=None):
        result = subprocess.run(
            ["bash", f"scripts/{script}", *args], cwd=self.work,
            env=self._env(run_id, extra), capture_output=True, text=True)
        if expect is not None:
            self.assertEqual(result.returncode, expect,
                             result.stdout + result.stderr)
        return result

    def _state_on_ref(self):
        out = self.root / "fetched.json"
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "deployment_state_ref.py"),
             "fetch", "--out", str(out)],
            cwd=self.work, env=self._env(0), check=True,
            capture_output=True)
        return deployment_state.load(out) if out.exists() else deployment_state.empty_state()

    def test_begin_and_finish_advance_deployed_state(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=100)
        self.assertEqual(self._state_on_ref()["pending"]["run_id"], "100")
        self._run("deploy_state_finish.sh", "success", run_id=100)
        state = self._state_on_ref()
        self.assertIsNone(state["pending"])
        self.assertEqual(state["deployed"][self.PRODUCT]["source_version"], "vA")

    def test_older_candidate_is_rejected_after_newer_deploy(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=200)
        self._run("deploy_state_finish.sh", "success", run_id=200)
        self._write_site("vB", "2026-12-13 08:00 PM EST", "2026-12-14 01:00 UTC")
        self._run("deploy_state_begin.sh", run_id=201)
        self._run("deploy_state_finish.sh", "success", run_id=201)
        self._write_site("vC", "2026-12-13 07:30 PM EST", "2026-12-14 00:30 UTC")
        self._run("deploy_state_begin.sh", run_id=202, expect=1)
        self.assertEqual(self._state_on_ref()["deployed"][self.PRODUCT]
                         ["source_version"], "vB")

    def test_unfinished_intent_blocks_until_reconciled(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=300)
        pending = self._state_on_ref()["pending"]
        self._write_site("vB", "2026-12-13 08:00 PM EST", "2026-12-14 01:00 UTC")
        self._run("deploy_state_begin.sh", run_id=301, expect=1)
        state_path = self.state_dir / "deployment_state.json"
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "deployment_state.py"),
             "--state", str(state_path), "reconcile", "--decision", "not-deployed",
             "--run-id", "300", "--revision", str(pending["revision"]),
             "--commit", pending["commit"], "--job", pending["job"],
             "--operator", "op", "--note", "no Pages deployment was created"],
            cwd=self.work, env=self._env(300), check=True,
            capture_output=True)
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "deployment_state_ref.py"),
             "push", "--file", str(state_path), "--expected-sha",
             (self.state_dir / "deployment_state.sha").read_text(),
             "--message", "reconcile"],
            cwd=self.work, env=self._env(300), check=True,
            capture_output=True)
        self._run("deploy_state_begin.sh", run_id=302)

    def test_ref_helper_refuses_to_push_corrupt_state(self):
        bad = self.root / "bad.json"
        bad.write_text("{corrupt")
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "deployment_state_ref.py"),
             "push", "--file", str(bad), "--message", "corrupt"],
            cwd=self.work, env=self._env(0), capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_stage_freezes_exact_payload_and_refuses_repo_path(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        stage = self.root / "payload"
        subprocess.run(
            ["bash", "scripts/deploy_state_stage.sh"], cwd=self.work,
            env=self._env(0, {"STAGE_DIR": str(stage)}), check=True,
            capture_output=True)
        self.assertEqual(
            deployment_state.payload_manifest(stage)[1],
            deployment_state.payload_manifest(self.work / "site")[1])
        inside = subprocess.run(
            ["bash", "scripts/deploy_state_stage.sh"], cwd=self.work,
            env=self._env(0, {"STAGE_DIR": str(self.work / "stage")}),
            capture_output=True, text=True)
        self.assertNotEqual(inside.returncode, 0)

    def test_payload_verify_detects_post_upload_change(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=700)
        self._run("deploy_state_verify.sh", run_id=700)
        (self.work / "site" / self.PRODUCT / "current.png").write_bytes(make_png())
        self._run("deploy_state_verify.sh", run_id=700, expect=1)

    def test_artifact_record_cas_conflict_is_rejected(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=800)
        ref_script = str(REPO / "scripts" / "deployment_state_ref.py")
        second = self.root / "second"
        second.mkdir()
        env = self._env(800)
        subprocess.run([sys.executable, ref_script, "fetch",
                        "--out", str(second / "state.json"),
                        "--sha-out", str(second / "sha")],
                       cwd=self.work, env=env, check=True, capture_output=True)
        competing = json.loads((second / "state.json").read_text())
        competing["revision"] += 1
        (second / "state.json").write_text(json.dumps(competing))
        subprocess.run([sys.executable, ref_script, "push",
                        "--file", str(second / "state.json"),
                        "--expected-sha", (second / "sha").read_text(),
                        "--message", "competing writer"],
                       cwd=self.work, env=env, check=True, capture_output=True)
        state_path = self.state_dir / "deployment_state.json"
        head = subprocess.run(["git", "-C", str(self.work), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        artifact = {"artifact_id": 1, "name": "github-pages",
                    "digest": "sha256:" + "e" * 64, "size_in_bytes": 1,
                    "run_id": "800", "run_head_sha": head,
                    "source_commit_sha": head, "repository_id": "42"}
        artifact_path = self.root / "artifact.json"
        artifact_path.write_text(json.dumps(artifact))
        subprocess.run([sys.executable, str(REPO / "scripts" / "deployment_state.py"),
                        "--state", str(state_path), "attach-artifact",
                        "--artifact-json", str(artifact_path),
                        "--run-id", "800", "--job", "test_publish"],
                       cwd=self.work, env=env, check=True, capture_output=True)
        result = subprocess.run(
            [sys.executable, ref_script, "push", "--file", str(state_path),
             "--expected-sha", (self.state_dir / "deployment_state.sha").read_text(),
             "--message", "artifact identity"],
            cwd=self.work, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        state = self._state_on_ref()
        self.assertIsNone(state.get("pending", {}).get("transport_artifact"))

    def test_corrupt_state_ref_fails_closed(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        bad = self.root / "bad.json"
        bad.write_text("{corrupt")
        blob = subprocess.run(["git", "hash-object", "-w", str(bad)],
                              cwd=self.work, capture_output=True, text=True,
                              check=True).stdout.strip()
        tree = subprocess.run(["git", "mktree"],
                              input=f"100644 blob {blob}\tdeployment_state.json\n",
                              cwd=self.work, capture_output=True, text=True,
                              check=True).stdout.strip()
        env = dict(os.environ, GIT_AUTHOR_NAME="x", GIT_AUTHOR_EMAIL="x@x",
                   GIT_COMMITTER_NAME="x", GIT_COMMITTER_EMAIL="x@x")
        commit = subprocess.run(["git", "commit-tree", tree, "-m", "corrupt"],
                                cwd=self.work, capture_output=True, text=True,
                                check=True, env=env).stdout.strip()
        subprocess.run(["git", "push", "origin",
                        f"{commit}:refs/heads/deployment-state"],
                       cwd=self.work, check=True, capture_output=True)
        self._run("deploy_state_begin.sh", run_id=400, expect=1)


    def test_failed_deploy_step_keeps_pending_ambiguous(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=500)
        self._run("deploy_state_finish.sh", "failed", run_id=500,
                  extra={"DEPLOY_STEP_OUTCOME": "failure"})
        state = self._state_on_ref()
        self.assertEqual(state["pending"]["state"], "ambiguous")
        self._write_site("vB", "2026-12-13 08:00 PM EST", "2026-12-14 01:00 UTC")
        self._run("deploy_state_begin.sh", run_id=501, expect=1)

    def test_skipped_deploy_step_clears_pending(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=502)
        self._run("deploy_state_finish.sh", "failed", run_id=502,
                  extra={"DEPLOY_STEP_OUTCOME": "skipped"})
        state = self._state_on_ref()
        self.assertIsNone(state["pending"])
        self.assertEqual(state["deployed"], {})

    def test_success_cas_conflict_after_deploy_is_detected(self):
        self._write_site("vA", "2026-12-13 07:00 PM EST", "2026-12-14 00:00 UTC")
        self._run("deploy_state_begin.sh", run_id=600)
        second = self.root / "second"
        second.mkdir()
        env = self._env(600)
        ref_script = str(REPO / "scripts" / "deployment_state_ref.py")
        subprocess.run([sys.executable, ref_script, "fetch",
                        "--out", str(second / "state.json"),
                        "--sha-out", str(second / "sha")],
                       cwd=self.work, env=env, check=True, capture_output=True)
        competing = json.loads((second / "state.json").read_text())
        competing["revision"] += 1
        (second / "state.json").write_text(json.dumps(competing))
        subprocess.run([sys.executable, ref_script, "push",
                        "--file", str(second / "state.json"),
                        "--expected-sha", (second / "sha").read_text(),
                        "--message", "competing writer"],
                       cwd=self.work, env=env, check=True, capture_output=True)
        self._run("deploy_state_finish.sh", "success", run_id=600, expect=1)
        state = self._state_on_ref()
        self.assertEqual(state["revision"], competing["revision"])
        self.assertIsNone(state["last_deployment"])


class PayloadManifestTests(unittest.TestCase):
    """The manifest must identify every file in the published site tree."""

    BASE_FILES = {
        "index.html": b"<html>hello</html>",
        "a/metadata.json": json.dumps(META).encode(),
        "a/current.png": make_png(),
        "a/legend.png": make_png(),
        "kml/x.kml": b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document/></kml>',
        "nested/deep/notes.json": b'{"a": 1}',
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self._counter = 0

    def _tree(self, files, reverse=False):
        self._counter += 1
        root = self.root / f"tree{self._counter}"
        items = list(files.items())
        if reverse:
            items.reverse()
        for rel, data in items:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return root

    def _manifest(self, files=None, reverse=False):
        return deployment_state.payload_manifest(
            self._tree(files or self.BASE_FILES, reverse))

    def test_manifest_lists_every_file_with_size_and_hash(self):
        manifest, digest = self._manifest()
        listed = {entry["path"]: entry for entry in manifest["files"]}
        self.assertEqual(set(listed), set(self.BASE_FILES))
        for rel, data in self.BASE_FILES.items():
            self.assertEqual(listed[rel]["bytes"], len(data))
            self.assertEqual(listed[rel]["sha256"],
                             hashlib.sha256(data).hexdigest())
        self.assertEqual(len(digest), 64)

    def test_identical_payloads_and_creation_order_are_stable(self):
        _, first = self._manifest()
        _, second = self._manifest(reverse=True)
        self.assertEqual(first, second)

    def test_kml_change_changes_hash(self):
        _, first = self._manifest()
        changed = dict(self.BASE_FILES, **{
            "kml/x.kml": b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>x</name></Document></kml>'})
        _, second = self._manifest(changed)
        self.assertNotEqual(first, second)

    def test_html_and_json_changes_change_hash(self):
        _, first = self._manifest()
        for rel, data in (("index.html", b"<html>other</html>"),
                          ("a/metadata.json", json.dumps(dict(META, title="other")).encode()),
                          ("nested/deep/notes.json", b'{"a": 2}')):
            _, second = self._manifest(dict(self.BASE_FILES, **{rel: data}))
            self.assertNotEqual(first, second, rel)

    def test_added_and_removed_files_change_hash(self):
        _, first = self._manifest()
        _, added = self._manifest(dict(self.BASE_FILES, **{"extra.png": make_png()}))
        removed = dict(self.BASE_FILES)
        removed.pop("nested/deep/notes.json")
        _, removed_hash = self._manifest(removed)
        self.assertNotEqual(first, added)
        self.assertNotEqual(first, removed_hash)

    def test_nested_file_change_changes_hash(self):
        _, first = self._manifest()
        _, second = self._manifest(dict(self.BASE_FILES, **{
            "nested/deep/notes.json": b'{"a": 2}'}))
        self.assertNotEqual(first, second)

    def test_symlink_is_rejected(self):
        root = self._tree({"real.png": make_png()})
        os.symlink(root / "real.png", root / "link.png")
        with self.assertRaises(ValueError):
            deployment_state.payload_manifest(root)

    def test_duplicate_normalized_path_is_rejected(self):
        with self.assertRaises(ValueError):
            deployment_state.canonical_payload([
                ("a/b.png", 1, "0" * 64), ("a/b.png", 1, "0" * 64)])

    def test_traversal_and_absolute_paths_are_rejected(self):
        for path in ("../escape.png", "a/../../escape.png", "/abs.png",
                     "a\\b.png", ""):
            with self.assertRaises(ValueError):
                deployment_state.canonical_payload([(path, 1, "0" * 64)])

    def test_partial_fast_artifact_cannot_be_recorded_as_complete(self):
        site = self.root / "site"
        for name in ("cloud_cover_na", "precipitation_na"):
            directory = site / name
            directory.mkdir(parents=True)
            (directory / "metadata.json").write_text(json.dumps(
                dict(META, product=name)))
            (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
            (directory / "legend.png").write_bytes(make_png())
        payload, payload_sha = deployment_state.payload_manifest(site)
        state = deployment_state.begin(
            deployment_state.empty_state(),
            publish_ledger.capture(site), run_id="1", commit="c1", job="j",
            payload=payload, payload_sha=payload_sha)
        state = deployment_state.finish(state, status="success", run_id="1")
        self.assertEqual(state["last_payload"]["manifest_sha256"], payload_sha)
        self.assertEqual(state["last_payload"]["file_count"],
                         len(payload["files"]))
        # removing a previously deployed product must block the next candidate
        (site / "precipitation_na" / "metadata.json").unlink()
        payload2, payload_sha2 = deployment_state.payload_manifest(site)
        problems = deployment_state.check(state, publish_ledger.capture(site),
                                          payload_sha=payload_sha2)
        self.assertTrue(any("missing from candidate" in p for p in problems),
                        problems)


class PayloadVerifyTests(unittest.TestCase):
    """The post-upload check detects any change between intent and deployment."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = self.root / "site"
        directory = self.site / "cloud_cover_na"
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps(
            dict(META, product="cloud_cover_na")))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())
        (self.site / "index.html").write_text("<html>ok</html>")
        payload, payload_sha = deployment_state.payload_manifest(self.site)
        self.state = deployment_state.begin(
            deployment_state.empty_state(),
            publish_ledger.capture(self.site), run_id="1", commit="c1",
            job="j", payload=payload, payload_sha=payload_sha)

    def test_unchanged_payload_verifies(self):
        self.assertEqual(deployment_state.verify_pending(self.state, self.site), [])

    def test_kml_change_is_detected(self):
        (self.site / "kml").mkdir()
        (self.site / "kml" / "x.kml").write_text(
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document/></kml>')
        self.assertTrue(deployment_state.verify_pending(self.state, self.site))

    def test_html_change_is_detected(self):
        (self.site / "index.html").write_text("<html>changed</html>")
        self.assertTrue(deployment_state.verify_pending(self.state, self.site))

    def test_added_and_removed_files_are_detected(self):
        (self.site / "extra.txt").write_text("x")
        self.assertTrue(deployment_state.verify_pending(self.state, self.site))
        (self.site / "extra.txt").unlink()
        (self.site / "index.html").unlink()
        self.assertTrue(deployment_state.verify_pending(self.state, self.site))

    def test_nested_file_change_is_detected(self):
        nested = self.site / "nested" / "deep"
        nested.mkdir(parents=True)
        (nested / "data.json").write_text("{}")
        self.assertTrue(deployment_state.verify_pending(self.state, self.site))


class ArtifactIdentityTests(_ServerTestCase):
    GOOD = {"id": 123, "name": "github-pages", "size_in_bytes": 1000,
            "expired": False, "digest": "sha256:" + "a" * 64,
            "workflow_run": {"id": 555, "head_sha": "dispatch-sha",
                             "repository_id": 42,
                             "head_repository_id": 42}}

    def _validate(self, data=None, **overrides):
        args = dict(artifact_id=123, name="github-pages", run_id="555",
                    run_head_sha="dispatch-sha",
                    source_commit_sha="source-sha", repository_id=42)
        args.update(overrides)
        return artifact_identity.validate_artifact(data or self.GOOD, **args)

    def test_valid_artifact_metadata_is_normalized(self):
        record = self._validate()
        self.assertEqual(record["artifact_id"], 123)
        self.assertEqual(record["digest"], self.GOOD["digest"])
        self.assertEqual(record["run_id"], "555")
        self.assertEqual(record["run_head_sha"], "dispatch-sha")
        self.assertEqual(record["source_commit_sha"], "source-sha")
        self.assertEqual(record["repository_id"], "42")

    def test_run_head_and_source_commit_are_independent(self):
        # D1: the run head is the dispatch SHA; the source commit is what was
        # checked out and staged. They are recorded separately and may differ.
        record = self._validate(source_commit_sha="a-different-checkout")
        self.assertEqual(record["run_head_sha"], "dispatch-sha")
        self.assertEqual(record["source_commit_sha"], "a-different-checkout")

    def test_wrong_identity_fields_are_rejected(self):
        cases = [
            dict(self.GOOD, id=999),
            dict(self.GOOD, name="other"),
            dict(self.GOOD, workflow_run={"id": 999, "head_sha": "dispatch-sha",
                                          "repository_id": 42,
                                          "head_repository_id": 42}),
            dict(self.GOOD, workflow_run={"id": 555, "head_sha": "other",
                                          "repository_id": 42,
                                          "head_repository_id": 42}),
            dict(self.GOOD, workflow_run={"id": 555, "head_sha": "dispatch-sha",
                                          "repository_id": 7,
                                          "head_repository_id": 42}),
            dict(self.GOOD, workflow_run={"id": 555, "head_sha": "dispatch-sha",
                                          "repository_id": 42,
                                          "head_repository_id": 7}),
            dict(self.GOOD, workflow_run={"id": 555, "head_sha": "dispatch-sha",
                                          "head_repository_id": 42}),
        ]
        for data in cases:
            with self.assertRaises(artifact_identity.InvalidArtifact):
                self._validate(data)
        with self.assertRaises(artifact_identity.InvalidArtifact):
            self._validate(repository_id="not-a-number")

    def test_missing_or_invalid_digest_is_rejected(self):
        for digest in (None, "", "sha256:xyz", "md5:" + "a" * 32):
            with self.assertRaises(artifact_identity.InvalidArtifact):
                self._validate(dict(self.GOOD, digest=digest))

    def test_expired_or_empty_artifact_is_rejected(self):
        with self.assertRaises(artifact_identity.InvalidArtifact):
            self._validate(dict(self.GOOD, expired=True))
        with self.assertRaises(artifact_identity.InvalidArtifact):
            self._validate(dict(self.GOOD, size_in_bytes=0))

    def test_fetch_from_api(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = (
            200, json.dumps(self.GOOD).encode(), "application/json")
        data = artifact_identity.fetch_artifact(123, "o/r", "token", self.base)
        self.assertEqual(data["id"], 123)

    def test_fetch_malformed_response_is_rejected(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = (
            200, b"<html>oops</html>", "text/html")
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.fetch_artifact(123, "o/r", "token", self.base)

    def test_fetch_api_unavailable_raises(self):
        # A persistent 404 is now a bounded-retry failure, not an instant raise.
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.fetch_artifact(
                999, "o/r", "token", self.base, max_attempts=2,
                sleep=lambda _s: None)

    def test_404_then_success_is_retried(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json"),
            (200, json.dumps(self.GOOD).encode(), "application/json")]
        delays = []
        data = artifact_identity.fetch_artifact(
            "123", "o/r", "token", self.base, sleep=delays.append)
        self.assertEqual(data["id"], 123)
        self.assertEqual(delays, [1])

    def test_multiple_404_then_success(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json")] * 3 + [
            (200, json.dumps(self.GOOD).encode(), "application/json")]
        delays = []
        artifact_identity.fetch_artifact(
            "123", "o/r", "token", self.base, sleep=delays.append)
        self.assertEqual(delays, [1, 2, 4])

    def test_persistent_404_uses_bounded_backoff(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json")]
        delays = []
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.fetch_artifact(
                "123", "o/r", "token", self.base, sleep=delays.append)
        self.assertEqual(delays, [1, 2, 4, 8, 8, 8, 8])  # 8 attempts, 7 sleeps
        self.assertEqual(self.server.hits["/repos/o/r/actions/artifacts/123"], 8)

    def test_no_sleep_after_final_attempt(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json")]
        delays = []
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.fetch_artifact(
                "123", "o/r", "token", self.base, max_attempts=2,
                sleep=delays.append)
        self.assertEqual(delays, [1])

    def test_401_and_403_fail_immediately(self):
        for code in (401, 403):
            self.server.hits = {}
            self.server.routes["/repos/o/r/actions/artifacts/123"] = [
                (code, b"", "application/json")]
            delays = []
            with self.assertRaises(urllib.error.HTTPError):
                artifact_identity.fetch_artifact(
                    "123", "o/r", "token", self.base, sleep=delays.append)
            self.assertEqual(delays, [])
            self.assertEqual(
                self.server.hits["/repos/o/r/actions/artifacts/123"], 1)

    def test_other_api_errors_preserve_behavior(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (500, b"", "application/json")]
        with self.assertRaises(urllib.error.HTTPError):
            artifact_identity.fetch_artifact(
                "123", "o/r", "token", self.base, sleep=lambda _s: None)

    def test_returned_artifact_still_validated(self):
        bad = dict(self.GOOD, name="other")
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (200, json.dumps(bad).encode(), "application/json")]
        data = artifact_identity.fetch_artifact(
            "123", "o/r", "token", self.base, sleep=lambda _s: None)
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.validate_artifact(
                data, artifact_id=123, name="github-pages", run_id=555,
                run_head_sha="dispatch-sha", source_commit_sha="source-sha",
                repository_id=42)

    def test_no_fallback_to_a_different_artifact(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json")]
        self.server.routes["/repos/o/r/actions/artifacts/999"] = [
            (200, json.dumps(dict(self.GOOD, id=999)).encode(),
             "application/json")]
        with self.assertRaises(artifact_identity.InvalidArtifact):
            artifact_identity.fetch_artifact(
                "123", "o/r", "token", self.base, max_attempts=2,
                sleep=lambda _s: None)
        self.assertEqual(
            self.server.hits.get("/repos/o/r/actions/artifacts/999", 0), 0)

    def test_token_is_not_in_the_error_message(self):
        self.server.routes["/repos/o/r/actions/artifacts/123"] = [
            (404, b"", "application/json")]
        try:
            artifact_identity.fetch_artifact(
                "123", "o/r", "super-secret-token", self.base,
                max_attempts=2, sleep=lambda _s: None)
        except artifact_identity.InvalidArtifact as exc:
            self.assertNotIn("super-secret-token", str(exc))
        else:
            self.fail("expected InvalidArtifact")


class ArtifactIdentityWorkflowTests(_ServerTestCase):
    """End-to-end: real deploy_state_artifact.sh + fake API + bare origin."""

    def setUp(self):
        super().setUp()
        self._counter = 0
        self.origin = self.root / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(self.origin)],
                       check=True)
        self.work = self.root / "work"
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@t")):
            subprocess.run(["git", "-C", str(self.work), "config", key, value],
                           check=True)
        (self.work / "seed.txt").write_text("seed")
        subprocess.run(["git", "-C", str(self.work), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.work), "commit", "-qm", "seed"],
                       check=True)
        subprocess.run(["git", "-C", str(self.work), "remote", "add", "origin",
                        str(self.origin)], check=True)
        subprocess.run(["git", "-C", str(self.work), "push", "-qu", "origin",
                        "HEAD:refs/heads/main"], check=True)
        os.symlink(REPO / "scripts", self.work / "scripts")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        shim = self.bin / "python"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        self.state_dir = self.root / "state"
        product = self.work / "site" / "cloud_cover_na"
        product.mkdir(parents=True)
        (product / "metadata.json").write_text(json.dumps(
            dict(META, product="cloud_cover_na")))
        (product / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (product / "legend.png").write_bytes(make_png())
        ledger = self.work / "output" / "state" / "publish_ledger.json"
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "publish_ledger.py"),
             "--site", str(self.work / "site"), "--ledger", str(ledger)],
            check=True, capture_output=True)
        self.commit = subprocess.run(
            ["git", "-C", str(self.work), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()

    def _env(self, extra=None):
        env = dict(os.environ)
        env.update({"PATH": f"{self.bin}:{env['PATH']}",
                    "STATE_DIR": str(self.state_dir),
                    "JOB_NAME": "test_publish",
                    "GITHUB_REPOSITORY": "o/r",
                    "GITHUB_TOKEN": "token"})
        env.update(extra or {})
        return env

    def _run(self, script, *args, extra=None, expect=0, run_id="900"):
        env = self._env({"RUN_ID": str(run_id), **(extra or {})})
        result = subprocess.run(["bash", f"scripts/{script}", *args],
                                cwd=self.work, env=env, capture_output=True,
                                text=True)
        if expect is not None:
            self.assertEqual(result.returncode, expect,
                             result.stdout + result.stderr)
        return result

    def _route(self, **overrides):
        data = {"id": 123, "name": "github-pages", "size_in_bytes": 1000,
                "expired": False, "digest": "sha256:" + "a" * 64,
                "workflow_run": {"id": 900, "head_sha": "dispatch-sha",
                                 "repository_id": 42,
                                 "head_repository_id": 42}}
        data.update(overrides)
        self.server.routes["/repos/o/r/actions/artifacts/123"] = (
            200, json.dumps(data).encode(), "application/json")

    def _begin(self, run_id="900"):
        self._run("deploy_state_begin.sh", run_id=run_id)

    def _identity(self, expect=0, extra=None):
        return self._run("deploy_state_artifact.sh", expect=expect, extra={
            "ARTIFACT_ID": "123", "ARTIFACT_NAME": "github-pages",
            "RUN_HEAD_SHA": "dispatch-sha", "REPOSITORY_ID": "42",
            "COMMIT": self.commit, "GITHUB_API_URL": self.base,
            **(extra or {})})

    def _state(self):
        self._counter += 1
        out = self.root / f"fetched-{self._counter}.json"
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "deployment_state_ref.py"),
             "fetch", "--out", str(out)], cwd=self.work, env=self._env(),
            check=True, capture_output=True)
        return (deployment_state.load(out) if out.exists()
                else deployment_state.empty_state())

    def test_valid_artifact_is_durably_attached(self):
        self._begin()
        self._route()
        self._identity()
        transport = self._state()["pending"]["transport_artifact"]
        self.assertEqual(transport["artifact_id"], 123)
        self.assertEqual(transport["source_commit_sha"], self.commit)
        self.assertEqual(transport["run_head_sha"], "dispatch-sha")
        self.assertEqual(transport["repository_id"], "42")

    def test_api_unavailable_attaches_nothing(self):
        self._begin()
        self._identity(expect=1)
        self.assertIsNone(self._state()["pending"].get("transport_artifact"))

    def test_invalid_json_attaches_nothing(self):
        self._begin()
        self.server.routes["/repos/o/r/actions/artifacts/123"] = (
            200, b"not json", "application/json")
        self._identity(expect=1)
        self.assertIsNone(self._state()["pending"].get("transport_artifact"))

    def test_wrong_identity_fields_are_rejected(self):
        self._begin()
        for overrides in (
                {"id": 999}, {"name": "other"},
                {"workflow_run": {"id": 901, "head_sha": "dispatch-sha",
                                  "repository_id": 42,
                                  "head_repository_id": 42}},
                {"workflow_run": {"id": 900, "head_sha": "other",
                                  "repository_id": 42,
                                  "head_repository_id": 42}},
                {"workflow_run": {"id": 900, "head_sha": "dispatch-sha",
                                  "repository_id": 7,
                                  "head_repository_id": 42}},
                {"workflow_run": {"id": 900, "head_sha": "dispatch-sha",
                                  "repository_id": 42,
                                  "head_repository_id": 7}},
                {"digest": None}, {"expired": True}):
            self._route(**overrides)
            self._identity(expect=1)
        self.assertIsNone(self._state()["pending"].get("transport_artifact"))

    def test_idempotent_retry_keeps_one_identity(self):
        self._begin()
        self._route()
        self._identity()
        revision = self._state()["revision"]
        self._identity()
        state = self._state()
        self.assertEqual(state["revision"], revision)
        self.assertEqual(state["pending"]["transport_artifact"]["artifact_id"], 123)

    def test_different_artifact_for_same_intent_is_rejected(self):
        self._begin()
        self._route()
        self._identity()
        self.server.routes["/repos/o/r/actions/artifacts/124"] = (
            200, json.dumps({"id": 124, "name": "github-pages",
                             "size_in_bytes": 1, "expired": False,
                             "digest": "sha256:" + "b" * 64,
                             "workflow_run": {"id": 900,
                                              "head_sha": "dispatch-sha",
                                              "repository_id": 42,
                                              "head_repository_id": 42}}).encode(),
            "application/json")
        self._identity(expect=1, extra={"ARTIFACT_ID": "124"})

    def test_cas_conflict_between_lookup_and_attachment(self):
        self._begin()
        self._route()
        second = self.root / "second"
        second.mkdir()
        env = self._env()
        ref_script = str(REPO / "scripts" / "deployment_state_ref.py")
        subprocess.run([sys.executable, ref_script, "fetch",
                        "--out", str(second / "state.json"),
                        "--sha-out", str(second / "sha")],
                       cwd=self.work, env=env, check=True, capture_output=True)
        competing = json.loads((second / "state.json").read_text())
        competing["revision"] += 100
        (second / "state.json").write_text(json.dumps(competing))
        subprocess.run([sys.executable, ref_script, "push",
                        "--file", str(second / "state.json"),
                        "--expected-sha", (second / "sha").read_text(),
                        "--message", "competing writer"],
                       cwd=self.work, env=env, check=True, capture_output=True)
        self._identity(expect=1)
        self.assertEqual(self._state()["revision"], competing["revision"])

    def test_attached_intent_blocks_a_newer_candidate(self):
        self._begin()
        self._route()
        self._identity()
        directory = self.work / "site" / "cloud_cover_na"
        (directory / "metadata.json").write_text(json.dumps(dict(
            META, product="cloud_cover_na", source_version="v2",
            processing_time_utc="2026-12-13 08:00 PM EST")))
        self._run("deploy_state_begin.sh", run_id="901", expect=1)


class RetentionPolicyTests(_ServerTestCase):
    """Seven-day, deployment-aware retention. No real deletion is issued."""

    def setUp(self):
        super().setUp()
        self.server.deleted = []
        self.now = dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc)

    def _entry(self, version, proc, run, deployed):
        return {"source_version": version, "processing_time_utc": "x",
                "processing_epoch": proc, "version_epoch": None,
                "run_id": str(run), "deployed_utc": deployed,
                "manifest_sha256": "m" + version}

    def _state(self):
        return {
            "deployed": {
                "cloud_cover_na": self._entry("v2", 200, 200,
                                             "2026-12-10T00:00:00Z"),
                "wind_na": self._entry("w2", 300, 300,
                                       "2026-12-12T00:00:00Z"),
            },
            "pending": None,
            "history": [
                {"run_id": "100", "status": "success",
                 "recorded_utc": "2026-12-01T00:00:00Z", "manifest_sha256": "m1",
                 "transport_artifact": {"artifact_id": 11,
                                        "name": "site-cloud_cover_na",
                                        "run_head_sha": "h100"}},
                {"run_id": "200", "status": "success",
                 "recorded_utc": "2026-12-10T00:00:00Z", "manifest_sha256": "m2",
                 "transport_artifact": {"artifact_id": 22,
                                        "name": "site-cloud_cover_na",
                                        "run_head_sha": "h200"}},
                {"run_id": "300", "status": "success",
                 "recorded_utc": "2026-12-12T00:00:00Z", "manifest_sha256": "m3",
                 "transport_artifact": {"artifact_id": 33,
                                        "name": "site-wind_na",
                                        "run_head_sha": "h300"}},
                {"run_id": "090", "status": "failed",
                 "recorded_utc": "2026-11-20T00:00:00Z", "manifest_sha256": "m0",
                 "transport_artifact": {"artifact_id": 88,
                                        "name": "site-cloud_cover_na",
                                        "run_head_sha": "h090"}},
            ],
            "last_deployment": None,
        }

    def _artifact(self, artifact_id, name="site-cloud_cover_na", run=100,
                  head="h100", size=100, created="2026-11-30T00:00:00Z"):
        return {"id": artifact_id, "name": name, "size": size,
                "created": created, "run_id": run, "head_sha": head}

    def _classify(self, artifact, state=None, now=None):
        return gradient_retention.plan(
            [artifact], state or self._state(), now or self.now)[0]

    def test_current_snapshot_retained_indefinitely(self):
        record = self._classify(self._artifact(22, run=200, head="h200"),
                                now=dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(record["status"], "current")
        self.assertFalse(record["eligible"])

    def test_pending_snapshot_retained(self):
        state = self._state()
        state["pending"] = {"run_id": "400", "state": "intent",
                            "products": {"cloud_cover_na": {}},
                            "transport_artifact": {"name": "site-cloud_cover_na"}}
        record = self._classify(self._artifact(77, run=400), state,
                                now=dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(record["status"], "pending")
        self.assertFalse(record["eligible"])

    def test_ambiguous_pending_snapshot_retained(self):
        state = self._state()
        state["pending"] = {"run_id": "400", "state": "ambiguous",
                            "products": {"cloud_cover_na": {}},
                            "transport_artifact": {"name": "site-cloud_cover_na"}}
        record = self._classify(self._artifact(77, run=400), state,
                                now=dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(record["status"], "pending")

    def test_failed_deployment_snapshot_retained(self):
        record = self._classify(self._artifact(88, run=90, head="h090"),
                                now=dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["eligible"])

    def test_superseded_immediately_eligible_under_zero_history(self):
        record = self._classify(self._artifact(11))
        self.assertEqual(record["status"], "superseded")
        self.assertTrue(record["eligible"])
        self.assertEqual(record["eligible_at"], "2026-12-10T00:00:00+00:00")

    def test_superseded_at_seven_days_is_eligible(self):
        record = self._classify(
            self._artifact(11),
            now=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))
        self.assertTrue(record["eligible"])

    def test_zero_history_clock_uses_superseding_deployment(self):
        # Eligibility is determined by the superseding successful deployment,
        # with no grace period once that deployment is recorded.
        record = self._classify(
            self._artifact(11, created="2026-11-01T00:00:00Z"))
        self.assertTrue(record["eligible"])
        self.assertEqual(record["superseding"]["recorded_utc"],
                         "2026-12-10T00:00:00+00:00")

    def test_per_gradient_isolation(self):
        wind = self._classify(self._artifact(33, name="site-wind_na", run=300,
                                            head="h300"))
        cloud = self._classify(self._artifact(11))
        self.assertEqual(wind["status"], "current")
        self.assertEqual(cloud["status"], "superseded")

    def test_unknown_artifact_retained(self):
        record = self._classify(self._artifact(44, run=150, head="h150"))
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["eligible"])

    def test_transport_artifact_excluded(self):
        record = self._classify(self._artifact(55, name="github-pages-cloud"))
        self.assertEqual(record["kind"], "transport")
        self.assertFalse(record["eligible"])

    def test_mismatched_source_identity_retained(self):
        record = self._classify(self._artifact(11, head="not-h100"))
        self.assertEqual(record["status"], "unknown")

    def test_stale_candidate_rejected_after_newer_deployment(self):
        records = [self._classify(
            self._artifact(11),
            now=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))]
        self.assertTrue(records[0]["eligible"])
        state = self._state()
        state["history"][1]["recorded_utc"] = "2026-12-20T00:00:00Z"
        deleted = []
        audit = gradient_retention.delete_eligible(
            records, deleted.append,
            lambda record: gradient_retention.plan(
                [self._artifact(11)], state,
                dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))[0])
        self.assertEqual(deleted, [])
        self.assertEqual(audit[0]["deletion"], "skipped")

    def test_state_change_between_plan_and_delete_revalidates(self):
        records = [self._classify(
            self._artifact(11),
            now=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))]
        changed = self._state()
        changed["deployed"]["cloud_cover_na"] = self._entry(
            "v9", 900, 100, "2026-12-18T00:00:00Z")
        deleted = []
        audit = gradient_retention.delete_eligible(
            records, deleted.append,
            lambda record: gradient_retention.plan(
                [self._artifact(11)], changed,
                dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))[0])
        self.assertEqual(deleted, [])
        self.assertEqual(audit[0]["deletion"], "skipped")

    def test_inventory_pagination_and_partial_failure(self):
        def fetch(page):
            if page == 3:
                raise RuntimeError("boom")
            return {"artifacts": [{"id": page * 100 + i} for i in range(100)]}
        result = gradient_retention.inventory(fetch)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["artifacts"]), 200)
        self.assertIn("boom", result["error"])

    def test_inventory_complete(self):
        def fetch(page):
            if page <= 2:
                return {"artifacts": [{"id": page * 100 + i} for i in range(100)]}
            return {"artifacts": [{"id": 999}]}
        result = gradient_retention.inventory(fetch)
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["artifacts"]), 201)

    def test_repeated_cleanup_is_idempotent(self):
        records = [self._classify(
            self._artifact(11),
            now=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))]
        deleted = []
        gradient_retention.delete_eligible(records, deleted.append,
                                           lambda record: record)
        second = gradient_retention.delete_eligible(
            records, deleted.append,
            lambda record: {"eligible": False, "reason": "artifact no longer exists"})
        self.assertEqual(deleted, [11])
        self.assertEqual(second[0]["deletion"], "skipped")

    def test_deletion_audit_is_accurate(self):
        records = [self._classify(
            self._artifact(11),
            now=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))]
        audit = gradient_retention.delete_eligible(records, lambda _id: None,
                                                   lambda record: record)
        entry = audit[0]
        for key in ("artifact_id", "name", "size", "gradient", "created",
                    "superseding", "eligible_at", "deletion"):
            self.assertIn(key, entry)
        self.assertEqual(entry["deletion"], "deleted")

    def test_delete_api_call_is_well_formed(self):
        status = gradient_retention.delete_artifact_api(
            self.base, "o/r", "token", 123)
        self.assertEqual(status, 204)
        self.assertEqual(self.server.deleted,
                         ["/repos/o/r/actions/artifacts/123"])

    def test_high_water_artifact_not_retained_under_zero_history(self):
        state = self._state()
        state["deployed"]["cloud_cover_na"] = self._entry(
            "v1", 100, 100, "2026-11-01T00:00:00Z")
        state["high_water"] = {"cloud_cover_na": self._entry(
            "v2", 200, 200, "2026-12-10T00:00:00Z")}
        record = self._classify(
            self._artifact(22, run=200, head="h200"), state,
            now=dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc))
        self.assertNotEqual(record["status"], "high_water")
        self.assertEqual(record["status"], "unknown")

    def test_gamefish_hyphen_name_resolves_to_underscore_family(self):
        state = {"deployed": {"gamefish_walleye": self._entry(
            "v", 10, 10, "2026-12-01T00:00:00Z")}, "history": []}
        record = self._classify(
            {"id": 1, "name": "site-gamefish-walleye", "size": 1,
             "created": "", "run_id": 10, "head_sha": "h"}, state)
        self.assertEqual(record["status"], "current")

    def test_cleanup_workflow_is_locked_and_enforced(self):
        text = (REPO / ".github" / "workflows" /
                "cleanup_artifacts.yml").read_text()
        self.assertIn("group: artifact-cleanup", text)
        self.assertIn("--mode sweep", text)
        self.assertIn("--confirm-delete", text)
        self.assertNotIn("upload-artifact", text)
        self.assertNotIn('default: "dry-run"', text)


class CleanupSafetyTests(_ServerTestCase):
    HEADER = ["id", "name", "size", "created", "expires", "expired",
              "digest", "run_id", "head_sha", "head_branch"]

    def setUp(self):
        super().setUp()
        self.state = self.root / "state.json"
        self.state.write_text(json.dumps(deployment_state.empty_state()))
        self.inventory = self.root / "artifacts.tsv"
        self.audit = self.root / "audit.jsonl"

    def _row(self, artifact_id, name="site-cloud_cover_na", size=100,
             run="10", head="h"):
        return [str(artifact_id), name, str(size), "2026-01-01T00:00:00Z", "",
                "False", "sha256:" + "a" * 64, run, head, "main"]

    def _write_inventory(self, rows, complete=True, written=None, total=None):
        self.inventory.write_text(
            "\t".join(self.HEADER) + "\n"
            + "\n".join("\t".join(r) for r in rows) + "\n")
        meta = {"schema": 1, "complete": complete,
                "total_count": len(rows) if total is None else total,
                "artifacts_written": len(rows) if written is None else written,
                "pages": 1, "error": None if complete else "API failure"}
        gradient_retention.inventory_meta_path(self.inventory).write_text(
            json.dumps(meta))

    def _delete(self, expected="sha1", current="sha1"):
        previous = os.environ.get("GITHUB_TOKEN")
        os.environ["GITHUB_TOKEN"] = "token"
        try:
            return gradient_retention.main([
                "delete", "--artifacts", str(self.inventory),
                "--state", str(self.state), "--audit", str(self.audit),
                "--confirm-delete", "--repo", "o/r",
                "--api-url", self.base,
                "--expected-state-sha", expected, "--state-sha", current])
        finally:
            if previous is None:
                os.environ.pop("GITHUB_TOKEN", None)
            else:
                os.environ["GITHUB_TOKEN"] = previous

    # ---- E: inventory completeness ----
    def test_complete_inventory_is_accepted(self):
        self._write_inventory([self._row(1)])
        self.assertEqual(len(gradient_retention.validate_inventory(self.inventory)), 1)

    def test_missing_metadata_is_refused(self):
        self._write_inventory([self._row(1)])
        gradient_retention.inventory_meta_path(self.inventory).unlink()
        with self.assertRaises(ValueError):
            gradient_retention.validate_inventory(self.inventory)

    def test_incomplete_metadata_is_refused(self):
        self._write_inventory([self._row(1)], complete=False)
        with self.assertRaises(ValueError):
            gradient_retention.validate_inventory(self.inventory)

    def test_truncated_inventory_is_refused(self):
        self._write_inventory([self._row(1)], written=2)
        with self.assertRaises(ValueError):
            gradient_retention.validate_inventory(self.inventory)

    def test_malformed_row_is_refused(self):
        self._write_inventory([self._row(1)])
        with open(self.inventory, "a") as stream:
            stream.write("not-a-row\n")
        with self.assertRaises(ValueError):
            gradient_retention.validate_inventory(self.inventory)

    def test_conflicting_duplicate_is_refused(self):
        self._write_inventory([self._row(1), self._row(1, name="site-other")])
        with self.assertRaises(ValueError):
            gradient_retention.validate_inventory(self.inventory)

    def test_identical_duplicate_is_deduplicated(self):
        self._write_inventory([self._row(1), self._row(1)])
        self.assertEqual(len(gradient_retention.validate_inventory(self.inventory)), 1)

    def test_partial_inventory_cannot_reach_deletion(self):
        self._write_inventory([self._row(1)], complete=False)
        self.assertEqual(self._delete(), 2)
        self.assertEqual(self.server.hits, {})

    def test_state_sha_mismatch_aborts_before_deletion(self):
        self._write_inventory([self._row(1)])
        self.assertEqual(self._delete(expected="old", current="new"), 2)
        self.assertEqual(self.server.hits, {})

    # ---- C: bounded retry/backoff ----
    def test_retry_honors_retry_after(self):
        self.server.routes["/retry"] = [
            (429, b"", "text/plain"),
            (200, b'{"ok": 1}', "application/json")]
        delays = []
        data = gradient_retention.api_request(
            self.base + "/retry", "token", sleep=delays.append)
        self.assertEqual(data, {"ok": 1})
        self.assertEqual(delays, [2.0])

    def test_retry_recovers_from_transient_5xx(self):
        self.server.routes["/flaky"] = [
            (500, b"", "text/plain"), (502, b"", "text/plain"),
            (200, b'{"ok": 2}', "application/json")]
        delays = []
        data = gradient_retention.api_request(
            self.base + "/flaky", "token", sleep=delays.append)
        self.assertEqual(data, {"ok": 2})
        self.assertEqual(delays, [1, 2])

    def test_exhausted_retries_raise_and_never_look_safe(self):
        self.server.routes["/down"] = [(503, b"", "text/plain")]
        with self.assertRaises(urllib.error.HTTPError):
            gradient_retention.api_request(
                self.base + "/down", "token", max_attempts=2,
                sleep=lambda _s: None)
        self.assertEqual(self.server.hits["/down"], 2)

    def test_permanent_error_is_not_retried(self):
        self.server.routes["/forbidden"] = [(403, b"", "text/plain")]
        delays = []
        with self.assertRaises(urllib.error.HTTPError):
            gradient_retention.api_request(
                self.base + "/forbidden", "token", sleep=delays.append)
        self.assertEqual(self.server.hits["/forbidden"], 1)
        self.assertEqual(delays, [])

    # ---- B: crash-resilient audit ----
    def _eligible(self, artifact_id):
        return {"eligible": True, "artifact_id": artifact_id,
                "name": "site-cloud_cover_na", "size": 1,
                "gradient": "cloud_cover_na", "created": "",
                "superseding": None, "eligible_at": ""}

    def test_audit_records_are_flushed_before_crash(self):
        path = self.root / "audit.jsonl"
        stream = open(path, "a")

        def sink(entry):
            stream.write(json.dumps(entry) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if entry["deletion"] == "deleted":
                raise SystemExit("runner killed")

        with self.assertRaises(SystemExit):
            gradient_retention.delete_eligible(
                [self._eligible(1)], lambda _id: None, lambda r: r,
                audit_sink=sink)
        stream.close()
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([line["deletion"] for line in lines],
                         ["attempted", "deleted"])

    def test_audit_write_failure_blocks_further_deletions(self):
        deleted = []

        def sink(entry):
            if entry["deletion"] == "deleted":
                raise OSError("disk full")

        with self.assertRaises(RuntimeError):
            gradient_retention.delete_eligible(
                [self._eligible(1), self._eligible(2)], deleted.append,
                lambda r: r, audit_sink=sink)
        self.assertEqual(deleted, [1])

    # ---- D: narrowed classification ----
    def test_unknown_site_family_is_retained(self):
        record = gradient_retention.classify(
            {"id": 1, "name": "site-leaf-debug", "size": 10}, {},
            dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc))
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["eligible"])

    def test_malformed_gradient_names_are_not_gradient_snapshots(self):
        for name in ("site-", "site-Cloud_Cover", "site--bad", "site-a/b"):
            self.assertEqual(gradient_retention.artifact_kind(name), "other", name)

    # ---- A: lock placement ----
    def test_cleanup_sweep_runs_outside_publish_lock(self):
        text = (REPO / ".github" / "workflows" /
                "cleanup_artifacts.yml").read_text()
        self.assertEqual(text.count("group: artifact-cleanup"), 1)
        self.assertNotIn("group: pages-publish", text)
        self.assertIn("--mode sweep", text)

    def test_cleanup_scheduled_runs_enforce_zero_history(self):
        text = (REPO / ".github" / "workflows" /
                "cleanup_artifacts.yml").read_text()
        self.assertIn("schedule:", text)
        self.assertIn("--mode sweep", text)
        self.assertIn("--confirm-delete", text)

    def test_cleanup_writes_audit_without_uploading_history(self):
        text = (REPO / ".github" / "workflows" /
                "cleanup_artifacts.yml").read_text()
        self.assertIn("--audit", text)
        self.assertNotIn("upload-artifact", text)


class ActionPinningTests(unittest.TestCase):
    SHA_RE = re.compile(r"^[0-9a-f]{40}$")

    @classmethod
    def violations(cls, text):
        problems = []
        for line in text.splitlines():
            match = re.search(r"uses:\s*(\S+)", line)
            if not match:
                continue
            ref = match.group(1)
            if ref.startswith("./"):
                continue  # local action or local reusable workflow
            if ref.startswith("docker://"):
                problems.append((ref, "docker action is not pinned"))
                continue
            if "@" not in ref:
                problems.append((ref, "no ref"))
                continue
            target, version = ref.rsplit("@", 1)
            if not cls.SHA_RE.match(version):
                problems.append((ref, "not a 40-character commit SHA"))
        return problems

    def test_every_workflow_action_is_pinned(self):
        for path in sorted((REPO / ".github" / "workflows").glob("*.yml")):
            self.assertEqual(self.violations(path.read_text()), [], path.name)

    def test_checker_rejects_unpinned_and_malformed(self):
        self.assertTrue(self.violations("      - uses: actions/checkout@v7\n"))
        self.assertTrue(self.violations("      - uses: actions/checkout@1234abcd\n"))
        self.assertTrue(self.violations(
            "      - uses: actions/checkout@Z" + "a" * 39 + "\n"))

    def test_checker_accepts_pinned_and_local(self):
        self.assertFalse(self.violations(
            "      - uses: actions/checkout@" + "a" * 40 + " # v7\n"))
        self.assertFalse(self.violations(
            "      - uses: ./.github/actions/local\n"))
        self.assertFalse(self.violations(
            "      - uses: owner/repo/.github/workflows/x.yml@" + "b" * 40 + "\n"))


class LiveSiteVerifierTests(_ServerTestCase):
    def setUp(self):
        super().setUp()
        self.site = self.root / "site"
        self.files = {
            "a/current.png": make_png(),
            "a/metadata.json": json.dumps(META).encode(),
            "kml/x.kml": b'<kml xmlns="http://www.opengis.net/kml/2.2"><Document/></kml>',
            "index.html": b"<html>ok</html>",
            ".nojekyll": b"",
        }
        for rel, data in self.files.items():
            path = self.site / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.server.routes["/" + rel] = (200, data, "text/plain")
        self.manifest, self.sha = deployment_state.payload_manifest(self.site)
        self.state_path = self.root / "state.json"
        state = deployment_state.empty_state()
        state["last_payload"] = {"manifest_sha256": self.sha, "commit": "abc"}
        self.state_path.write_text(json.dumps(state))

    def _route(self, rel, body, status=200):
        self.server.routes["/" + rel] = (status, body, "text/plain")

    def _verify(self, **overrides):
        return verify_live_site.verify(
            self.base, self.site, self.state_path,
            sleep=lambda _s: None, **overrides)

    def _status(self, report, rel):
        return next(a["status"] for a in report["assets"] if a["path"] == rel)

    def test_complete_valid_site_passes(self):
        report = self._verify()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["summary"], {"not_applicable": 1, "ok": 4})
        self.assertEqual(report["served_asset_count"], 4)

    def test_nojekyll_artifact_entry_is_valid_and_zero_byte(self):
        entry = next(e for e in self.manifest["files"] if e["path"] == ".nojekyll")
        self.assertEqual(entry["bytes"], 0)
        self.assertEqual(entry["sha256"], hashlib.sha256(b"").hexdigest())

    def test_nojekyll_404_is_not_applicable(self):
        del self.server.routes["/.nojekyll"]
        report = self._verify()
        self.assertTrue(report["ok"], report)
        self.assertEqual(self._status(report, ".nojekyll"), "not_applicable")
        self.assertEqual(report["served_asset_count"], 4)

    def test_identity_accepts_artifact_that_omits_nojekyll(self):
        # upload-pages-artifact drops the zero-byte marker, so the staged
        # payload lacks it while the recorded manifest counted it from the
        # repository tree. Identity must still hold via the documented
        # reconstruction -- and every other file stays exactly verified.
        (self.site / ".nojekyll").unlink()
        del self.server.routes["/.nojekyll"]
        report = self._verify()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["identity_failures"], [])

    def test_identity_still_rejects_genuine_content_mismatch(self):
        (self.site / "index.html").write_bytes(b"<html>tampered</html>")
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertTrue(report["identity_failures"])

    def test_missing_ordinary_asset_is_still_missing(self):
        del self.server.routes["/kml/x.kml"]
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertEqual(self._status(report, "kml/x.kml"), "missing")

    def test_zero_byte_ordinary_asset_is_not_exempted(self):
        self._route("a/current.png", b"")
        report = self._verify()
        self.assertEqual(self._status(report, "a/current.png"), "zero_byte")

    def test_ordinary_asset_gets_full_byte_and_hash_verification(self):
        report = self._verify()
        record = next(a for a in report["assets"] if a["path"] == "index.html")
        self.assertEqual(record["actual_bytes"], len(self.files["index.html"]))
        self.assertEqual(record["actual_sha256"],
                         hashlib.sha256(self.files["index.html"]).hexdigest())

    def test_live_verifier_uses_content_addressed_cache_bypass(self):
        expected = next(e for e in self.manifest["files"]
                        if e["path"] == "index.html")
        captured = {}

        def fake_fetch(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers", {})
            return 200, {"Content-Type": "text/html"}, self.files["index.html"]

        record = verify_live_site.verify_asset(
            self.base, expected, fetch=fake_fetch, sleep=lambda _s: None)
        self.assertEqual(record["status"], "ok")
        self.assertIn("__live_verify=" + expected["sha256"], captured["url"])
        self.assertEqual(captured["headers"].get("Cache-Control"), "no-cache")
        self.assertEqual(captured["headers"].get("Pragma"), "no-cache")

    def test_control_file_is_reported_as_a_note_not_failure(self):
        note = verify_live_site.asset_line(
            {"path": ".nojekyll", "status": "not_applicable", "reason": "control"})
        self.assertTrue(note.startswith("NOTE .nojekyll"), note)
        failure = verify_live_site.asset_line(
            {"path": "a.png", "status": "missing", "reason": "HTTP 404"})
        self.assertTrue(failure.startswith("FAIL a.png"), failure)

    def test_nested_nojekyll_is_an_ordinary_asset(self):
        nested = self.site / "nested"
        nested.mkdir()
        (nested / ".nojekyll").write_bytes(b"")
        _, sha = deployment_state.payload_manifest(self.site)
        state = json.loads(self.state_path.read_text())
        state["last_payload"]["manifest_sha256"] = sha
        self.state_path.write_text(json.dumps(state))
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertEqual(self._status(report, "nested/.nojekyll"), "missing")

    def test_root_nojekyll_with_nonempty_200_body_is_malformed(self):
        self._route(".nojekyll", b"x")
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertEqual(self._status(report, ".nojekyll"), "malformed")

    def test_nonempty_nojekyll_manifest_entry_is_rejected(self):
        (self.site / ".nojekyll").write_bytes(b"x")
        _, sha = deployment_state.payload_manifest(self.site)
        state = json.loads(self.state_path.read_text())
        state["last_payload"]["manifest_sha256"] = sha
        self.state_path.write_text(json.dumps(state))
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertEqual(self._status(report, ".nojekyll"), "malformed")

    def test_zero_byte_response_fails(self):
        self._route("a/current.png", b"")
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertEqual(self._status(report, "a/current.png"), "zero_byte")

    def test_truncated_response_fails(self):
        self._route("a/current.png", self.files["a/current.png"][:10])
        report = self._verify()
        self.assertEqual(self._status(report, "a/current.png"), "truncated")

    def test_correct_length_wrong_hash_fails(self):
        self._route("index.html", b"<html>no</html>")
        report = self._verify()
        self.assertEqual(self._status(report, "index.html"), "hash_mismatch")

    def test_missing_asset_fails(self):
        del self.server.routes["/kml/x.kml"]
        report = self._verify()
        self.assertEqual(self._status(report, "kml/x.kml"), "missing")

    def test_html_error_page_with_200_fails(self):
        self._route("a/current.png", b"<!DOCTYPE html><html>error</html>")
        report = self._verify()
        self.assertEqual(self._status(report, "a/current.png"), "html_error")

    def test_malformed_png_fails(self):
        damaged = bytearray(self.files["a/current.png"])
        damaged[-20] ^= 0xFF
        self._route("a/current.png", bytes(damaged))
        report = self._verify()
        self.assertEqual(self._status(report, "a/current.png"), "malformed")

    def test_malformed_kml_fails(self):
        broken = self.files["kml/x.kml"].replace(b"</kml>", b"</kmX>")
        self.assertNotEqual(broken, self.files["kml/x.kml"])
        self._route("kml/x.kml", broken)
        report = self._verify()
        self.assertEqual(self._status(report, "kml/x.kml"), "malformed")

    def test_malformed_json_fails(self):
        broken = self.files["a/metadata.json"].replace(b'"product"', b'"producX"', 1)
        self._route("a/metadata.json", broken)
        report = self._verify()
        self.assertEqual(self._status(report, "a/metadata.json"), "malformed")

    def test_extra_served_asset_is_reported(self):
        listing = self.root / "served.txt"
        listing.write_text("\n".join(sorted(
            list(self.files) + ["extra/unexpected.txt"])) + "\n")
        report = self._verify(live_paths=listing)
        self.assertFalse(report["ok"])
        self.assertEqual(report["extras"], ["extra/unexpected.txt"])

    def test_429_is_retried(self):
        self.server.routes["/index.html"] = [
            (429, b"", "text/plain"),
            (200, self.files["index.html"], "text/html")]
        report = self._verify()
        self.assertEqual(self._status(report, "index.html"), "ok")

    def test_5xx_exhausted_fails(self):
        self.server.routes["/index.html"] = [(500, b"", "text/plain")]
        report = self._verify(max_attempts=2)
        self.assertEqual(self._status(report, "index.html"), "http_error")

    def test_connection_failure_fails(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        server.server_close()
        record = verify_live_site.verify_asset(
            f"http://127.0.0.1:{port}", {"path": "x.png", "bytes": 1,
                                        "sha256": "0" * 64},
            max_attempts=1, sleep=lambda _s: None)
        self.assertEqual(record["status"], "http_error")

    def test_range_probe_semantics(self):
        self.server.ranges["/a/current.png"] = "ok"
        result = verify_live_site.probe_asset(
            self.base, "a/current.png", sleep=lambda _s: None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "range")
        self.assertEqual(result["total"], len(self.files["a/current.png"]))

    def test_unsatisfied_range_is_not_success(self):
        self.server.ranges["/a/current.png"] = "unsat"
        result = verify_live_site.probe_asset(
            self.base, "a/current.png", sleep=lambda _s: None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mode"], "unsatisfied")

    def test_range_ignored_by_server_is_still_valid_delivery(self):
        result = verify_live_site.probe_asset(
            self.base, "a/current.png", sleep=lambda _s: None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "full")

    def test_manifest_hash_mismatch_blocks(self):
        state = json.loads(self.state_path.read_text())
        state["last_payload"]["manifest_sha256"] = "0" * 64
        self.state_path.write_text(json.dumps(state))
        report = self._verify()
        self.assertFalse(report["ok"])
        self.assertTrue(report["identity_failures"])

    def test_pending_or_ambiguous_intent_blocks(self):
        for pending in ({"state": "intent"}, {"state": "ambiguous"}):
            state = json.loads(self.state_path.read_text())
            state["pending"] = pending
            self.state_path.write_text(json.dumps(state))
            report = self._verify()
            self.assertFalse(report["ok"])
            self.assertTrue(any("pending" in f for f in report["identity_failures"]))

    def test_source_commit_mismatch_blocks(self):
        report = self._verify(source_commit="different")
        self.assertFalse(report["ok"])
        self.assertTrue(report["identity_failures"])


class WorkflowArtifactIdentityEnvTests(unittest.TestCase):
    """Every workflow invocation of the identity step must receive the token
    and repository from the workflow environment, not from the runner."""

    TOKEN = "GITHUB_TOKEN: ${{ github.token }}"
    REPO_EXPR = "GITHUB_REPOSITORY: ${{ github.repository }}"

    @staticmethod
    def blocks(text):
        blocks, current = [], []
        for line in text.splitlines():
            if re.match(r"^      - ", line) and current:
                blocks.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current))
        return blocks

    @classmethod
    def violations(cls, text):
        bad = []
        for block in cls.blocks(text):
            if "deploy_state_artifact.sh" not in block:
                continue
            match = re.search(r"- name: (.+)", block)
            name = match.group(1) if match else "(unnamed)"
            if cls.TOKEN not in block:
                bad.append((name, "GITHUB_TOKEN"))
            if cls.REPO_EXPR not in block:
                bad.append((name, "GITHUB_REPOSITORY"))
        return bad

    def test_every_publishing_identity_step_receives_token_and_repo(self):
        total = 0
        for path in sorted((REPO / ".github" / "workflows").glob("*.yml")):
            text = path.read_text()
            self.assertEqual(self.violations(text), [], path.name)
            total += sum(1 for block in self.blocks(text)
                         if "deploy_state_artifact.sh" in block)
        # One identity step in each artifact-deploying workflow: the full
        # publisher, the fast-lane publisher, the deployment-only recovery
        # workflow, and the artifact-only recovery workflow.
        self.assertEqual(total, 4)
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml", "deploy_artifact_only.yml"):
            text = (REPO / ".github" / "workflows" / name).read_text()
            steps = [block for block in self.blocks(text)
                     if "deploy_state_artifact.sh" in block]
            self.assertEqual(len(steps), 1, name)
            self.assertIn("RUN_HEAD_SHA: ${{ github.sha }}", steps[0], name)
        for name in ("update_environment.yml", "update_fast_live.yml"):
            text = (REPO / ".github" / "workflows" / name).read_text()
            step = next(block for block in self.blocks(text)
                        if "deploy_state_artifact.sh" in block)
            self.assertIn("COMMIT: ${{ github.sha }}", step, name)

    def test_checker_detects_missing_token(self):
        text = (REPO / ".github" / "workflows" / "deploy_pages_only.yml").read_text()
        identity = next(block for block in self.blocks(text)
                        if "deploy_state_artifact.sh" in block)
        self.assertTrue(self.violations(
            text.replace(identity, identity.replace(self.TOKEN, "", 1), 1)))

    def test_checker_detects_missing_repository(self):
        text = (REPO / ".github" / "workflows" / "update_environment.yml").read_text()
        self.assertTrue(self.violations(text.replace(self.REPO_EXPR, "", 1)))

    def test_cleanup_workflow_still_passes_token(self):
        text = (REPO / ".github" / "workflows" / "cleanup_artifacts.yml").read_text()
        self.assertIn("GITHUB_TOKEN: ${{ github.token }}", text)


class CleanupRunGuardTests(unittest.TestCase):
    """Active-run protection and cleanup/publishing lock isolation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = self.root / "site"
        directory = self.site / "cloud_cover_na"
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps(
            dict(META, product="cloud_cover_na", source_version="v2",
                 processing_time_utc="2026-12-13 08:00 PM EST")))
        (directory / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (directory / "legend.png").write_bytes(make_png())
        products = publish_ledger.capture(self.site)
        self.state = {"deployed": products, "high_water": products,
                      "pending": None, "history": []}
        self.record = {"eligible": True, "artifact_id": 11, "run_id": "100",
                       "name": "site-cloud_cover_na", "size": 100,
                       "gradient": "cloud_cover_na", "created": "",
                       "superseding": None, "eligible_at": ""}
        self.fresh = {"id": 11, "name": "site-cloud_cover_na",
                      "size_in_bytes": 100,
                      "workflow_run": {"id": 100, "head_sha": "h100"}}

    def _revalidate(self, run_status="completed", fresh=None, run_raises=False):
        def fetch_run(_run_id):
            if run_raises:
                raise RuntimeError("api down")
            return {"status": run_status}
        return gradient_retention.revalidate_candidate(
            self.record,
            fetch_artifact=lambda _id: self.fresh if fresh is None else fresh,
            fetch_run=fetch_run,
            load_state=lambda: self.state,
            now=dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc))

    def test_active_and_queued_runs_are_protected(self):
        for status in ("queued", "in_progress", "waiting", "requested",
                       "pending", None):
            ok, _, reason = gradient_retention.check_run_status(
                "100", lambda _id, s=status: {"status": s})
            self.assertFalse(ok, status)
            self.assertIn("nonterminal", reason)

    def test_completed_run_proceeds(self):
        ok, status, _ = gradient_retention.check_run_status(
            "100", lambda _id: {"status": "completed"})
        self.assertTrue(ok)
        self.assertEqual(status, "completed")

    def test_run_lookup_failure_is_protected(self):
        def boom(_run_id):
            raise RuntimeError("api down")
        ok, status, reason = gradient_retention.check_run_status("100", boom)
        self.assertFalse(ok)
        self.assertIsNone(status)
        self.assertIn("lookup failed", reason)

    def test_missing_or_malformed_run_id_is_protected(self):
        self.assertFalse(gradient_retention.check_run_status(
            None, lambda _id: {"status": "completed"})[0])
        self.assertFalse(gradient_retention.check_run_status(
            "100", lambda _id: "not-a-dict")[0])

    def test_ownership_mismatch_is_protected(self):
        result = self._revalidate(fresh=dict(
            self.fresh, workflow_run={"id": 999, "head_sha": "h100"}))
        self.assertFalse(result["eligible"])
        self.assertIn("ownership", result["reason"])

    def test_nonterminal_run_is_protected_before_lineage(self):
        result = self._revalidate(run_status="in_progress")
        self.assertFalse(result["eligible"])
        self.assertIn("nonterminal", result["reason"])
        self.assertFalse(result["run_status_verified"])

    def test_completed_run_reaches_lineage_checks(self):
        result = self._revalidate()
        self.assertTrue(result["run_status_verified"])
        self.assertEqual(result["run_status"], "completed")

    def test_identity_change_before_delete_prevents_deletion(self):
        changed = dict(self.fresh, name="site-unrelated")
        result = self._revalidate(fresh=changed)
        self.assertFalse(result["eligible"])

    def test_audit_records_run_status_attempt_and_outcome(self):
        entries = []
        gradient_retention.delete_eligible(
            [self.record], lambda _id: None,
            lambda record: {"eligible": True, "run_status": "completed",
                            "run_status_verified": True},
            audit_sink=entries.append)
        self.assertEqual([e["deletion"] for e in entries],
                         ["attempted", "deleted"])
        for entry in entries:
            self.assertEqual(entry["owning_run_id"], "100")
            self.assertEqual(entry["run_status"], "completed")
            self.assertTrue(entry["run_status_verified"])

    def test_cleanup_uses_dedicated_group(self):
        text = (REPO / ".github" / "workflows" /
                "cleanup_artifacts.yml").read_text()
        self.assertEqual(text.count("group: artifact-cleanup"), 1)
        self.assertNotIn("group: pages-publish", text)

    def test_publishers_keep_the_shared_group(self):
        for name in ("deploy_pages_only.yml", "update_environment.yml",
                     "update_fast_live.yml"):
            text = (REPO / ".github" / "workflows" / name).read_text()
            self.assertIn("group: pages-publish", text, name)


class PagesRecoverySyncTests(_ServerTestCase):
    def setUp(self):
        super().setUp()
        self.origin = self.root / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(self.origin)], check=True)
        self.work = self.root / "work"
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@t")):
            subprocess.run(["git", "-C", str(self.work), "config", key, value], check=True)
        (self.work / "f.txt").write_text("1")
        subprocess.run(["git", "-C", str(self.work), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.work), "commit", "-qm", "c1"], check=True)
        self.c1 = self._git("rev-parse", "HEAD")
        (self.work / "f.txt").write_text("2")
        subprocess.run(["git", "-C", str(self.work), "commit", "-qam", "c2"], check=True)
        self.c2 = self._git("rev-parse", "HEAD")
        subprocess.run(["git", "-C", str(self.work), "remote", "add", "origin",
                        str(self.origin)], check=True)
        # git init may default to master on the runner; the tests use main.
        subprocess.run(["git", "-C", str(self.work), "branch", "-M", "main"],
                       check=True)
        subprocess.run(["git", "-C", str(self.work), "push", "-q", "origin",
                        "main"], check=True)
        subprocess.run(["git", "-C", str(self.work), "push", "-q", "origin",
                        f"{self.c1}:refs/heads/pages-recovery"], check=True)

    def _git(self, *args):
        return subprocess.run(["git", "-C", str(self.work), *args],
                              capture_output=True, text=True,
                              check=True).stdout.strip()

    def _remote(self, ref):
        return subprocess.run(["git", "-C", str(self.origin), "rev-parse", ref],
                              capture_output=True, text=True,
                              check=True).stdout.strip()

    def _cli(self, *extra):
        return subprocess.run(
            [sys.executable, str(REPO / "scripts" / "sync_pages_recovery.py"),
             "--remote", "origin", "--target-ref", "refs/heads/main",
             "--sync-ref", "refs/heads/pages-recovery",
             "--ancestry", "local", *extra],
            cwd=self.work, capture_output=True, text=True)

    def test_decide(self):
        self.assertEqual(sync_pages_recovery.decide(
            "b", "a", "ahead")[0], "fast-forward")
        self.assertEqual(sync_pages_recovery.decide("a", "a", None)[0], "already")
        self.assertEqual(sync_pages_recovery.decide("b", "a", "diverged")[0], "refuse")
        self.assertEqual(sync_pages_recovery.decide(None, "a", None)[0], "invalid")

    def test_real_fast_forward(self):
        result = self._cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._remote("refs/heads/pages-recovery"),
                         self._remote("refs/heads/main"))

    def test_already_synchronized(self):
        self._cli()
        result = self._cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_non_fast_forward_divergence_refused(self):
        subprocess.run(["git", "-C", str(self.work), "checkout", "-q", self.c1],
                       check=True)
        (self.work / "f.txt").write_text("diverged")
        subprocess.run(["git", "-C", str(self.work), "commit", "-qam", "d1"],
                       check=True)
        divergent = self._git("rev-parse", "HEAD")
        subprocess.run(["git", "-C", str(self.work), "push", "-q", "origin",
                        f"{divergent}:refs/heads/pages-recovery"], check=True)
        result = self._cli()
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertEqual(self._remote("refs/heads/pages-recovery"), divergent)

    def test_missing_target_ref_is_invalid(self):
        result = self._cli("--target-ref", "refs/heads/absent")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_unreachable_remote_is_invalid(self):
        result = self._cli("--remote", str(self.root / "nope.git"))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def _sync(self, reads, push, relation=None):
        sequence = list(reads)
        def shas_fn(*_args):
            return sequence.pop(0) if len(sequence) > 1 else sequence[0]
        return sync_pages_recovery.sync(
            "origin", "refs/heads/main", "refs/heads/pages-recovery",
            relation or (lambda _s, _t: "ahead"),
            shas_fn=shas_fn, push_fn=push, log=lambda _m: None)

    def test_main_advancing_before_push_replans(self):
        pushed = []
        self.assertEqual(self._sync(
            [("b1", "a"), ("b2", "a"), ("b2", "a"), ("b2", "a")],
            pushed.append), 0)
        self.assertEqual(pushed, ["b2"])

    def test_sync_advancing_before_push_refuses(self):
        pushed = []
        self.assertEqual(self._sync(
            [("b1", "a"), ("b1", "c"), ("b1", "c")], pushed.append,
            relation=lambda s, t: "ahead" if (s, t) == ("a", "b1") else "diverged"), 3)
        self.assertEqual(pushed, [])

    def test_push_rejection_retries(self):
        pushed = []
        def push(sha):
            pushed.append(sha)
            if len(pushed) == 1:
                raise RuntimeError("non-fast-forward")
        self.assertEqual(self._sync([("b1", "a")], push), 0)
        self.assertEqual(pushed, ["b1", "b1"])

    def test_read_failure_stops(self):
        def shas_fn(*_args):
            raise RuntimeError("api down")
        self.assertEqual(sync_pages_recovery.sync(
            "origin", "refs/heads/main", "refs/heads/pages-recovery",
            lambda _s, _t: "ahead", shas_fn=shas_fn,
            push_fn=lambda _sha: None, log=lambda _m: None), 2)

    def _patch_route(self, status=200, sha="b1"):
        body = (json.dumps({"object": {"sha": sha}}).encode()
                if status == 200 else b'{"message": "Reference update failed"}')
        self.server.routes["/repos/o/r/git/refs/heads/pages-recovery"] = (
            status, body, "application/json")

    def test_api_update_sends_force_false(self):
        self._patch_route()
        self.assertEqual(sync_pages_recovery.api_update_ref(
            self.base, "o/r", "token", "refs/heads/pages-recovery", "b1"), "b1")
        self.assertEqual(json.loads(self.server.patch_bodies[-1]),
                         {"sha": "b1", "force": False})

    def test_api_non_fast_forward_is_rejected(self):
        self._patch_route(status=422)
        with self.assertRaises(sync_pages_recovery.RefUpdateRejected):
            sync_pages_recovery.api_update_ref(
                self.base, "o/r", "token", "refs/heads/pages-recovery", "b1")

    def test_api_transient_failure_retries(self):
        self.server.routes["/repos/o/r/git/refs/heads/pages-recovery"] = [
            (429, b"", "application/json"),
            (200, json.dumps({"object": {"sha": "b1"}}).encode(),
             "application/json")]
        delays = []
        self.assertEqual(sync_pages_recovery.api_update_ref(
            self.base, "o/r", "token", "refs/heads/pages-recovery", "b1",
            sleep=delays.append), "b1")
        self.assertEqual(delays, [2.0])

    def test_api_permanent_failure_does_not_retry(self):
        self._patch_route(status=403)
        with self.assertRaises(RuntimeError):
            sync_pages_recovery.api_update_ref(
                self.base, "o/r", "token", "refs/heads/pages-recovery", "b1",
                sleep=lambda _s: None)
        self.assertEqual(
            self.server.hits["/repos/o/r/git/refs/heads/pages-recovery"], 1)

    def test_api_exhausted_retries_raise(self):
        self._patch_route(status=503)
        with self.assertRaises(urllib.error.HTTPError):
            sync_pages_recovery.api_update_ref(
                self.base, "o/r", "token", "refs/heads/pages-recovery", "b1",
                max_attempts=2, sleep=lambda _s: None)

    def test_sync_refuses_on_api_rejection(self):
        def push(_sha):
            raise sync_pages_recovery.RefUpdateRejected("422")
        self.assertEqual(sync_pages_recovery.sync(
            "origin", "refs/heads/main", "refs/heads/pages-recovery",
            lambda _s, _t: "ahead",
            shas_fn=lambda *_: ("b1", "a"), push_fn=push,
            log=lambda _m: None), 3)

    def test_post_update_later_fast_forward_is_accepted(self):
        reads = [("b1", "a"), ("b1", "a"), ("b1", "c")]
        def shas_fn(*_args):
            return reads.pop(0)
        relation = lambda s, t: "ahead" if (s, t) in {("a", "b1"), ("b1", "c")} else "diverged"
        self.assertEqual(sync_pages_recovery.sync(
            "origin", "refs/heads/main", "refs/heads/pages-recovery",
            relation, shas_fn=shas_fn, push_fn=lambda _s: None,
            log=lambda _m: None), 0)

    def test_post_update_unexpected_state_fails(self):
        reads = [("b1", "a"), ("b1", "a"), ("b1", "x")]
        def shas_fn(*_args):
            return reads.pop(0)
        relation = lambda s, t: "ahead" if (s, t) == ("a", "b1") else "diverged"
        self.assertEqual(sync_pages_recovery.sync(
            "origin", "refs/heads/main", "refs/heads/pages-recovery",
            relation, shas_fn=shas_fn, push_fn=lambda _s: None,
            log=lambda _m: None), 5)

    # ---- workflow static checks ----
    def _workflow(self):
        return (REPO / ".github" / "workflows" /
                "sync-pages-recovery.yml").read_text()

    def test_workflow_trigger_permissions_and_lock(self):
        text = self._workflow()
        self.assertIn("branches: [main]", text)
        self.assertIn("contents: write", text)
        self.assertIn("group: pages-recovery-sync", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("--update api", text)
        self.assertNotIn("git push", text)

    def test_workflow_cannot_deploy_or_modify_main(self):
        text = self._workflow()
        for forbidden in ("deploy-pages", "upload-pages-artifact",
                          "configure-pages", "pages: write", "id-token: write",
                          "git push origin main", "refs/heads/main:"):
            self.assertNotIn(forbidden, text, forbidden)

    def test_script_has_no_force_or_destructive_push(self):
        text = (REPO / "scripts" / "sync_pages_recovery.py").read_text()
        for forbidden in ("--force", "push --delete", "reset --hard",
                          "update-ref", '"+"', '"force": True', "force=true"):
            self.assertNotIn(forbidden, text, forbidden)
        self.assertIn('"force": False', text)


class PublisherSourceRefTests(unittest.TestCase):
    WORKFLOWS = ("update_environment.yml", "update_fast_live.yml")

    @staticmethod
    def checkout_blocks(text):
        lines = text.splitlines()
        blocks = []
        for i, line in enumerate(lines):
            if "actions/checkout@" not in line:
                continue
            block = []
            for j in range(i + 1, len(lines)):
                if lines[j].lstrip().startswith("- "):
                    break
                block.append(lines[j])
            blocks.append("\n".join(block))
        return blocks

    def _text(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_publish_checkout_uses_pages_recovery_and_other_jobs_use_main(self):
        for name, publish_job in (("update_environment.yml", "publish"),
                                  ("update_fast_live.yml", "persist")):
            text = self._text(name)
            jobs = DispatchForwardingWorkflowTests.jobs(text)
            publish_blocks = self.checkout_blocks(jobs[publish_job])
            self.assertEqual(len(publish_blocks), 1, name)
            # The publishing jobs read trusted tooling and baseline site
            # content from pages-recovery; they never commit to Git.
            self.assertIn("ref: pages-recovery", publish_blocks[0], name)
            self.assertNotIn("ref: main", publish_blocks[0], name)
            main_checkouts = 0
            for job, body in jobs.items():
                if job == publish_job:
                    continue
                for block in self.checkout_blocks(body):
                    self.assertIn("ref: main", block, f"{name}:{job}")
                    main_checkouts += 1
            self.assertGreater(main_checkouts, 0, name)

    def test_publish_jobs_keep_authorization_and_environment(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self._text(name)
            self.assertEqual(
                len(re.findall(r"^\s{6}name: github-pages$", text, re.M)), 1, name)
            # The publisher and its zero-history cleanup share the same lock.
            self.assertGreaterEqual(text.count("group: pages-publish"), 1, name)
            self.assertEqual(text.count("deploy_pages_unique.py"), 1, name)
            self.assertEqual(text.count("pages: write"), 1, name)
            self.assertEqual(text.count("id-token: write"), 1, name)

    def test_pages_deployments_use_unique_state_commit_versions(self):
        helper = (REPO / "scripts" / "deploy_pages_unique.py").read_text()
        self.assertIn('"pages_build_version": build_version', helper)
        self.assertIn('BUILD_VERSION_FILE', helper)
        self.assertIn('re.fullmatch(r"[0-9a-f]{40}", build_version)', helper)
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml", "deploy_artifact_only.yml"):
            text = self._text(name)
            self.assertIn("deploy_pages_unique.py", text, name)
            self.assertIn("BUILD_VERSION_FILE:", text, name)
            self.assertIn("deployment_state.sha", text, name)
            self.assertIn(
                "ARTIFACT_ID: ${{ steps.pages_artifact.outputs.artifact_id }}",
                text, name)
            self.assertNotIn("actions/deploy-pages@", text, name)

    def test_publisher_inputs_unchanged(self):
        self.assertIn("product:", self._text("update_environment.yml"))
        self.assertIn("force_cloud:", self._text("update_fast_live.yml"))

    def test_no_unintended_publishing_workflow_added(self):
        names = {path.name for path in
                 (REPO / ".github" / "workflows").glob("*.yml")}
        self.assertEqual(names, {
            "cleanup_artifacts.yml", "deploy_pages_only.yml",
            "update_environment.yml", "update_fast_live.yml",
            "validate_pipeline.yml", "sync-pages-recovery.yml",
            # Isolated migration verification: dispatch-only, read-only
            # (contents: read + actions: read), never deploys or commits.
            "shadow_payload_audit.yml",
            # Artifact-mode recovery: dispatch-only, deploys a retained
            # payload artifact and writes only the deployment-state ref.
            "deploy_artifact_only.yml",
            # Storage monitor: scheduled measurement only; protective sweep
            # uses the verified-replacement cleanup, never deletes directly.
            "storage_monitor.yml"})


class ValidateOutputsSiteArgumentTests(unittest.TestCase):
    def test_explicit_site_argument_is_honored(self):
        import contextlib
        import io
        import sys as _sys
        _sys.path.insert(0, str(REPO / "scripts"))
        import validate_outputs
        with tempfile.TemporaryDirectory() as tmp:
            saved = (validate_outputs.SITE_DIR, validate_outputs.REPO_ROOT)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = validate_outputs.main(["--site", tmp, "--repo-root", tmp])
            finally:
                (validate_outputs.SITE_DIR,
                 validate_outputs.REPO_ROOT) = saved
            output = buf.getvalue()
            self.assertEqual(rc, 1)
            self.assertIn(tmp, output)
            self.assertNotIn(str(REPO / "site"), output)


class DispatchForwardingTests(_ServerTestCase):
    def setUp(self):
        super().setUp()
        self.logs = []
        self.server.routes["/repos/o/r/git/ref/heads/main"] = (
            200, json.dumps({"object": {"sha": "aaa"}}).encode(), "application/json")
        self.server.routes["/repos/o/r/git/ref/heads/pages-recovery"] = (
            200, json.dumps({"object": {"sha": "aaa"}}).encode(), "application/json")
        for workflow in ("update_environment.yml", "update_fast_live.yml"):
            self.server.routes[
                f"/repos/o/r/actions/workflows/{workflow}/dispatches"] = (
                204, b"", "application/json")

    def _forward(self, *, source="refs/heads/main",
                 workflow="update_environment.yml", inputs=None,
                 target="refs/heads/pages-recovery"):
        return forward_dispatch.forward(
            api_url=self.base, repo="o/r", workflow=workflow,
            source_ref=source, target_ref=target,
            inputs=inputs if inputs is not None else {"product": "halfhourly"},
            token="secret-token", log=self.logs.append, sleep=lambda _s: None)

    def test_main_dispatch_forwards_to_pages_recovery(self):
        self.assertEqual(self._forward(), 204)
        self.assertEqual(json.loads(self.server.post_bodies[-1]),
                         {"ref": "pages-recovery",
                          "inputs": {"product": "halfhourly"}})

    def test_pages_recovery_does_not_forward_recursively(self):
        with self.assertRaises(forward_dispatch.ForwardError):
            self._forward(source="refs/heads/pages-recovery")
        self.assertEqual(self.server.post_bodies, [])

    def test_unexpected_ref_is_refused(self):
        with self.assertRaises(forward_dispatch.ForwardError):
            self._forward(source="refs/heads/feature")
        self.assertEqual(self.server.post_bodies, [])

    def test_sha_mismatch_diverged_refuses_forwarding(self):
        self.server.routes["/repos/o/r/git/ref/heads/pages-recovery"] = (
            200, json.dumps({"object": {"sha": "bbb"}}).encode(), "application/json")
        self.server.routes["/repos/o/r/compare/bbb...aaa"] = (
            200, json.dumps({"status": "diverged", "ahead_by": 1,
                             "behind_by": 1}).encode(), "application/json")
        with self.assertRaises(forward_dispatch.ForwardError):
            self._forward()
        self.assertEqual(self.server.patch_bodies, [])
        self.assertEqual(self.server.post_bodies, [])

    def test_behind_target_is_fast_forwarded_then_forwarded(self):
        self.server.routes["/repos/o/r/git/ref/heads/pages-recovery"] = (
            200, json.dumps({"object": {"sha": "bbb"}}).encode(), "application/json")
        self.server.routes["/repos/o/r/compare/bbb...aaa"] = (
            200, json.dumps({"status": "ahead", "ahead_by": 1,
                             "behind_by": 0}).encode(), "application/json")
        self.server.routes["/repos/o/r/git/refs/heads/pages-recovery"] = (
            200, json.dumps({"object": {"sha": "aaa"}}).encode(), "application/json")
        self.assertEqual(self._forward(), 204)
        self.assertEqual(json.loads(self.server.patch_bodies[-1]),
                         {"sha": "aaa", "force": False})
        self.assertEqual(
            json.loads(self.server.post_bodies[-1])["ref"], "pages-recovery")

    def test_fast_forward_rejection_fails_closed(self):
        self.server.routes["/repos/o/r/git/ref/heads/pages-recovery"] = (
            200, json.dumps({"object": {"sha": "bbb"}}).encode(), "application/json")
        self.server.routes["/repos/o/r/compare/bbb...aaa"] = (
            200, json.dumps({"status": "ahead", "ahead_by": 1,
                             "behind_by": 0}).encode(), "application/json")
        self.server.routes["/repos/o/r/git/refs/heads/pages-recovery"] = (
            422, b'{"message": "not a fast forward"}', "application/json")
        with self.assertRaises(forward_dispatch.ForwardError):
            self._forward()
        self.assertEqual(self.server.post_bodies, [])

    def test_inputs_are_preserved_exactly(self):
        self._forward(workflow="update_fast_live.yml",
                      inputs={"force_cloud": "false"})
        self.assertEqual(
            json.loads(self.server.post_bodies[-1])["inputs"],
            {"force_cloud": "false"})
        self._forward(inputs={"product": "wave_height"})
        self.assertEqual(
            json.loads(self.server.post_bodies[-1])["inputs"],
            {"product": "wave_height"})

    def test_api_rejection_fails_closed(self):
        self.server.routes[
            "/repos/o/r/actions/workflows/update_environment.yml/dispatches"] = (
            422, b'{"message": "bad"}', "application/json")
        with self.assertRaises(forward_dispatch.ForwardError):
            self._forward()

    def test_malformed_and_unexpected_inputs_are_rejected(self):
        for pairs, expected in ((["novalue"], set()),
                                (["other=1"], {"product"}),
                                (["product=a", "product=b"], {"product"})):
            with self.assertRaises(forward_dispatch.ForwardError):
                forward_dispatch.parse_inputs(pairs, expected)

    def test_token_is_never_logged(self):
        self._forward()
        text = "\n".join(self.logs)
        self.assertNotIn("secret-token", text)
        self.assertIn("product", text)
        self.assertIn("forwarded", text)

    def test_missing_token_fails_cli(self):
        self.assertEqual(forward_dispatch.main([
            "--repo", "o/r", "--workflow", "update_environment.yml",
            "--source-ref", "refs/heads/main",
            "--token-env", "ABSENT_TOKEN_XYZ"]), 1)


class DispatchDeploymentTests(_ServerTestCase):
    """The fast preparation hands off to the independent deployment workflow."""

    RUNS = "/repos/o/r/actions/workflows/deploy_pages_only.yml/runs"
    DISPATCH = "/repos/o/r/actions/workflows/deploy_pages_only.yml/dispatches"
    TARGET = "abc123"
    PRODUCT = {"source_version": "v2", "version_epoch": 200,
               "processing_epoch": 200, "metadata_sha256": "meta2",
               "current_png_sha256": "png2", "legend_png_sha256": "leg2"}
    DEPLOYED = dict(PRODUCT, source_version="v1", version_epoch=100,
                    processing_epoch=100)

    def setUp(self):
        super().setUp()
        self.logs = []
        self.server.routes[self.RUNS] = (
            200, json.dumps({"workflow_runs": []}).encode(), "application/json")
        self.server.routes[self.DISPATCH] = (204, b"", "application/json")

    def _dispatch(self, **overrides):
        kwargs = dict(
            api_url=self.base, repo="o/r", token="token", target_sha=self.TARGET,
            state={"deployed": {"precipitation_na": self.DEPLOYED}},
            products={"precipitation_na": self.PRODUCT},
            log=self.logs.append)
        kwargs.update(overrides)
        return dispatch_deployment.dispatch_for_content(**kwargs)

    def test_dispatch_uses_pages_recovery_and_actual_input_contract(self):
        self.assertEqual(self._dispatch(), "dispatched")
        self.assertEqual(json.loads(self.server.post_bodies[-1]), {
            "ref": "pages-recovery",
            "inputs": {"ref": self.TARGET,
                       "allow_rollback": "false",
                       "rollback_reason": ""}})

    def test_noop_when_deployed_state_matches_persisted_payload(self):
        result = self._dispatch(
            state={"deployed": {"precipitation_na": self.PRODUCT}})
        self.assertEqual(result, "no-op")
        self.assertEqual(self.server.post_bodies, [])

    def test_active_duplicate_handoff_is_not_redispatched(self):
        self.server.routes[self.RUNS] = (
            200, json.dumps({"workflow_runs": [
                {"id": 17, "head_sha": self.TARGET, "status": "in_progress"},
                {"id": 18, "head_sha": self.TARGET, "status": "queued"}]}).encode(),
            "application/json")
        self.assertEqual(self._dispatch(), "duplicate")
        self.assertEqual(self.server.post_bodies, [])
        self.assertTrue(any("17" in line for line in self.logs))

    def test_completed_run_does_not_block_a_retry(self):
        self.server.routes[self.RUNS] = (
            200, json.dumps({"workflow_runs": [
                {"id": 17, "head_sha": self.TARGET, "status": "completed"}]}).encode(),
            "application/json")
        self.assertEqual(self._dispatch(), "dispatched")
        self.assertEqual(len(self.server.post_bodies), 1)

    def test_dispatch_rejection_fails_closed(self):
        self.server.routes[self.DISPATCH] = (
            422, b'{"message": "Workflow does not have workflow_dispatch"}',
            "application/json")
        with self.assertRaises(dispatch_deployment.DispatchError):
            self._dispatch()

    def test_missing_persisted_commit_fails_before_any_request(self):
        with self.assertRaises(dispatch_deployment.DispatchError):
            self._dispatch(target_sha="")
        self.assertEqual(self.server.hits, {})


class DispatchForwardingWorkflowTests(unittest.TestCase):
    WORKFLOWS = {"update_environment.yml": "product",
                 "update_fast_live.yml": "force_cloud"}

    @staticmethod
    def jobs(text):
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line == "jobs:")
        blocks, current = {}, None
        for line in lines[start + 1:]:
            match = re.match(r"^  ([A-Za-z0-9_-]+):$", line)
            if match:
                current = match.group(1)
                blocks[current] = []
            elif current:
                blocks[current].append(line)
        return {name: "\n".join(body) for name, body in blocks.items()}

    def _text(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_forward_job_is_main_only_and_narrow(self):
        for name, input_name in self.WORKFLOWS.items():
            forward = self.jobs(self._text(name))["forward"]
            self.assertIn("if: ${{ github.ref == 'refs/heads/main' }}", forward)
            self.assertIn("actions: write", forward)
            # Fast-forwarding a strictly-behind pages-recovery needs write;
            # the forwarder itself never forces (force=false in the body).
            self.assertIn("contents: write", forward)
            self.assertIn(f"--workflow {name}", forward)
            self.assertIn(f'--input "{input_name}=$FORWARD_VALUE"', forward)
            self.assertIn(f"--expected-input {input_name}", forward)
            self.assertIn("GITHUB_TOKEN: ${{ github.token }}", forward)

    def test_fast_partial_rejection_fails_loudly_after_deploy(self):
        text = self._text("update_fast_live.yml")
        persist = self.jobs(text)["persist"]
        stage = persist[persist.index("- name: Stage validated fast-lane payload"):
                        persist.index("- name: Verify staged payload integrity")]
        fail = persist[persist.index("- name: Fail when an artifact was rejected"):]
        self.assertIn('if [ "$rc" -eq 3 ]', stage)
        self.assertIn('echo "partial=1" >> "$GITHUB_OUTPUT"', stage)
        self.assertIn('elif [ "$rc" -ne 0 ]; then', stage)
        self.assertIn('exit "$rc"', stage)
        self.assertIn("--artifact-only", stage)
        self.assertLess(persist.index("deploy_pages_unique.py"),
                        persist.index("- name: Fail when an artifact was rejected"))
        self.assertIn("if: ${{ steps.persist.outputs.partial == '1' }}", fail)
        self.assertIn("::error::", fail)
        self.assertIn("exit 1", fail)

    def test_sync_workflow_is_manually_dispatchable(self):
        self.assertIn("workflow_dispatch:", self._text("sync-pages-recovery.yml"))

    def test_every_real_job_is_guarded_to_pages_recovery(self):
        for name in self.WORKFLOWS:
            jobs = self.jobs(self._text(name))
            self.assertIn("forward", jobs)
            for job, block in jobs.items():
                if job == "forward":
                    continue
                self.assertIn("github.ref == 'refs/heads/pages-recovery'",
                              block, f"{name}:{job}")

    def test_forwarding_concurrency_is_isolated(self):
        for name in self.WORKFLOWS:
            forward = self.jobs(self._text(name))["forward"]
            self.assertIn("group: dispatch-forward-", forward)
            self.assertNotIn("pages-publish", forward)
            self.assertIn("cancel-in-progress: false", forward)

    def test_real_publisher_concurrency_unchanged(self):
        main = self.jobs(self._text("update_environment.yml"))
        fast = self.jobs(self._text("update_fast_live.yml"))
        self.assertEqual(main["publish"].count("pages-publish"), 1)
        self.assertEqual(fast["persist"].count("pages-publish"), 1)
        # The deployment-only workflow serializes at workflow level, so every
        # job (including deploy) inherits the shared Pages lock.
        self.assertEqual(
            self._text("deploy_pages_only.yml").count("group: pages-publish"), 1)

    def test_fast_publisher_forwards_once_and_deploys_artifact_only(self):
        text = self._text("update_fast_live.yml")
        fast = self.jobs(text)
        self.assertEqual([name for name in fast if name == "forward"], ["forward"])
        for old_job in ("precipitation_publish", "cloud_publish", "fast_publish"):
            self.assertNotIn(old_job, fast)
        # The fast lane deploys its own immutable Pages payload artifact, but
        # generated products still never enter Git or get synced/handed off.
        for marker in ("upload-pages-artifact@", "deploy_pages_unique.py",
                       "pages: write", "id-token: write", "name: github-pages",
                       "Record deployment intent", "Record Pages artifact identity",
                       "Verify deployment payload is unchanged",
                       "--artifact-only"):
            self.assertIn(marker, text, marker)
        for forbidden in ("git add site", "git commit", "git push",
                          "sync_pages_recovery.py", "dispatch_deployment.py"):
            self.assertNotIn(forbidden, text, forbidden)
        self.assertEqual(text.count("contents: write"), 2)  # persist + forward

    def test_workflow_level_group_is_ref_aware(self):
        self.assertIn(
            "group: live-environment-${{ github.ref }}-${{ inputs.product || 'all' }}",
            self._text("update_environment.yml"))


class FastOutputPersistenceTests(unittest.TestCase):
    PRODUCT = "precipitation_na"
    KML = "North_America_Live_Precipitation.kml"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self._count = 0

    def _artifact(self, product=PRODUCT, omit=None, extra=None):
        self._count += 1
        root = self.root / f"artifact{self._count}" / product
        files = {}
        png = make_png(size=(1800, 1175))
        meta = json.dumps(dict(META, product=product, legend_size=[8, 8])).encode()
        for suffix in ("", "_basin", "_global"):
            files[f"site/{product}{suffix}/current.png"] = png
            files[f"site/{product}{suffix}/metadata.json"] = meta
            if suffix != "_global":  # matches the real artifact: no global legend
                files[f"site/{product}{suffix}/legend.png"] = make_png()
        for base in ("site/kml", "site/kml/live", "kml"):
            files[f"{base}/{self.KML}"] = (
                TOKENIZED_KML if base == "site/kml/live" else VALID_KML)
        files[f"output/state/{product}.json"] = b'{"ok": 1}'
        if omit:
            files.pop(omit)
        files.update(extra or {})
        for rel, data in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return root

    def _repo(self):
        origin = self.root / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
        subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD",
                        "refs/heads/main"], check=True)
        work = self.root / "work"
        subprocess.run(["git", "init", "-q", str(work)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@t")):
            subprocess.run(["git", "-C", str(work), "config", key, value], check=True)
        (work / "README.md").write_text("x")
        subprocess.run(["git", "-C", str(work), "add", "."], check=True)
        subprocess.run(["git", "-C", str(work), "commit", "-qm", "seed"], check=True)
        subprocess.run(["git", "-C", str(work), "branch", "-M", "main"], check=True)
        subprocess.run(["git", "-C", str(work), "remote", "add", "origin",
                        str(origin)], check=True)
        subprocess.run(["git", "-C", str(work), "push", "-qu", "origin", "main"],
                       check=True)
        return origin, work

    def test_exact_generated_paths_planned(self):
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        self.assertEqual(len(planned), 12)
        self.assertIn(f"site/{self.PRODUCT}_global/metadata.json", planned)
        self.assertIn(f"output/state/{self.PRODUCT}.json", planned)
        self.assertIn(f"kml/{self.KML}", planned)

    def test_all_six_precipitation_records_covered(self):
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        for suffix in ("", "_basin", "_global"):
            for name in ("current.png", "metadata.json"):
                self.assertIn(f"site/{self.PRODUCT}{suffix}/{name}", planned)

    def test_unexpected_path_is_rejected(self):
        artifact = self._artifact(extra={"site/evil.sh": b"#!/bin/sh"})
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.plan({self.PRODUCT: artifact})

    def test_missing_output_prevents_persistence(self):
        artifact = self._artifact(omit=f"site/{self.PRODUCT}_global/current.png")
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.plan({self.PRODUCT: artifact})

    def test_invalid_content_prevents_persistence(self):
        artifact = self._artifact()
        (artifact / f"site/{self.PRODUCT}/metadata.json").write_bytes(b'{"broken"')
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.plan({self.PRODUCT: artifact})

    def test_only_successful_builder_outputs_are_planned(self):
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        self.assertFalse(any(path.startswith("site/cloud_cover_na") for path in planned))

    def test_unrelated_dirty_file_refuses(self):
        _, work = self._repo()
        (work / "README.md").write_text("dirty")
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.apply_plan(work, planned, "msg", push=False)

    def test_concurrent_main_advance_fails_closed(self):
        origin, work = self._repo()
        other = self.root / "other"
        subprocess.run(["git", "clone", "-q", str(origin), str(other)], check=True)
        for key, value in (("user.name", "o"), ("user.email", "o@o")):
            subprocess.run(["git", "-C", str(other), "config", key, value], check=True)
        (other / "CONFLICT.txt").write_text("concurrent")
        subprocess.run(["git", "-C", str(other), "add", "."], check=True)
        subprocess.run(["git", "-C", str(other), "commit", "-qm", "concurrent"],
                       check=True)
        subprocess.run(["git", "-C", str(other), "push", "-q", "origin", "HEAD:main"],
                       check=True)
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.apply_plan(work, planned, "msg", push=True)

    def test_persistence_commit_contains_only_generated_paths(self):
        _, work = self._repo()
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        commit = persist_fast_outputs.apply_plan(
            work, planned, "msg", push=False, allow_generated=True)
        changed = subprocess.run(
            ["git", "-C", str(work), "show", "--name-only", "--pretty=format:", commit],
            capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(set(changed), set(planned))

    def test_no_force_path_exists(self):
        text = (REPO / "scripts" / "persist_fast_outputs.py").read_text()
        for forbidden in ("--force", "push --delete", "reset --hard", "update-ref"):
            self.assertNotIn(forbidden, text)
        self.assertIn('"HEAD:main"', text)

    def test_workflow_stages_artifact_only_payload_before_deploy(self):
        text = (REPO / ".github" / "workflows" /
                "update_fast_live.yml").read_text()
        self.assertEqual(text.count("\n  persist:\n"), 1)
        persist = text[text.index("\n  persist:\n"):text.index("\n  forward:\n")]
        self.assertIn("group: pages-publish", persist)
        self.assertIn("contents: write", persist)
        self.assertIn("pages: write", persist)
        self.assertIn("id-token: write", persist)
        self.assertIn("ref: pages-recovery", persist)
        self.assertIn("persist_fast_outputs.py", persist)
        self.assertIn("--artifact-only", persist)
        self.assertIn('--out "$RUNNER_TEMP/fast-payload"', persist)
        self.assertIn('deployment_state_ref.py fetch', persist)
        self.assertIn("verify_site_integrity.py", persist)
        self.assertIn("deploy_state_stage.sh", persist)
        self.assertIn("deploy_state_begin.sh", persist)
        self.assertIn("upload-pages-artifact@", persist)
        self.assertIn("deploy_state_artifact.sh", persist)
        self.assertIn("deploy_state_verify.sh", persist)
        self.assertIn("deploy_pages_unique.py", persist)
        self.assertIn("verify_live_site.py", persist)
        self.assertIn("github.ref == 'refs/heads/pages-recovery'", persist)
        # Strict ordering: authoritative state -> high-water staging ->
        # integrity -> immutable payload -> intent -> upload -> artifact
        # identity -> payload verification -> deploy -> live parity.
        markers = (
            "deployment_state_ref.py fetch",
            "persist_fast_outputs.py",
            "Verify staged payload integrity",
            "Stage immutable deployment payload",
            "Record deployment intent",
            "upload-pages-artifact@",
            "Record Pages artifact identity",
            "Verify deployment payload is unchanged",
            "deploy_pages_unique.py",
            "Verify live site parity with the deployed manifest",
        )
        positions = [persist.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))
        # Generated content never enters Git; no handoff to another workflow.
        for forbidden in ("git config user.name", "git config user.email",
                          "--push", "git add", "git commit", "git push",
                          "sync_pages_recovery.py", "dispatch_deployment.py"):
            self.assertNotIn(forbidden, persist, forbidden)
        for old_job in ("precipitation_publish", "cloud_publish"):
            self.assertNotIn(f"\n  {old_job}:\n", text)

    def test_persistence_exports_the_exact_source_commit(self):
        text = (REPO / ".github" / "workflows" /
                "update_fast_live.yml").read_text()
        persist = text[text.index("\n  persist:\n"):text.index("\n  forward:\n")]
        self.assertIn("id: persist", persist)
        self.assertIn('--source-commit "${{ github.sha }}"', persist)
        self.assertIn('sed -n \'s/^content_commit=//p\'', persist)
        self.assertIn('echo "content_commit=$commit" >> "$GITHUB_OUTPUT"', persist)
        self.assertIn("FAIL: staging produced no source commit", persist)
        for marker in ("COMMIT: ${{ github.sha }}",
                       "RUN_HEAD_SHA: ${{ github.sha }}",
                       '--source-commit "${{ github.sha }}"'):
            self.assertIn(marker, persist, marker)

    def _state_file(self, version, version_epoch, processing_epoch):
        entry = {"source_version": version, "version_epoch": version_epoch,
                 "processing_epoch": processing_epoch}
        path = self.root / "deploy_state.json"
        path.write_text(json.dumps({
            "schema": 1, "revision": 10,
            "deployed": {"precipitation_na": entry},
            "high_water": {"precipitation_na": entry},
            "pending": None, "last_deployment": None, "history": []}))
        return path

    def test_persistence_gate_rejects_stale_candidate(self):
        _, work = self._repo()
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        state = self._state_file("na-precip-20261214-2155-r13",
                                 1797285300, 1797285600)
        before = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"],
                                capture_output=True, text=True,
                                check=True).stdout.strip()
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.apply_plan(work, planned, "msg", push=False,
                                            state_path=state)
        after = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"],
                               capture_output=True, text=True,
                               check=True).stdout.strip()
        self.assertEqual(before, after)
        self.assertEqual(subprocess.run(
            ["git", "-C", str(work), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip(), "")

    def test_persistence_gate_accepts_equal_version(self):
        _, work = self._repo()
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        state = self._state_file("v1", None, 1797206520)
        commit = persist_fast_outputs.apply_plan(
            work, planned, "msg", push=False, state_path=state,
            allow_generated=True)
        self.assertTrue(commit)

    def test_artifact_only_staging_has_no_git_writes(self):
        origin, work = self._repo()
        before = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"],
                                capture_output=True, text=True,
                                check=True).stdout.strip()
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        state = self._state_file("v1", None, 1797206520)
        out = self.root / "payload"
        count = persist_fast_outputs.apply_plan_artifact_only(
            out, planned, state_path=state)
        expected = {rel[len("site/"):] for rel in planned
                    if rel.startswith("site/")}
        self.assertEqual(count, len(expected))
        written = {p.relative_to(out).as_posix() for p in out.rglob("*")
                   if p.is_file()}
        self.assertEqual(written, expected)
        self.assertFalse((out / "site").exists())
        for rel, source in planned.items():
            if rel.startswith("site/"):
                self.assertEqual(
                    (out / rel[len("site/"):]).read_bytes(), source.read_bytes())
        after = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"],
                               capture_output=True, text=True,
                               check=True).stdout.strip()
        self.assertEqual(before, after)
        self.assertEqual(subprocess.run(
            ["git", "-C", str(work), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip(), "")
        self.assertEqual(subprocess.run(
            ["git", "-C", str(origin), "rev-parse", "refs/heads/main"],
            capture_output=True, text=True, check=True).stdout.strip(), before)

    def test_artifact_only_gate_rejects_stale_candidate_and_reports_source_commit(self):
        _, work = self._repo()
        artifact = self._artifact()
        planned = persist_fast_outputs.plan({self.PRODUCT: artifact})
        stale = self._state_file("na-precip-20261214-2155-r13",
                                 1797285300, 1797285600)
        out = self.root / "stale-payload"
        with self.assertRaises(persist_fast_outputs.PersistError):
            persist_fast_outputs.apply_plan_artifact_only(
                out, planned, state_path=stale)
        self.assertFalse(out.exists())
        self.assertEqual(subprocess.run(
            ["git", "-C", str(work), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip(), "")
        fresh = self._state_file("v1", None, 1797206520)
        out_ok = self.root / "fresh-payload"
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "persist_fast_outputs.py"),
             "--checkout", str(work),
             "--artifact", f"{self.PRODUCT}={artifact}",
             "--artifact-only", "--out", str(out_ok), "--state", str(fresh),
             "--source-commit", "abc1234"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("content_commit=abc1234", result.stdout)
        written = {p.relative_to(out_ok).as_posix() for p in out_ok.rglob("*")
                   if p.is_file()}
        self.assertEqual(written, {rel[len("site/"):] for rel in planned
                                   if rel.startswith("site/")})
        self.assertFalse((out_ok / "site").exists())
        self.assertEqual(subprocess.run(
            ["git", "-C", str(work), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip(), "")

    def test_all_six_variant_comparisons_are_checked(self):
        dirs = [f"precipitation_na{s}" for s in ("", "_basin", "_global")]
        stale = {d: {"source_version": "na-precip-20261214-0000-r13",
                     "version_epoch": 1797206400, "processing_epoch": 1797206520}
                 for d in dirs}
        fresh = {d: {"source_version": "na-precip-20261214-2155-r13",
                     "version_epoch": 1797285300, "processing_epoch": 1797285600}
                 for d in dirs}
        problems = persist_fast_outputs.high_water_problems(
            stale, {"deployed": fresh, "high_water": fresh})
        self.assertEqual(len(problems), 6)
        self.assertEqual(persist_fast_outputs.high_water_problems(
            fresh, {"deployed": fresh, "high_water": fresh}), [])

    def test_one_stale_product_rejects_the_whole_gate(self):
        dirs = ["precipitation_na", "cloud_cover_na"]
        candidate = {d: {"source_version": "v2", "version_epoch": None,
                         "processing_epoch": 200} for d in dirs}
        state = {"deployed": {"precipitation_na": {"source_version": "v1",
                                                   "version_epoch": None,
                                                   "processing_epoch": 300}},
                 "high_water": {}}
        problems = persist_fast_outputs.high_water_problems(candidate, state)
        self.assertEqual(len(problems), 1)
        self.assertIn("precipitation_na", problems[0])

    def test_incomparable_metadata_is_rejected(self):
        candidate = {"precipitation_na": {"source_version": "v2",
                                          "version_epoch": None,
                                          "processing_epoch": None}}
        state = {"deployed": {"precipitation_na": {"source_version": "v1",
                                                   "version_epoch": None,
                                                   "processing_epoch": 100}},
                 "high_water": {}}
        self.assertTrue(persist_fast_outputs.high_water_problems(candidate, state))

    def test_state_advance_before_commit_fails_closed(self):
        _, work = self._repo()
        planned = persist_fast_outputs.plan({self.PRODUCT: self._artifact()})
        state = self._state_file("v1", None, 1797206520)
        calls = {"n": 0}
        original_load = persist_fast_outputs._load_state
        original_digest = persist_fast_outputs._state_digest
        stale = {"deployed": {"precipitation_na": {
                     "source_version": "na-precip-20261214-2155-r13",
                     "version_epoch": 1797285300, "processing_epoch": 1797285600}},
                 "high_water": {}}
        def fake_load(path):
            calls["n"] += 1
            return original_load(path) if calls["n"] == 1 else stale
        digests = iter(["a", "b"])
        persist_fast_outputs._load_state = fake_load
        persist_fast_outputs._state_digest = lambda path: next(digests)
        try:
            with self.assertRaises(persist_fast_outputs.PersistError):
                persist_fast_outputs.apply_plan(work, planned, "msg", push=False,
                                                state_path=state)
        finally:
            persist_fast_outputs._load_state = original_load
            persist_fast_outputs._state_digest = original_digest

    def test_sync_uses_force_false(self):
        text = (REPO / "scripts" / "sync_pages_recovery.py").read_text()
        self.assertIn('"force": False', text)


class SourceFreshnessTests(unittest.TestCase):
    NOW = dt.datetime(2026, 12, 14, 22, 45, tzinfo=dt.timezone.utc)

    def _check(self, source_id, now=None, max_age=20):
        return product_freshness_problem(source_id, now or self.NOW, max_age)

    def test_current_source_passes(self):
        self.assertIsNone(self._check("na-precip-20261214-2245-r13"))
        self.assertIsNone(self._check("na-precip-20261214-2230-r13"))

    def test_stale_source_is_rejected(self):
        self.assertIn("min old", self._check("na-precip-20261214-0000-r13"))

    def test_missing_or_malformed_source_is_rejected(self):
        for value in (None, "", "unknown", "na-precip-r13", "na-precip-2026xx14-0000"):
            self.assertIsNotNone(self._check(value), value)

    def test_future_source_is_rejected(self):
        self.assertIn("future", self._check("na-precip-20261214-2355-r13"))

    def test_date_rollover_is_utc(self):
        now = dt.datetime(2026, 12, 15, 0, 5, tzinfo=dt.timezone.utc)
        self.assertIsNone(self._check("na-precip-20261214-2355-r13", now=now))

    def test_naive_now_is_treated_as_utc(self):
        naive = dt.datetime(2026, 12, 14, 22, 45)
        self.assertIsNone(self._check("na-precip-20261214-2230-r13", now=naive))

    def test_download_time_cannot_mask_valid_time(self):
        # A version carrying the download time instead of the valid time is
        # judged on the embedded time only; a 22:45 build labelled 00:00 is
        # rejected exactly like the failed run.
        self.assertIsNotNone(self._check("na-precip-20261214-0000-r13"))

    def test_policy_is_explicit(self):
        self.assertIsNone(self._check("na-precip-20261214-2230-r13", max_age=20))
        self.assertIsNotNone(self._check("na-precip-20261214-2230-r13", max_age=10))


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
        self.assertIn("deploy_pages_unique.py", text)

    def test_gamefish_artifact_names_normalize_to_product_ids(self):
        text = self.read("update_environment.yml")
        publish = DispatchForwardingWorkflowTests.jobs(text)["publish"]
        self.assertIn(
            'case "$p" in gamefish-*) p="gamefish_${p#gamefish-}" ;; esac',
            publish)

    def test_main_integrity_gates_precede_immutable_payload_staging(self):
        text = self.read("update_environment.yml")
        publish = DispatchForwardingWorkflowTests.jobs(text)["publish"]
        gates = ("Guard against stale publish",
                 "Verify LIVE WIND KML token matches metadata",
                 "Validate outputs",
                 "Verify complete site integrity",
                 "Check and update publish ledger",
                 "Offline self-tests")
        stage = publish.index("Stage immutable deployment payload")
        gate_positions = [publish.index(gate) for gate in gates]
        self.assertEqual(gate_positions, sorted(gate_positions))
        self.assertLess(max(gate_positions), stage)
        self.assertIn("Merge product artifacts into site/", publish)
        self.assertLess(publish.index("Merge product artifacts into site/"),
                        min(gate_positions))
        # Artifact-only delivery: no generated content in Git history.
        for forbidden in ("git add site", "git push origin", "git commit",
                          "sync_pages_recovery.py", "dispatch_deployment.py"):
            self.assertNotIn(forbidden, publish, forbidden)

    def test_ledger_update_follows_integrity_gate_and_precedes_staging(self):
        text = self.read("update_environment.yml")
        publish = DispatchForwardingWorkflowTests.jobs(text)["publish"]
        gate = publish.index("Verify complete site integrity")
        ledger = publish.index("Check and update publish ledger")
        stage = publish.index("Stage immutable deployment payload")
        intent = publish.index("Record deployment intent")
        self.assertLess(gate, ledger)
        self.assertLess(ledger, stage)
        self.assertLess(stage, intent)
        self.assertIn("output/state/publish_ledger.json", publish)

    def test_deployment_identity_is_recorded(self):
        text = self.read("update_environment.yml")
        publish = DispatchForwardingWorkflowTests.jobs(text)["publish"]
        stage = publish.index("Stage immutable deployment payload")
        record = publish.index("Record accepted source revision and payload manifest")
        intent = publish.index("Record deployment intent")
        result = publish.index("Record Pages deployment result")
        self.assertLess(stage, record)
        self.assertLess(record, intent)
        self.assertLess(intent, result)
        for marker in ("COMMIT: ${{ github.sha }}",
                       "RUN_HEAD_SHA: ${{ github.sha }}",
                       '--source-commit "${{ github.sha }}"',
                       "steps.deployment.outputs.page_url"):
            self.assertIn(marker, publish, marker)

    def test_full_publisher_records_accepted_revision_and_manifest(self):
        text = self.read("update_environment.yml")
        publish = DispatchForwardingWorkflowTests.jobs(text)["publish"]
        stage = publish.index("Stage immutable deployment payload")
        record = publish.index("Record accepted source revision and payload manifest")
        intent = publish.index("Record deployment intent")
        self.assertLess(stage, record)
        self.assertLess(record, intent)
        segment = publish[record:intent]
        self.assertIn("payload_manifest", segment)
        self.assertIn("${{ github.sha }}", segment)
        self.assertIn("Staged payload manifest SHA-256", segment)
        self.assertIn("actions: write", publish)
        self.assertIn("ref: pages-recovery", publish)
        self.assertNotIn("sync_pages_recovery.py", publish)
        self.assertNotIn("workflow_run:", text)

    @staticmethod
    def steps(text):
        blocks, current = [], []
        for line in text.splitlines():
            if re.match(r"^      - ", line):
                if current:
                    blocks.append("\n".join(current))
                current = [line]
            elif current:
                current.append(line)
        if current:
            blocks.append("\n".join(current))
        return blocks

    def _step(self, text, name):
        return next(block for block in self.steps(text)
                    if f"- name: {name}" in block)

    def test_fast_lane_deploys_only_after_integrity_and_intent_gates(self):
        fast = self.read("update_fast_live.yml")
        persist = DispatchForwardingWorkflowTests.jobs(fast)["persist"]
        markers = ("Verify staged payload integrity",
                   "Stage immutable deployment payload",
                   "Record deployment intent",
                   "upload-pages-artifact@",
                   "Record Pages artifact identity",
                   "Verify deployment payload is unchanged",
                   "deploy_pages_unique.py")
        positions = [persist.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))
        for name in ("Record deployment success",
                     "Verify live site parity with the deployed manifest",
                     "Fail when an artifact was rejected"):
            step = self._step(persist, name)
            self.assertNotIn("if: always()", step)
            self.assertNotIn("continue-on-error", step)
        self.assertNotIn("dispatch_deployment.py", fast)
        self.assertNotIn("sync_pages_recovery.py", fast)

    def test_deployment_workflow_binds_source_run_and_artifact_identity(self):
        text = self.read("deploy_pages_only.yml")
        for marker in (
                "ref: ${{ inputs.ref }}",
                "ref: ${{ github.sha }}",
                "COMMIT: ${{ steps.target.outputs.commit }}",
                "RUN_ID: ${{ github.run_id }}",
                "RUN_HEAD_SHA: ${{ github.sha }}",
                "REPOSITORY_ID: ${{ github.repository_id }}",
                "ARTIFACT_ID: ${{ steps.pages_artifact.outputs.artifact_id }}",
                "ARTIFACT_NAME: github-pages",
                "deploy_state_artifact.sh",
                "deploy_state_verify.sh"):
            self.assertIn(marker, text, marker)
        self.assertLess(text.index("Record Pages artifact identity"),
                        text.index("Verify deployment payload is unchanged"))
        self.assertLess(text.index("Verify deployment payload is unchanged"),
                        text.index("deploy_pages_unique.py"))

    def test_deployment_workflow_rejects_a_target_that_is_not_the_executing_ref(self):
        text = self.read("deploy_pages_only.yml")
        record = text.index("Record selected revision")
        guard = text.index("Verify selected revision is the executing recovery ref")
        integrity = text.index("Verify complete site integrity")
        self.assertLess(record, guard)
        self.assertLess(guard, integrity)
        segment = text[guard:integrity]
        self.assertIn("if: ${{ ! inputs.allow_rollback }}", segment)
        self.assertIn("steps.target.outputs.commit", segment)
        self.assertIn("github.sha", segment)
        self.assertIn("ALLOW_ROLLBACK: ${{ inputs.allow_rollback }}", text)
        self.assertIn("ROLLBACK_REASON: ${{ inputs.rollback_reason }}", text)
        self.assertIn("OPERATOR: ${{ github.actor }}", text)

    def test_every_publishing_workflow_uses_shared_lock(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            self.assertIn("group: pages-publish", self.read(name), name)

    def test_fast_lane_never_updates_authoritative_ledger(self):
        self.assertNotIn("publish_ledger.py", self.read("update_fast_live.yml"))
        self.assertNotIn("publish_ledger.py", self.read("deploy_pages_only.yml"))

    def test_ledger_never_uses_live_pages(self):
        text = (REPO / "scripts" / "publish_ledger.py").read_text()
        for forbidden in ("urlopen", "urllib", "http://", "https://"):
            self.assertNotIn(forbidden, text, forbidden)

    def test_all_publishing_paths_record_deployment_state(self):
        # Every artifact-only publishing path records the full deployment-state
        # CAS protocol in its own job.
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self.read(name)
            for marker in ("Record deployment intent",
                           "Record Pages artifact identity",
                           "Verify deployment payload is unchanged",
                           "Record deployment success",
                           "Record deployment failure",
                           "deploy_state_begin.sh", "deploy_state_artifact.sh",
                           "deploy_state_verify.sh",
                           "deploy_state_finish.sh success",
                           "deploy_state_finish.sh failed"):
                self.assertEqual(text.count(marker), 1, f"{name}:{marker}")
        for name in ("update_environment.yml", "update_fast_live.yml"):
            self.assertIn("verify_live_site.py", self.read(name), name)

    def test_state_intent_precedes_upload_and_success_follows_deploy(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self.read(name)
            markers = ("Record deployment intent", "upload-pages-artifact",
                       "Record Pages artifact identity",
                       "Verify deployment payload is unchanged",
                       "deploy_pages_unique.py", "Record deployment success")
            positions = [text.index(marker) for marker in markers]
            self.assertEqual(positions, sorted(positions), name)

    def test_only_publish_and_forward_jobs_get_write_permission(self):
        text = self.read("update_fast_live.yml")
        # Two writers only: the persist job and the forwarder, which
        # fast-forwards a strictly-behind pages-recovery (never force).
        # Builders stay read-only.
        self.assertEqual(text.count("contents: write"), 2)
        self.assertIn("contents: read", text)
        self.assertEqual(
            self.read("update_environment.yml").count("contents: write"), 2)
        self.assertEqual(self.read("deploy_pages_only.yml").count("contents: write"), 1)

    def test_post_deploy_parity_allows_cdn_settle(self):
        verifier = (REPO / "scripts" / "verify_live_site.py").read_text()
        self.assertIn("--settle-attempts", verifier)
        self.assertIn("--settle-delay", verifier)
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_artifact_only.yml"):
            self.assertIn("--settle-attempts", self.read(name), name)

    def test_freshness_gate_scoped_to_rebuilt_products(self):
        workflow = self.read("update_environment.yml")
        self.assertIn("Determine rebuilt products for freshness gate", workflow)
        self.assertIn("--freshness-products", workflow)
        validator = (REPO / "scripts" / "validate_outputs.py").read_text()
        self.assertIn("--freshness-products", validator)
        # Default remains full enforcement; scoping only narrows the 6 h
        # freshness check while leaving all raster/metadata/KML checks intact.
        self.assertIn("fresh_products is None or product in fresh_products",
                      validator)

    def test_state_ref_push_is_compare_and_swap(self):
        text = (REPO / "scripts" / "deployment_state_ref.py").read_text()
        # Fast-forward-only push: the new commit's parent is the fetched SHA,
        # so Git itself rejects a stale writer without requiring force-push.
        self.assertNotIn("--force-with-lease", text)
        self.assertIn('f"{commit}:refs/heads/{ref}"', text)
        self.assertIn("refusing to operate on non-", text)

    def test_recovery_uses_trusted_tooling_and_target_content(self):
        text = self.read("deploy_pages_only.yml")
        self.assertIn("path: target", text)
        self.assertIn("path: tooling", text)
        self.assertIn("ref: ${{ github.sha }}", text)
        self.assertIn("--site target/site", text)
        self.assertIn("--repo-root target", text)

    @staticmethod
    def _run_blocks(text):
        blocks = []
        lines = text.splitlines()
        index = 0
        while index < len(lines):
            match = re.match(r"^(\s*)run:\s*\|", lines[index])
            if not match:
                index += 1
                continue
            indent = len(match.group(1))
            index += 1
            block = []
            while index < len(lines):
                line = lines[index]
                if line.strip() and len(line) - len(line.lstrip()) <= indent:
                    break
                block.append(line)
                index += 1
            blocks.append("\n".join(block))
        return blocks

    def test_no_workflow_input_is_interpolated_into_shell(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            for block in self._run_blocks(self.read(name)):
                self.assertNotIn("${{ inputs.", block, name)

    def test_recovery_target_is_content_only(self):
        text = self.read("deploy_pages_only.yml")
        self.assertIn("persist-credentials: false", text)
        self.assertIn("ref: ${{ github.sha }}", text)
        self.assertNotIn("target/scripts", text)
        self.assertNotIn("working-directory: target", text)

    def test_no_site_mutation_between_intent_and_upload(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self.read(name)
            start = text.index("Record deployment intent")
            end = text.index("upload-pages-artifact", start)
            segment = text[start:end]
            for forbidden in ("download-artifact", "cp -r", "rm -",
                              "mv ", "actions/checkout", "git checkout",
                              "git add", "git commit", "git push"):
                self.assertNotIn(forbidden, segment, f"{name}:{forbidden}")
            self.assertIn("configure-pages@", segment, name)

    def test_payload_verification_between_upload_and_deploy(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self.read(name)
            self.assertEqual(
                text.count("Verify deployment payload is unchanged"), 1, name)
            verify = text.index("Verify deployment payload is unchanged")
            upload = text.rindex("upload-pages-artifact", 0, verify)
            identity = text.rindex("Record Pages artifact identity", 0, verify)
            deploy = text.index("deploy_pages_unique.py", verify)
            self.assertLess(upload, identity, name)
            self.assertLess(identity, verify, name)
            self.assertLess(verify, deploy, name)

    def test_artifact_identity_recorded_before_deploy(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_pages_only.yml"):
            text = self.read(name)
            self.assertEqual(text.count("Record Pages artifact identity"), 1, name)
            record = text.index("Record Pages artifact identity")
            upload = text.rindex("upload-pages-artifact", 0, record)
            verify = text.index("Verify deployment payload is unchanged", record)
            deploy = text.index("deploy_pages_unique.py", verify)
            self.assertLess(upload, record, name)
            self.assertLess(record, verify, name)
            self.assertLess(verify, deploy, name)
            for marker in (
                    "ARTIFACT_ID: ${{ steps.pages_artifact.outputs.artifact_id }}",
                    "ARTIFACT_NAME: github-pages",
                    "RUN_HEAD_SHA: ${{ github.sha }}",
                    "REPOSITORY_ID: ${{ github.repository_id }}",
                    "GITHUB_TOKEN: ${{ github.token }}",
                    "GITHUB_REPOSITORY: ${{ github.repository }}"):
                self.assertIn(marker, text, f"{name}:{marker}")

    def test_publish_jobs_request_artifact_cleanup_permission(self):
        fast = self.read("update_fast_live.yml")
        main = self.read("update_environment.yml")
        recovery = self.read("deploy_pages_only.yml")
        self.assertEqual(fast.count("actions: read"), 1)   # full_refresh_gate
        # persist + forward + zero-history cleanup
        self.assertEqual(fast.count("actions: write"), 3)
        self.assertEqual(main.count("actions: read"), 0)
        # publish + forward + zero-history cleanup
        self.assertEqual(main.count("actions: write"), 3)
        # Recovery publisher reads artifact identity and deletes temporary
        # artifacts after verified live parity.
        # deploy job + zero-history failed-cleanup job
        self.assertEqual(recovery.count("actions: write"), 2)
        for name, job in (("update_environment.yml", "publish"),
                          ("update_fast_live.yml", "persist")):
            body = DispatchForwardingWorkflowTests.jobs(self.read(name))[job]
            self.assertIn("actions: write", body, f"{name}:{job}")
        self.assertIn("actions: write",
                      DispatchForwardingWorkflowTests.jobs(main)["publish"])
        self.assertIn("actions: read",
                      DispatchForwardingWorkflowTests.jobs(fast)["full_refresh_gate"])
        self.assertIn("actions: write", recovery)

    def test_all_publishers_validate_integrity_before_upload(self):
        # The fast lane validates the staged fast-payload tree; the full and
        # recovery publishers validate both the site and the staged payload.
        integrity_steps = {
            "update_environment.yml": ("Verify complete site integrity",
                                       "Verify staged payload integrity"),
            "update_fast_live.yml": ("Verify staged payload integrity",),
            "deploy_pages_only.yml": ("Verify complete site integrity",
                                      "Verify staged payload integrity"),
        }
        for name, steps in integrity_steps.items():
            text = self.read(name)
            stage = text.index("Stage immutable deployment payload")
            intent = text.index("Record deployment intent")
            upload = text.index("upload-pages-artifact")
            self.assertLess(stage, intent, name)
            self.assertLess(intent, upload, name)
            for step in steps:
                self.assertLess(text.index(step), intent, f"{name}:{step}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
