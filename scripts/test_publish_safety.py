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
import publish_ledger  # noqa: E402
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


class DeploymentLineageTests(_ServerTestCase):
    """A -> B -> C deployment lineage.

    A is the accepted repository ledger entry, B is a newer fast artifact
    that deployed successfully *without* updating the ledger, and C is an
    artifact newer than A but older than B (e.g. queued behind B).

    Expected-failure tests assert the desired invariant (C must not replace
    B); they document the known lineage gap rather than weakening the suite.
    """

    PRODUCT = "cloud_cover_na"

    def setUp(self):
        super().setUp()
        self.site = self.root / "site"
        self.ledger = self.root / "ledger.json"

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

    def _serve(self, meta):
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            200, json.dumps(meta).encode(), "application/json")

    def _serve_empty(self):
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            200, b"", "application/json")

    # version A: accepted/repository state
    A = {"version": "vA", "proc": "2026-12-13 07:00 PM EST",
         "obs": "2026-12-14 00:00 UTC"}
    # version B: newer fast artifact, deployed but never committed
    B = {"version": "vB", "proc": "2026-12-13 08:00 PM EST",
         "obs": "2026-12-14 01:00 UTC"}
    # version C: newer than A, older than B
    C = {"version": "vC", "proc": "2026-12-13 07:30 PM EST",
         "obs": "2026-12-14 00:30 UTC"}

    def _scenario(self, live):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._write_candidate(self._meta(**self.C))
        if live is None:
            self._serve_empty()
        else:
            self._serve(self._meta(**live))
        return self._guard()

    def test_ledger_does_not_advance_after_successful_fast_deployment(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        before = self.ledger.read_bytes()
        self._serve(self._meta(**self.B))   # B deployed; no workflow records it
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertEqual(publish_ledger.load(self.ledger)["products"][self.PRODUCT]
                         ["source_version"], "vA")
        # Only the live readback knows about B: the A candidate is blocked,
        # demonstrating that the durable repository state never saw B.
        self.assertEqual(self._guard(), 1)

    @unittest.expectedFailure
    def test_C_cannot_replace_B_when_live_unreadable(self):
        self.assertEqual(self._scenario(live=None), 1)

    @unittest.expectedFailure
    def test_C_cannot_replace_B_when_live_returns_503(self):
        self._write_candidate(self._meta(**self.A)); self._seed_ledger()
        self._write_candidate(self._meta(**self.C))
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (503, b"", "text/plain")
        original = publish_guard.time.sleep
        publish_guard.time.sleep = lambda _s: None
        try:
            self.assertEqual(self._guard(), 1)
        finally:
            publish_guard.time.sleep = original

    @unittest.expectedFailure
    def test_C_cannot_replace_B_when_live_malformed(self):
        self._write_candidate(self._meta(**self.A)); self._seed_ledger()
        self._write_candidate(self._meta(**self.C))
        self.server.routes[f"/{self.PRODUCT}/metadata.json"] = (
            200, b'{"product":', "application/json")
        self.assertEqual(self._guard(), 1)

    @unittest.expectedFailure
    def test_C_cannot_replace_B_when_live_only_slightly_newer(self):
        slightly_newer = dict(self.B, obs="2026-12-14 00:35 UTC")
        self.assertEqual(self._scenario(live=slightly_newer), 1)

    def test_C_is_blocked_when_live_substantially_newer(self):
        # The 20-minute advisory threshold is the only thing that catches C.
        self.assertEqual(self._scenario(live=self.B), 1)

    def test_recovery_deployment_reconciles_live_and_allows_publish(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._serve(self._meta(**self.A))   # repository-only recovery deployed A
        self.assertEqual(self._guard(), 0)

    def test_failed_deployment_leaves_live_unchanged(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        self._serve(self._meta(**self.A))   # deploy of B failed: live is still A
        self._write_candidate(self._meta(**self.B))
        self.assertEqual(self._guard(), 0)

    def test_retry_is_deterministic(self):
        self._write_candidate(self._meta(**self.A)); self._seed_ledger()
        self._write_candidate(self._meta(**self.C)); self._serve_empty()
        first = self._guard()
        second = self._guard()
        self.assertEqual(first, second)

    def test_removed_product_directory_is_detected(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        (self.site / self.PRODUCT / "metadata.json").unlink()
        self._serve_empty()
        self.assertEqual(self._guard(), 1)

    def test_new_product_directory_is_allowed(self):
        self._write_candidate(self._meta(**self.A))
        self._seed_ledger()
        meta = self._meta(**self.B)
        meta["product"] = "brand_new_layer"
        new_dir = self.site / "brand_new_layer"
        new_dir.mkdir()
        (new_dir / "metadata.json").write_text(json.dumps(meta))
        (new_dir / "current.png").write_bytes(make_png(size=(1800, 1175)))
        (new_dir / "legend.png").write_bytes(make_png())
        self._serve_empty()
        self.assertEqual(self._guard(), 0)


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

    def test_ledger_update_follows_integrity_gate_and_precedes_commit(self):
        text = self.read("update_environment.yml")
        gate = text.index("Verify complete site integrity")
        ledger = text.index("Check and update publish ledger")
        self.assertLess(gate, ledger)
        self.assertLess(ledger, text.index("git add site"))
        self.assertLess(ledger, text.index("git push origin"))

    def test_deployment_identity_is_recorded(self):
        text = self.read("update_environment.yml")
        self.assertLess(text.index("git push origin"),
                        text.index("Record accepted repository revision"))
        self.assertLess(text.index("Record accepted repository revision"),
                        text.index("Record Pages deployment result"))
        self.assertIn("steps.deployment.outputs.page_url", text)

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

    def test_fast_lane_validates_before_upload(self):
        text = self.read("update_fast_live.yml")
        self.assertEqual(text.count("Verify complete site integrity"), 2)
        self.assertLess(text.index("Verify complete site integrity"),
                        text.index("upload-pages-artifact"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
