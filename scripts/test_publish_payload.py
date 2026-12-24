#!/usr/bin/env python3
"""End-to-end tests for the publishing handoff assembly. No deployment."""
from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import deployment_state
import publish_payload as pp

BASE = "https://example.github.io/demo"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA"
    "60e6kgAAAABJRU5ErkJggg==")


def meta(product, token, status=None):
    data = {"product": product, "title": product,
            "source_version": token, "data_time_utc": "2026-12-20 10:00 AM EST",
            "processing_time_utc": "2026-12-20 10:00 AM"}
    if status:
        data["update_status"] = status
    return json.dumps(data)


def live_name(product):
    return f"{product.upper()}_LIVE.kml"


def root_kml(product):
    return (f'<kml xmlns="http://www.opengis.net/kml/2.2"><NetworkLink>'
            f'<Link><href>{BASE}/kml/live/{live_name(product)}</href>'
            f'<refreshMode>onInterval</refreshMode><refreshInterval>300</refreshInterval>'
            f'</Link></NetworkLink></kml>')


def live_kml(product, token):
    return (f'<kml xmlns="http://www.opengis.net/kml/2.2"><GroundOverlay>'
            f'<Icon><href>{BASE}/{product}/current.png?v={token}</href></Icon>'
            f'</GroundOverlay></kml>')


def write_product(root, product, token, *, png=PNG, status=None):
    directory = root / "site" / product
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "current.png").write_bytes(png)
    (directory / "metadata.json").write_text(meta(product, token, status))
    live = root / "site" / "kml" / "live" / live_name(product)
    live.parent.mkdir(parents=True, exist_ok=True)
    live.write_text(live_kml(product, token))
    entry = root / "site" / "kml" / live_name(product)
    entry.write_text(root_kml(product))


def make_site(root, products=("p", "q")):
    root = Path(root)
    (root / "site").mkdir(parents=True, exist_ok=True)
    (root / "site" / "index.html").write_text("<html>shell</html>")
    (root / "site" / ".nojekyll").write_bytes(b"")
    for product in products:
        write_product(root, product, f"{product}-token")
    return root


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.baseline = make_site(self.root / "baseline")
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_baseline_restoration(self):
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertEqual(report["verification"]["active_products"], 2)
        self.assertEqual(
            (self.out / "site" / "p" / "current.png").read_bytes(), PNG)

    def test_partial_update_preserves_unchanged_products(self):
        q_before = (self.baseline / "site" / "q" / "current.png").read_bytes()
        update = self.root / "update"
        write_product(update, "p", "p-new")
        (update / "output" / "state").mkdir(parents=True)
        (update / "output" / "state" / "p.json").write_text("{}")
        report = pp.assemble(self.baseline, [update], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertEqual(
            (self.out / "site" / "p" / "metadata.json").read_text(),
            meta("p", "p-new"))
        self.assertEqual(
            (self.out / "site" / "q" / "current.png").read_bytes(), q_before)
        self.assertIn("output/state/p.json", report["overlays"][0]["ignored_state"])

    def test_incomplete_update_rejected(self):
        update = self.root / "update"
        directory = update / "site" / "p"
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(meta("p", "p-new"))
        report = pp.assemble(self.baseline, [update], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertTrue(report["overlays"][0]["rejected"])
        self.assertNotEqual(
            (self.out / "site" / "p" / "metadata.json").read_text(),
            meta("p", "p-new"))

    def test_failed_product_update_rejected(self):
        update = self.root / "update"
        write_product(update, "p", "p-failed", status="failed")
        report = pp.assemble(self.baseline, [update], self.out, base_url=BASE)
        self.assertTrue(report["overlays"][0]["rejected"])
        self.assertNotEqual(
            (self.out / "site" / "p" / "metadata.json").read_text(),
            meta("p", "p-failed", "failed"))

    def test_full_update(self):
        update = self.root / "update"
        write_product(update, "p", "p-full")
        write_product(update, "q", "q-full")
        report = pp.assemble(self.baseline, [update], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertEqual(
            (self.out / "site" / "q" / "metadata.json").read_text(),
            meta("q", "q-full"))

    def test_missing_product_fails_verification(self):
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"])
        result = pp.verify_payload(self.out, base_url=BASE,
                                   expected_products={"p", "q", "missing"})
        self.assertFalse(result["ok"])
        self.assertTrue(any("missing products" in f for f in result["failures"]))

    def test_kml_token_mismatch_fails(self):
        (self.baseline / "site" / "kml" / "live" / live_name("p")).write_text(
            live_kml("p", "different-token"))
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertFalse(report["verification"]["ok"])
        self.assertTrue(any("token" in f for f in report["verification"]["failures"]))

    def test_missing_href_target_fails(self):
        (self.baseline / "site" / "q" / "current.png").unlink()
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertFalse(report["verification"]["ok"])

    def test_zero_byte_png_fails(self):
        (self.baseline / "site" / "p" / "current.png").write_bytes(b"")
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertFalse(report["verification"]["ok"])
        self.assertTrue(any("zero-byte" in f or "empty" in f
                            for f in report["verification"]["failures"]))

    def test_rollback_to_previous_baseline(self):
        first = pp.assemble(self.baseline, [], self.root / "first", base_url=BASE)
        newer = make_site(self.root / "newer")
        write_product(newer, "p", "p-newer")
        pp.assemble(newer, [], self.root / "second", base_url=BASE)
        back = pp.assemble(self.baseline, [], self.root / "rollback", base_url=BASE)
        self.assertEqual(first["verification"]["manifest_sha256"],
                         back["verification"]["manifest_sha256"])

    def test_resolve_baseline_prefers_success_ring(self):
        preserved = {"site-p": {"id": "111", "digest": "d1", "verified": True},
                     "site-q": {"id": "222", "digest": "d2", "verified": True}}
        state = {"snapshot_retention": {"products": {
            "p": {"success_ring": ["999"]}}}}
        resolved = pp.resolve_baseline(state, preserved, self.baseline / "site")
        self.assertEqual(resolved["p"]["artifact_id"], "999")
        self.assertEqual(resolved["p"]["source"], "success_ring")
        self.assertEqual(resolved["q"]["artifact_id"], "222")

    def test_no_git_operations(self):
        original = subprocess.run

        def forbidden(*args, **kwargs):
            raise AssertionError("Git must not be invoked")

        subprocess.run = forbidden
        try:
            report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
            self.assertTrue(report["verification"]["ok"])
        finally:
            subprocess.run = original

    def test_product_uploads_have_bounded_retention(self):
        repo = Path(__file__).resolve().parent.parent
        found = {}
        for filename in ("update_environment.yml", "update_fast_live.yml"):
            lines = (repo / ".github" / "workflows" / filename).read_text().splitlines()
            index = 0
            while index < len(lines):
                if "uses: actions/upload-artifact@" in lines[index]:
                    indent = len(lines[index]) - len(lines[index].lstrip())
                    block = []
                    scan = index + 1
                    while scan < len(lines):
                        nxt = lines[scan]
                        if (nxt.strip().startswith("- ")
                                and len(nxt) - len(nxt.lstrip()) <= indent):
                            break
                        block.append(nxt)
                        scan += 1
                    name = next((b.split("name:", 1)[1].strip()
                                 for b in block if b.strip().startswith("name:")),
                                None)
                    retention = next((int(b.split(":", 1)[1].strip())
                                      for b in block
                                      if b.strip().startswith("retention-days:")),
                                     None)
                    if name and name.startswith("site-"):
                        found[name] = retention
                    index = scan
                else:
                    index += 1
        self.assertTrue(found)
        for name, retention in found.items():
            self.assertIsNotNone(retention, f"{name}: unbounded retention")
            self.assertEqual(retention, 1,
                             f"{name}: zero-retention policy requires 1-day cap")
        for name in ("site-precipitation_na", "site-cloud_cover_na",
                     "site-snow_coverage", "site-wave_height"):
            self.assertEqual(found.get(name), 1, name)

    def test_retired_continental_is_carried_but_not_expected(self):
        write_product(self.baseline, "wind_na_continental", "wind-continental")
        self.assertIn("wind_na_continental", pp.product_dirs(self.baseline / "site"))
        self.assertNotIn("wind_na_continental",
                         pp.active_products(self.baseline / "site"))
        report = pp.assemble(self.baseline, [], self.out, base_url=BASE)
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertEqual(report["verification"]["active_products"], 2)
        self.assertIn("wind_na_continental",
                      report["retired_products_present"])

    def test_canonical_baseline_config_shape(self):
        repo = Path(__file__).resolve().parent.parent
        config = json.loads((repo / "config" / "canonical_baseline.json").read_text())
        self.assertEqual(config["artifact_id"], "17373779990")
        self.assertRegex(config["archive_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(config["payload_manifest_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(config["payload_file_count"], 257)
        self.assertEqual(config["payload_total_bytes"], 105425846)

    def test_real_current_site_baseline(self):
        repo = Path(__file__).resolve().parent.parent
        out = self.root / "real"
        report = pp.assemble(repo, [], out, base_url=(
            "https://wyattleathorn7.github.io/great-lakes-live-environment"))
        self.assertTrue(report["verification"]["ok"], report["verification"])
        self.assertGreaterEqual(report["verification"]["products"], 50)
        self.assertEqual(report["verification"]["manifest_sha256"],
                         "bf63f5d6c1739f4bdd977df039c5679531a08bac7cf88a665de96eb91bf812d9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
