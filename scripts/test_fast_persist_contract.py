#!/usr/bin/env python3
"""Regression tests for the fast-lane persistence contract.

The fast lane has three contracts that must agree or a legitimate layer
stops updating silently:

* what ``.github/workflows/update_fast_live.yml`` uploads as an artifact,
* what ``persist_fast_outputs.py`` accepts into main,
* what ``site_asset_contract.py`` / ``verify_site_integrity.py`` allow the
  published site to contain.

These tests build synthetic artifacts (never touching the real site or
Pages), and assert the three definitions agree, that legacy Continental
output cannot re-enter, and that persistence is atomic, isolated per
product and safe on push rejection.

Run: python scripts/test_fast_persist_contract.py
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import deployment_state  # noqa: E402
import persist_fast_outputs  # noqa: E402
import site_asset_contract  # noqa: E402
import verify_site_integrity  # noqa: E402
from version_token import source_token  # noqa: E402

BASE = "https://example.github.io/repo"
PROC = "2026-12-18 08:10 AM EST"
PRODUCTS = {
    "precipitation_na": {
        "kml": "North_America_Live_Precipitation.kml",
        "version": "na-precip-20261218-1310-r13",
    },
    "cloud_cover_na": {
        "kml": "North_America_Live_Cloud_Cover.kml",
        "version": "cloudIR-GOES-19-20261218T1310-v9",
    },
}
FAST_ARTIFACTS = {
    "precipitation_na": "site-precipitation_na",
    "cloud_cover_na": "site-cloud_cover_na",
}


def make_png(color=(20, 120, 200, 180), size=(8, 8)):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def metadata(product, version, *, legend_size=(8, 8)):
    return {
        "product": product,
        "title": product,
        "source_version": version,
        "data_time_utc": "2026-12-18 13:10 UTC",
        "processing_time_utc": PROC,
        "observation_time_utc": "2026-12-18 13:10 UTC",
        "legend_size": list(legend_size),
    }


def entry_kml(product, kml_name):
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>{product}</name>"
        "<description><![CDATA["
        f'<img src="{BASE}/{product}/legend.png" width="600">]]></description>'
        "<NetworkLink><name>live</name><Link>"
        f"<href>{BASE}/kml/live/{kml_name}</href>"
        "<refreshMode>onInterval</refreshMode>"
        "<refreshInterval>300</refreshInterval>"
        "</Link></NetworkLink></Document></kml>")


def live_kml(product, kml_name, token):
    overlays = []
    for suffix in site_asset_contract.NA_LIVE_COVERAGE_SUFFIXES:
        overlay_dir = f"{product}{suffix}"
        overlays.append(
            "<GroundOverlay>"
            f"<name>{overlay_dir}</name>"
            "<Icon>"
            f"<href>{BASE}/{overlay_dir}/current.png?v={token}</href>"
            "<refreshMode>onInterval</refreshMode>"
            "<refreshInterval>300</refreshInterval>"
            "</Icon>"
            "<LatLonBox><north>90</north><south>-90</south>"
            "<east>180</east><west>-180</west></LatLonBox>"
            "</GroundOverlay>")
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>{product}</name>"
        "<description><![CDATA["
        f'<img src="{BASE}/{product}/legend.png" width="600">]]></description>'
        + "".join(overlays) + "</Document></kml>")


def write_tree(root, files):
    for rel, data in files.items():
        path = Path(root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            data = data.encode()
        path.write_bytes(data)


def coverage_dir_files(product, suffix, version):
    directory = f"site/{product}{suffix}"
    return {
        f"{directory}/current.png": make_png(size=(1800, 1175)),
        f"{directory}/legend.png": make_png(),
        f"{directory}/metadata.json": json.dumps(metadata(product, version)),
    }


def build_fast_artifact(root, product, *, version=None, token=None,
                        include_continental=False, provenance=False,
                        extra_files=None):
    """Create one synthetic fast-lane artifact tree; return its root."""
    spec = PRODUCTS[product]
    version = version or spec["version"]
    token = token if token is not None else source_token(version)
    files = {}
    for suffix in site_asset_contract.NA_LIVE_COVERAGE_SUFFIXES:
        files.update(coverage_dir_files(product, suffix, version))
    if provenance:
        files[f"site/{product}/provenance.png"] = make_png()
    if include_continental:
        files.update(coverage_dir_files(product, "_continental", version))
    files.update(extra_files or {})
    files[f"site/kml/{spec['kml']}"] = entry_kml(product, spec["kml"])
    files[f"site/kml/live/{spec['kml']}"] = live_kml(
        product, spec["kml"], token)
    files[f"kml/{spec['kml']}"] = entry_kml(product, spec["kml"])
    files[f"output/state/{product}.json"] = json.dumps(
        {"model_cycle": "2026-12-18 13:10 UTC", "source_id": version})
    write_tree(root, files)
    return Path(root)


def artifact_upload_paths(workflow_text, artifact_name):
    """Site/kml/state paths uploaded for one upload-artifact block."""
    lines = workflow_text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == f"name: {artifact_name}":
            start = index
            break
    if start is None:
        raise AssertionError(f"artifact {artifact_name!r} not found in workflow")
    for index in range(start, len(lines)):
        line = lines[index]
        if line.strip() != "path: |":
            continue
        indent = len(line) - len(line.lstrip())
        paths = []
        for candidate in lines[index + 1:]:
            if not candidate.strip():
                continue
            if len(candidate) - len(candidate.lstrip()) <= indent:
                break
            paths.append(candidate.strip())
        return paths
    raise AssertionError(f"no path block after {artifact_name!r}")


def upload_covers(paths, rel):
    return any(rel == path or rel.startswith(path.rstrip("/") + "/")
               for path in paths)


class PersistContractUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _plan(self, artifacts):
        return persist_fast_outputs.plan_isolated(artifacts)

    def test_valid_precipitation_artifact_is_accepted(self):
        artifact = build_fast_artifact(self.root / "precip", "precipitation_na")
        planned, rejected = self._plan({"precipitation_na": artifact})
        self.assertEqual(rejected, {})
        self.assertIn("site/precipitation_na/current.png", planned)
        self.assertIn("site/precipitation_na_basin/metadata.json", planned)
        self.assertIn("site/precipitation_na_global/metadata.json", planned)
        self.assertIn("site/kml/live/North_America_Live_Precipitation.kml",
                      planned)

    def test_valid_cloud_artifact_including_provenance_is_accepted(self):
        artifact = build_fast_artifact(
            self.root / "cloud", "cloud_cover_na", provenance=True)
        planned, rejected = self._plan({"cloud_cover_na": artifact})
        self.assertEqual(rejected, {})
        self.assertIn("site/cloud_cover_na/provenance.png", planned)

    def test_legacy_continental_artifact_is_rejected(self):
        for product in PRODUCTS:
            with self.subTest(product=product):
                artifact = build_fast_artifact(
                    self.root / f"legacy-{product}", product,
                    include_continental=True)
                planned, rejected = self._plan({product: artifact})
                self.assertEqual(planned, {})
                self.assertIn(product, rejected)
                self.assertIn("unexpected artifact paths", rejected[product])
                self.assertIn("_continental", rejected[product])

    def test_unexpected_file_is_rejected(self):
        artifact = build_fast_artifact(
            self.root / "stray", "precipitation_na",
            extra_files={"site/precipitation_na/stray.bin": b"junk"})
        planned, rejected = self._plan({"precipitation_na": artifact})
        self.assertEqual(planned, {})
        self.assertIn("site/precipitation_na/stray.bin", rejected["precipitation_na"])

    def test_unsanitized_metadata_version_matches_sanitized_kml_token(self):
        raw = "cloudIR-GOES-19@20261218T1310+VIIRS@2026-12-18-v9"
        artifact = build_fast_artifact(
            self.root / "rawtoken", "cloud_cover_na", version=raw)
        planned, rejected = self._plan({"cloud_cover_na": artifact})
        self.assertEqual(rejected, {})
        self.assertTrue(planned)

    def test_stale_kml_token_is_rejected(self):
        artifact = build_fast_artifact(
            self.root / "stale", "precipitation_na",
            token="na-precip-20261217-0000-r13")
        planned, rejected = self._plan({"precipitation_na": artifact})
        self.assertEqual(planned, {})
        self.assertIn("token", rejected["precipitation_na"])


class ContractAgreementTests(unittest.TestCase):
    """The workflow, the validator and the site contract define one contract."""

    def test_persist_allowlist_uses_the_shared_site_contract(self):
        self.assertEqual(
            persist_fast_outputs.SITE_FILES,
            site_asset_contract.PRODUCT_ASSETS
            + site_asset_contract.OPTIONAL_PRODUCT_ASSETS)
        self.assertEqual(persist_fast_outputs.COVERAGE,
                         site_asset_contract.NA_LIVE_COVERAGE_SUFFIXES)

    def test_build_kml_coverage_matches_shared_contract(self):
        import build_kml
        suffixes = {""} | {
            f"_{build_kml.COVERAGE_DIR_SUFFIX[mode]}"
            for mode in build_kml.COVERAGE_DISPLAY}
        self.assertEqual(
            tuple(sorted(suffixes)),
            tuple(sorted(site_asset_contract.NA_LIVE_COVERAGE_SUFFIXES)))

    def test_fast_workflow_uploads_match_persistence_contract(self):
        workflow = (REPO / ".github/workflows/update_fast_live.yml").read_text()
        for product, artifact_name in FAST_ARTIFACTS.items():
            with self.subTest(product=product):
                paths = artifact_upload_paths(workflow, artifact_name)
                self.assertFalse(
                    [p for p in paths if "_continental" in p], paths)
                site_dirs = {p for p in paths
                             if p.startswith("site/")
                             and not p.startswith("site/kml/")}
                self.assertEqual(
                    site_dirs,
                    {f"site/{product}{suffix}"
                     for suffix in persist_fast_outputs.COVERAGE})

    def test_full_workflow_uploads_no_retired_continental_layers(self):
        workflow = (REPO / ".github/workflows/update_environment.yml").read_text()
        for product, artifact_name in FAST_ARTIFACTS.items():
            with self.subTest(product=product):
                paths = artifact_upload_paths(workflow, artifact_name)
                self.assertFalse([p for p in paths if "_continental" in p], paths)
                for suffix in persist_fast_outputs.COVERAGE:
                    self.assertIn(f"site/{product}{suffix}", paths)
        for product, artifact_name in (
                ("wind_na", "site-wind_na"),
                ("air_temperature_na", "site-air_temperature_na")):
            with self.subTest(product=product):
                paths = artifact_upload_paths(workflow, artifact_name)
                self.assertFalse([p for p in paths if "_continental" in p], paths)
                self.assertIn(f"site/{product}", paths)
                self.assertIn(f"site/{product}_basin", paths)
                self.assertIn(f"site/{product}_global", paths)

    def test_every_uploaded_fast_path_is_persisted(self):
        """Artifact discovery and the persistence allowlist agree file-wise."""
        workflow = (REPO / ".github/workflows/update_fast_live.yml").read_text()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for product, artifact_name in FAST_ARTIFACTS.items():
            with self.subTest(product=product):
                artifact = build_fast_artifact(
                    Path(tmp.name) / product, product, provenance=True)
                paths = artifact_upload_paths(workflow, artifact_name)
                files = [p.relative_to(artifact).as_posix()
                         for p in artifact.rglob("*") if p.is_file()]
                uncovered = [rel for rel in files
                             if not upload_covers(paths, rel)]
                self.assertEqual(uncovered, [])
                planned, rejected = persist_fast_outputs.plan_isolated(
                    {product: artifact})
                self.assertEqual(rejected, {})
                self.assertEqual(set(planned), set(files))


def git(*args, cwd=None, check=True):
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                            text=True)
    if check and result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr}")
    return result


class GitFixture:
    """A checkout with an origin bare remote and a seeded main branch."""

    def __init__(self, root):
        self.root = Path(root)
        self.remote = self.root / "remote.git"
        self.checkout = self.root / "checkout"
        git("init", "--bare", "-b", "main", str(self.remote))
        git("init", "-b", "main", str(self.checkout))
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        (self.checkout / "README.md").write_text("seed\n")
        self.git("add", "-A")
        self.git("commit", "-m", "seed")
        self.git("remote", "add", "origin", str(self.remote))
        self.git("push", "-u", "origin", "main")

    def git(self, *args, check=True, cwd=None):
        return git(*args, cwd=cwd or self.checkout, check=check)

    def remote_main(self):
        return self.git("rev-parse", "main", cwd=self.remote).stdout.strip()

    def head(self):
        return self.git("rev-parse", "HEAD").stdout.strip()

    def committed_paths(self, rev="HEAD"):
        out = self.git("show", "--format=", "--name-only", rev).stdout
        return sorted(p for p in out.splitlines() if p)

    def advance_remote(self):
        """Push a new commit so the checkout's next push is not fast-forward."""
        other = self.root / "other"
        git("clone", str(self.remote), str(other))
        git("config", "user.name", "test", cwd=other)
        git("config", "user.email", "test@example.invalid", cwd=other)
        (other / "ahead.txt").write_text("ahead\n")
        git("add", "-A", cwd=other)
        git("commit", "-m", "ahead", cwd=other)
        git("push", "origin", "main", cwd=other)
        return git("rev-parse", "main", cwd=other).stdout.strip()


class PersistTransactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fixture = GitFixture(self.root / "repo")
        self.state = self.root / "deployment_state.json"
        self.state.write_text(json.dumps(deployment_state.empty_state()))

    def _persist(self, *artifacts, extra=()):
        args = ["--checkout", str(self.fixture.checkout)]
        for product, path in artifacts:
            args += ["--artifact", f"{product}={path}"]
        args += ["--state", str(self.state), "--push", "--allow-generated-commit",
                 "--commit-message", "test persist", *extra]
        return persist_fast_outputs.main(args)

    def test_all_valid_artifacts_persist_as_one_atomic_commit(self):
        precip = build_fast_artifact(self.root / "precip", "precipitation_na")
        cloud = build_fast_artifact(
            self.root / "cloud", "cloud_cover_na", provenance=True)
        before = self.fixture.head()
        self.assertEqual(self._persist(
            ("precipitation_na", precip), ("cloud_cover_na", cloud)), 0)
        after = self.fixture.head()
        self.assertNotEqual(before, after)
        self.assertEqual(
            self.fixture.git("rev-list", "--count", "HEAD").stdout.strip(), "2")
        committed = set(self.fixture.committed_paths())
        self.assertIn("site/precipitation_na/metadata.json", committed)
        self.assertIn("site/cloud_cover_na/provenance.png", committed)
        self.assertEqual(self.fixture.remote_main(), after)
        # Nothing outside the two artifacts changed.
        self.assertTrue(all(p.startswith(("site/", "kml/", "output/"))
                            for p in committed), committed)

    def test_rejected_layer_does_not_block_valid_layer(self):
        import contextlib
        bad = build_fast_artifact(
            self.root / "bad", "precipitation_na", include_continental=True)
        good = build_fast_artifact(
            self.root / "good", "cloud_cover_na", provenance=True)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = self._persist(
                ("precipitation_na", bad), ("cloud_cover_na", good))
        self.assertEqual(rc, persist_fast_outputs.PARTIAL_EXIT)
        committed = self.fixture.committed_paths()
        expected = {p.relative_to(good).as_posix()
                    for p in good.rglob("*") if p.is_file()}
        self.assertEqual(set(committed), expected)
        self.assertFalse([p for p in committed if "precipitation" in p])
        self.assertEqual(self.fixture.remote_main(), self.fixture.head())
        # The rejection was loud, not silent.
        self.assertIn("REJECT precipitation_na", stderr.getvalue())
        self.assertIn("PARTIAL", stderr.getvalue())

    def test_all_rejected_writes_nothing(self):
        bad = build_fast_artifact(
            self.root / "bad", "precipitation_na", include_continental=True)
        before = self.fixture.head()
        rc = self._persist(("precipitation_na", bad))
        self.assertEqual(rc, 1)
        self.assertEqual(self.fixture.head(), before)
        self.assertEqual(self.fixture.remote_main(), before)
        status = self.fixture.git("status", "--porcelain").stdout
        self.assertEqual(status.strip(), "")
        self.assertFalse((self.fixture.checkout / "site").exists())

    def test_push_rejection_leaves_remote_unchanged(self):
        artifact = build_fast_artifact(self.root / "precip", "precipitation_na")
        advanced = self.fixture.advance_remote()
        rc = self._persist(("precipitation_na", artifact))
        self.assertEqual(rc, 1)
        self.assertEqual(self.fixture.remote_main(), advanced)
        remote_paths = self.fixture.git(
            "show", "--format=", "--name-only", "main", cwd=self.fixture.remote
        ).stdout.splitlines()
        self.assertFalse([p for p in remote_paths if p.startswith("site/")])
        # The local commit exists but was never published.
        self.assertNotEqual(self.fixture.head(), advanced)


class CompletePublishingPathTests(unittest.TestCase):
    """Artifact -> validation -> persist -> site/version/KML -> deploy payload."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fixture = GitFixture(self.root / "repo")
        self.state = self.root / "deployment_state.json"
        self.state.write_text(json.dumps(deployment_state.empty_state()))
        # Seed the checkout with the previous (older) published site tree.
        old_precip = build_fast_artifact(
            self.root / "old-precip", "precipitation_na",
            version="na-precip-20261218-1000-r13")
        old_cloud = build_fast_artifact(
            self.root / "old-cloud", "cloud_cover_na",
            version="cloudIR-GOES-19-20261218T1000-v9", provenance=True)
        self._merge_into_checkout(old_precip)
        self._merge_into_checkout(old_cloud)
        (self.fixture.checkout / "site" / "index.html").write_text(
            "<html>live</html>")
        (self.fixture.checkout / "site" / ".nojekyll").write_bytes(b"")
        self.fixture.git("add", "-A")
        self.fixture.git("commit", "-m", "previous site")

    def _merge_into_checkout(self, artifact):
        for path in artifact.rglob("*"):
            if path.is_file():
                rel = path.relative_to(artifact)
                target = self.fixture.checkout / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)

    def test_full_path_updates_versions_tokens_and_deploy_payload(self):
        new_precip = build_fast_artifact(
            self.root / "new-precip", "precipitation_na",
            version="na-precip-20261218-1310-r13")
        new_cloud = build_fast_artifact(
            self.root / "new-cloud", "cloud_cover_na",
            version="cloudIR-GOES-19@20261218T1310+VIIRS@2026-12-18-v10",
            provenance=True)
        rc = persist_fast_outputs.main([
            "--checkout", str(self.fixture.checkout),
            "--artifact", f"precipitation_na={new_precip}",
            "--artifact", f"cloud_cover_na={new_cloud}",
            "--state", str(self.state), "--push", "--allow-generated-commit",
            "--commit-message", "end-to-end persist"])
        self.assertEqual(rc, 0)
        site = self.fixture.checkout / "site"

        # Persistence landed in the correct site directories with the new
        # source versions (cloud keeps its raw @/+ form in metadata; the KML
        # token is the sanitized form).
        expected_versions = {
            "precipitation_na": "na-precip-20261218-1310-r13",
            "cloud_cover_na":
                "cloudIR-GOES-19@20261218T1310+VIIRS@2026-12-18-v10",
        }
        for product, version in expected_versions.items():
            meta = json.loads(
                (site / product / "metadata.json").read_text())
            self.assertEqual(meta["source_version"], version)
        self.assertTrue((site / "cloud_cover_na" / "provenance.png").is_file())
        self.assertFalse((site / "cloud_cover_na_continental").exists())
        self.assertFalse((site / "precipitation_na_continental").exists())

        # KML cache-busting tokens follow the new source versions.
        live_precip = (site / "kml" / "live"
                       / "North_America_Live_Precipitation.kml").read_text()
        live_cloud = (site / "kml" / "live"
                      / "North_America_Live_Cloud_Cover.kml").read_text()
        self.assertIn("?v=na-precip-20261218-1310-r13", live_precip)
        self.assertNotIn("?v=na-precip-20261218-1000-r13", live_precip)
        self.assertIn(
            "?v=cloudIR-GOES-19-20261218T1310-VIIRS-2026-12-18-v10",
            live_cloud)

        # Deployment artifact validation: the persisted site is deployable.
        self.assertEqual(
            verify_site_integrity.check_site(site, BASE, self.fixture.checkout),
            [])

        # The immutable deployment payload validates byte-for-byte too.
        stage = self.root / "pages-payload"
        # deploy_state_stage.sh calls `python`; some sandboxes only provide
        # `python3`, so expose the running interpreter under both names.
        bindir = self.root / "bin"
        bindir.mkdir(exist_ok=True)
        link = bindir / "python"
        if not link.exists():
            link.symlink_to(Path(sys.executable))
        env = dict(
            os.environ, SITE=str(site), STAGE_DIR=str(stage),
            PATH=str(bindir) + os.pathsep + str(Path(sys.executable).parent)
            + os.pathsep + os.environ.get("PATH", ""))
        subprocess.run(
            ["bash", str(SCRIPTS / "deploy_state_stage.sh")],
            env=env, check=True, capture_output=True, text=True)
        self.assertEqual(verify_site_integrity.check_site(stage, BASE), [])
        payload, payload_sha = deployment_state.payload_manifest(stage)
        self.assertTrue(payload and payload_sha)


class LiveBaselineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_materialize_from_live_server_and_fail_closed_on_missing(self):
        import functools
        import http.server
        import threading
        import fetch_live_baseline

        served = self.root / "served"
        (served / "wind_na").mkdir(parents=True)
        (served / "wind_na" / "current.png").write_bytes(b"wind-png")
        (served / "index.html").write_bytes(b"<html>ok</html>")
        (served / ".nojekyll").write_bytes(b"")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                    directory=str(served))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            out = self.root / "baseline"
            report = fetch_live_baseline.materialize(
                served, out, base, workers=2, attempts=1)
            self.assertEqual(report["files"], 2)
            self.assertTrue((out / ".nojekyll").is_file())
            self.assertEqual((out / ".nojekyll").read_bytes(), b"")
            self.assertEqual((out / "wind_na" / "current.png").read_bytes(), b"wind-png")
            checkout = self.root / "checkout"
            import shutil
            shutil.copytree(served, checkout)
            (served / "index.html").unlink()
            with self.assertRaises(RuntimeError):
                fetch_live_baseline.materialize(checkout, self.root / "missing",
                                                base, workers=2, attempts=1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
