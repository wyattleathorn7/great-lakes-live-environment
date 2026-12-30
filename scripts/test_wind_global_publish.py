#!/usr/bin/env python3
"""Publish-time Global Wind validation contract tests (offline).

Run: python scripts/test_wind_global_publish.py

Builds one real synthetic Global Wind generation, then mutates copies of the
publish tree to prove the staged-deployment contract fails closed on:
missing/corrupt/wrong-size tiles, missing KML references, wrong generation
identifiers, mixed-generation resources, blended/missing streamlines,
external/data URIs and incomplete staged payloads. Also proves Basin files
are byte-identical after validation and pruning, and that every publishing
workflow gates deployment on the integrity step.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = Path(__file__).resolve().parents[1]
BASE = "https://owner.github.io/repo"

import build_global_wind as gw  # noqa: E402
import integrate_global_wind_kml as integ  # noqa: E402
import verify_site_integrity  # noqa: E402
import wind_global_contract as contract  # noqa: E402
import publish_payload  # noqa: E402
import deployment_state  # noqa: E402
import publish_ledger  # noqa: E402

OWNER = "owner"
REPONAME = "repo"

BASIN_VERSION = "na-wind-20261230-1701-x"
LEGACY_WIND_KML = f"""<?xml version="1.0" encoding="utf-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>LIVE WIND</name>
    <Folder>
      <name>LIVE WIND</name>
      <GroundOverlay>
        <name>Global Coverage</name>
        <visibility>1</visibility>
        <Icon><href>{BASE}/wind_na/current.png?v={BASIN_VERSION}</href></Icon>
        <LatLonBox><north>90.0</north><south>-90.0</south><east>180.0</east><west>-180.0</west></LatLonBox>
      </GroundOverlay>
      <GroundOverlay>
        <name>Great Lakes Basin Coverage</name>
        <visibility>0</visibility>
        <Icon><href>{BASE}/wind_na_basin/current.png?v={BASIN_VERSION}</href></Icon>
        <LatLonBox><north>49.5</north><south>40.5</south><east>-73.5</east><west>-93.0</west></LatLonBox>
      </GroundOverlay>
    </Folder>
  </Document>
</kml>
"""


class SiteFixture:
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.template = cls.root / "template"
        field, token, when = gw.synthetic_field()
        cls.gen, cls.counts, cls.meta = gw.build(
            field, token, when, str(cls.template), BASE)
        site = cls.template
        # Basin product fixture: must stay byte-identical through all checks.
        basin = site / "wind_na_basin"
        basin.mkdir(parents=True)
        Image.new("RGB", (1800, 1175), (10, 40, 90)).save(
            basin / "current.png")
        (basin / "metadata.json").write_text(json.dumps({
            "product": "wind_na_basin",
            "title": "Basin Wind",
            "source_version": BASIN_VERSION,
            "data_time_utc": "2026-12-30T17:01:00Z",
            "processing_time_utc": "2026-12-30 05:10 PM UTC",
        }, sort_keys=True) + "\n")
        live_dir = site / "kml" / "live"
        live_dir.mkdir(parents=True)
        (live_dir / "North_America_Live_Wind.kml").write_text(
            LEGACY_WIND_KML)
        status = integ.integrate(str(site), BASE)
        assert "integrated" in status, status

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self._case = tempfile.TemporaryDirectory()
        self.site = Path(self._case.name) / "site"
        shutil.copytree(self.template, self.site)

    def tearDown(self):
        self._case.cleanup()

    @property
    def gen_dir(self):
        return self.site / "wind_global" / "generations" / self.gen

    def tile(self, band=23, tile=0):
        return self.gen_dir / "tiles" / f"band_{band:03d}_t{tile}.png"

    def failures(self, site=None):
        return contract.check_wind_global(site or self.site, BASE)

    def assertFails(self, needle, site=None):
        failures = self.failures(site)
        self.assertTrue(failures, "expected contract failure")
        joined = "\n".join(f"{rel}: {reason}" for rel, reason in failures)
        self.assertIn(needle, joined, joined)
        return failures


class WindPublishFixture(SiteFixture, unittest.TestCase):
    # ----------------------------------------------------------- valid tree
    def test_valid_site_passes_contract_and_site_integrity(self):
        self.assertEqual(self.failures(), [])
        self.assertEqual(
            verify_site_integrity.check_site(self.site, BASE, self.root), [])

    def test_basin_bytes_unchanged_by_validation(self):
        basin = self.site / "wind_na_basin"
        before = {p.name: p.read_bytes() for p in sorted(basin.iterdir())}
        self.assertEqual(self.failures(), [])
        after = {p.name: p.read_bytes() for p in sorted(basin.iterdir())}
        self.assertEqual(before, after)

    # ----------------------------------------------------------- PNG checks
    def test_missing_tile_png_rejected(self):
        self.tile().unlink()
        failures = self.assertFails("missing generation resources")
        self.assertTrue(any("band_023_t0.png" in rel or
                            "band_023_t0.png" in reason
                            for rel, reason in failures))

    def test_corrupt_tile_png_rejected(self):
        self.tile().write_bytes(b"\x89PNG\r\n\x1a\n" + b"not-a-png" * 20)
        failures = self.assertFails("PNG")
        self.assertTrue(any("band_023_t0.png" in rel
                            for rel, _reason in failures))

    def test_truncated_tile_png_rejected(self):
        data = self.tile().read_bytes()
        self.tile().write_bytes(data[: len(data) // 2])
        self.assertFails("band_023_t0.png")

    def test_wrong_tile_dimensions_rejected(self):
        Image.new("RGBA", (1024, 45), (0, 0, 0, 0)).save(self.tile())
        self.assertFails("tile size")

    def test_gradient_missing_from_combined_tile_rejected(self):
        Image.new("RGBA", (2048, 89), (255, 255, 255, 255)).save(self.tile())
        self.assertFails("gradient layer missing")

    def test_streamlines_missing_from_combined_tile_rejected(self):
        # Field-only tile: gradient present, no pure white lines.
        Image.new("RGBA", (2048, 89), (27, 79, 216, 205)).save(self.tile())
        self.assertFails("streamlines missing from combined tile")

    def test_blended_streamline_pixel_rejected(self):
        image = Image.open(self.tile()).convert("RGBA")
        pixels = image.load()
        for y in range(image.height):
            for x in range(image.width):
                r, g, b, a = pixels[x, y]
                if (r, g, b, a) == (255, 255, 255, 255):
                    pixels[x, y] = (255, 255, 255, 128)  # partial alpha
                    break
            else:
                continue
            break
        image.save(self.tile())
        self.assertFails("blended or unexpected visible pixel")

    def test_antialiased_streamline_rejected_as_unexpected_colour(self):
        image = Image.open(self.tile()).convert("RGBA")
        pixels = image.load()
        for y in range(image.height):
            for x in range(image.width):
                r, g, b, a = pixels[x, y]
                if (r, g, b, a) == (255, 255, 255, 255):
                    pixels[x, y] = (230, 230, 230, 255)  # grey line
                    break
            else:
                continue
            break
        image.save(self.tile())
        self.assertFails("blended or unexpected visible pixel")

    # ----------------------------------------------------------- KML checks
    def test_missing_child_kml_rejected(self):
        (self.gen_dir / "children" / "child_010.kml").unlink()
        self.assertFails("child_010.kml")

    def test_missing_child_reference_in_parent_rejected(self):
        parent = self.gen_dir / "parent.kml"
        text = parent.read_text()
        link = re.search(
            r"<NetworkLink><name>Child 010.*?</NetworkLink>", text, re.S)
        self.assertIsNotNone(link)
        parent.write_text(text.replace(link.group(0), ""))
        self.assertFails("child_010.kml")

    def test_child_with_missing_tile_overlay_rejected(self):
        child = self.gen_dir / "children" / "child_010.kml"
        text = child.read_text()
        overlay = re.search(r"<GroundOverlay>.*?</GroundOverlay>", text, re.S)
        self.assertIsNotNone(overlay)
        child.write_text(text.replace(overlay.group(0), "", 1))
        self.assertFails("expected 4 GroundOverlays")

    def test_tile_href_to_missing_png_rejected(self):
        # Rename a tile: href now does not resolve and inventory is short.
        self.tile().rename(self.tile().with_name("renamed.png"))
        failures = self.assertFails("missing generation resources")
        self.assertTrue(any("band_023_t0.png" in reason or
                            "band_023_t0.png" in rel
                            for rel, reason in failures))

    def test_external_or_data_uri_href_rejected(self):
        child = self.gen_dir / "children" / "child_000.kml"
        text = child.read_text()
        text = text.replace(
            "tiles/band_000_t0.png",
            "data:image/png;base64,AAAA", 1)
        child.write_text(text)
        self.assertFails("data URI")

    def test_geographic_bounds_mismatch_rejected(self):
        child = self.gen_dir / "children" / "child_000.kml"
        child.write_text(child.read_text().replace(
            "<north>90</north>", "<north>89</north>", 1))
        self.assertFails("LatLonBox mismatch")

    def test_no_second_global_entry_in_live_wind(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        text = live.read_text()
        extra = (
            f'<NetworkLink><name>Global Coverage</name><Link>'
            f'<href>{BASE}/wind_global/loader.kml</href></Link>'
            f'</NetworkLink>')
        live.write_text(text.replace("</Folder>", extra + "</Folder>", 1))
        self.assertFails("expected exactly one Global Coverage NetworkLink")

    def test_legacy_global_overlay_in_live_wind_rejected(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        live.write_text(LEGACY_WIND_KML)
        self.assertFails("legacy Global Coverage GroundOverlay")

    # ----------------------------------------------------- generation checks
    def test_metadata_generation_mismatch_rejected(self):
        meta = self.site / "wind_global" / "metadata.json"
        data = json.loads(meta.read_text())
        data["generation"] = "0" * 16
        meta.write_text(json.dumps(data))
        self.assertFails("metadata generation")

    def test_loader_pointing_to_missing_generation_rejected(self):
        loader = self.site / "wind_global" / "loader.kml"
        loader.write_text(loader.read_text().replace(
            self.gen, "f" * 16))
        meta = self.site / "wind_global" / "metadata.json"
        data = json.loads(meta.read_text())
        data["generation"] = "f" * 16
        meta.write_text(json.dumps(data))
        self.assertFails("loader generation directory missing")

    def test_mixed_tile_from_another_band_rejected(self):
        # Same size, valid white pixels, but not the content of this cell:
        # the content-addressed generation id no longer matches the payload.
        shutil.copyfile(self.gen_dir / "tiles" / "band_010_t0.png",
                        self.tile())
        self.assertFails("generation id does not match its staged PNG payload")

    def test_stale_generation_directory_rejected_then_pruned(self):
        stale = self.site / "wind_global" / "generations" / "deadbeefdeadbeef"
        (stale / "tiles").mkdir(parents=True)
        (stale / "tiles" / "old.png").write_bytes(b"old")
        stale_top = self.site / "wind_global" / "streamlet_raster"
        stale_top.mkdir()
        (stale_top / "band_000_t0.png").write_bytes(b"legacy")
        basin = self.site / "wind_na_basin"
        basin_before = {p.name: p.read_bytes() for p in sorted(basin.iterdir())}
        self.assertFails("stale or mixed generation resource")
        removed = contract.prune_stale_generations(self.site, BASE)
        self.assertIn(
            "wind_global/generations/deadbeefdeadbeef", removed)
        self.assertIn("wind_global/streamlet_raster", removed)
        self.assertEqual(self.failures(), [])
        self.assertEqual(
            basin_before,
            {p.name: p.read_bytes() for p in sorted(basin.iterdir())})

    # ------------------------------------------------ deployment boundary
    def test_staged_payload_contract_blocks_invalid_generation(self):
        stage = Path(self._case.name) / "staged"
        shutil.copytree(self.site, stage)
        self.assertEqual(
            verify_site_integrity.check_site(stage, BASE, stage), [])
        self.assertEqual(verify_site_integrity.main([
            "--site", str(stage), "--base-url", BASE,
            "--repo-root", str(stage)]), 0)
        # Corrupt one staged tile: validation must fail (exit 1) so every
        # workflow step after it (intent, upload, deploy) is skipped.
        staged_tile = (stage / "wind_global" / "generations" / self.gen
                       / "tiles" / "band_000_t0.png")
        staged_tile.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        failures = verify_site_integrity.check_site(stage, BASE, stage)
        self.assertTrue(failures)
        self.assertTrue(any("wind_global" in rel for rel, _r in failures))
        self.assertEqual(verify_site_integrity.main([
            "--site", str(stage), "--base-url", BASE,
            "--repo-root", str(stage)]), 1)

    def test_incomplete_staged_payload_missing_tile_rejected(self):
        stage = Path(self._case.name) / "staged"
        shutil.copytree(self.site, stage)
        (stage / "wind_global" / "generations" / self.gen / "tiles"
         / "band_045_t3.png").unlink()
        self.assertEqual(verify_site_integrity.main([
            "--site", str(stage), "--base-url", BASE,
            "--repo-root", str(stage)]), 1)

    def test_publish_payload_verifier_rejects_invalid_wind_global(self):
        payload = Path(self._case.name) / "payload"
        shutil.copytree(self.site, payload / "site")
        (payload / "site" / "index.html").write_text("<html>ok</html>\n")
        (payload / "site" / ".nojekyll").write_bytes(b"")
        root_kml = payload / "site" / "kml" / "North_America_Live_Wind.kml"
        root_kml.write_text((payload / "site" / "kml" / "live"
                             / "North_America_Live_Wind.kml").read_text())
        report = publish_payload.verify_payload(payload, base_url=BASE)
        self.assertTrue(report["ok"], report["failures"])
        # Corrupt the staged tile and re-verify.
        (payload / "site" / "wind_global" / "generations" / self.gen
         / "tiles" / "band_000_t0.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        report = publish_payload.verify_payload(payload, base_url=BASE)
        self.assertFalse(report["ok"])
        self.assertTrue(any("wind_global" in failure
                            for failure in report["failures"]),
                        report["failures"])

    def test_cli_prune_then_validate_exit_codes(self):
        stale = (self.site / "wind_global" / "generations" / ("a" * 16))
        stale.mkdir()
        (stale / "x").write_bytes(b"x")
        self.assertEqual(contract.main(["--site", str(self.site),
                                        "--base-url", BASE]), 1)
        self.assertEqual(contract.main(["--site", str(self.site),
                                        "--base-url", BASE, "--prune"]), 0)
        self.assertFalse(stale.exists())
        self.tile().write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        self.assertEqual(contract.main(["--site", str(self.site),
                                        "--base-url", BASE]), 1)


def workflow_step_run(workflow_name, step_name):
    """Extract the literal run: script of a named workflow step."""
    text = (REPO / ".github" / "workflows" / workflow_name).read_text()
    lines = text.splitlines()
    marker = f"      - name: {step_name}"
    if marker not in lines:
        raise AssertionError(
            f"step {step_name!r} not found in {workflow_name}")
    body = []
    for line in lines[lines.index(marker) + 1:]:
        if line.startswith("      - ") or line.startswith("      #"):
            break
        body.append(line)
    script = None
    index = 0
    while index < len(body):
        stripped = body[index].strip()
        if stripped == "run: |":
            block = []
            index += 1
            while index < len(body):
                line = body[index]
                if line.strip() and not line.startswith("          "):
                    break
                block.append(line[10:] if line.strip() else "")
                index += 1
            script = "\n".join(block)
            break
        if stripped.startswith("run: "):
            script = stripped[len("run: "):]
            break
        index += 1
    if not script:
        raise AssertionError(
            f"no run script in step {step_name!r} of {workflow_name}")
    return script


def render_workflow_script(script, runner_temp):
    return (script.replace("${{ runner.temp }}", str(runner_temp))
            .replace("${{ github.repository_owner }}", OWNER)
            .replace("${{ github.event.repository.name }}", REPONAME))


class DeploymentProtocolTests(SiteFixture, unittest.TestCase):
    """Run the real workflow run: steps and the deployment-state protocol."""

    def run_step(self, workflow, step, runner_temp=None, cwd=REPO,
                 extra_env=None):
        temp = Path(self._case.name)
        bindir = temp / "bin"
        bindir.mkdir(exist_ok=True)
        link = bindir / "python"
        if not link.exists():
            link.symlink_to(Path(sys.executable))
        env = dict(os.environ)
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        env["RUNNER_TEMP"] = str(runner_temp or temp)
        env.update(extra_env or {})
        script = render_workflow_script(
            workflow_step_run(workflow, step), runner_temp or temp)
        return subprocess.run(
            ["bash", "-c", script], cwd=str(cwd), env=env,
            capture_output=True, text=True)

    def stage_fast_payload(self, temp):
        return self.run_step(
            "update_fast_live.yml", "Stage immutable deployment payload",
            runner_temp=temp,
            extra_env={"STAGE_DIR": str(temp / "pages-payload"),
                       "SITE": str(self.site)})

    def verify_fast_payload(self, temp):
        return self.run_step(
            "update_fast_live.yml",
            "Verify staged Pages payload integrity", runner_temp=temp)

    def test_fast_lane_stage_and_verify_steps_gate_staged_payload(self):
        temp = Path(self._case.name)
        result = self.stage_fast_payload(temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(
            (temp / "pages-payload" / "wind_global" / "loader.kml").is_file())
        result = self.verify_fast_payload(temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 failure(s)", result.stdout)
        # Invalid wind_global in the candidate: stage succeeds, the staged
        # payload verify step exits non-zero so later steps are skipped.
        self.tile().write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        result = self.stage_fast_payload(temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = self.verify_fast_payload(temp)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("wind_global", result.stdout)

    def test_main_publish_prune_step_runs_and_fails_closed(self):
        work = Path(self._case.name) / "work"
        work.mkdir()
        (work / "scripts").symlink_to(REPO / "scripts")
        shutil.copytree(self.site, work / "site")
        stale = (work / "site" / "wind_global" / "generations"
                 / ("c" * 16))
        stale.mkdir()
        (stale / "old.bin").write_bytes(b"old")
        step = "Prune stale Global Wind generations and validate contract"
        result = self.run_step("update_environment.yml", step, cwd=work)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(stale.exists())
        self.assertIn("wind_global contract: OK", result.stdout)
        tile = (work / "site" / "wind_global" / "generations" / self.gen
                / "tiles" / "band_000_t0.png")
        tile.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        result = self.run_step("update_environment.yml", step, cwd=work)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("wind_global contract: FAILED", result.stdout)

    def test_recovery_artifact_verify_step_requires_valid_wind_global(self):
        temp = Path(self._case.name)
        shutil.copytree(self.site, temp / "payload")
        result = self.run_step(
            "deploy_artifact_only.yml",
            "Verify staged payload site integrity", runner_temp=temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shutil.rmtree(temp / "payload")
        shutil.copytree(self.site, temp / "payload")
        (temp / "payload" / "wind_global" / "generations" / self.gen
         / "tiles" / "band_000_t0.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        result = self.run_step(
            "deploy_artifact_only.yml",
            "Verify staged payload site integrity", runner_temp=temp)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("wind_global", result.stdout)

    def test_failed_wind_validation_preserves_previous_live_deployment(self):
        temp = Path(self._case.name)
        live = temp / "live"
        shutil.copytree(self.template, live)
        live_manifest, live_sha = deployment_state.payload_manifest(live)
        # Previous successful deployment (run 1) recorded in the state file.
        state = deployment_state.empty_state()
        state = deployment_state.begin(
            state, publish_ledger.capture(live), run_id="1", commit="c0",
            job="fast_publish", payload=live_manifest, payload_sha=live_sha)
        state = deployment_state.finish(
            state, status="success", run_id="1",
            page_url="https://owner.github.io/repo/")
        state_path = temp / "deployment_state.json"
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True))
        state_before = state_path.read_bytes()
        live_before = {p.relative_to(live).as_posix(): p.read_bytes()
                       for p in live.rglob("*") if p.is_file()}

        # Run 2 candidate with a corrupt Global Wind tile.
        self.tile().write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        self.assertEqual(self.stage_fast_payload(temp).returncode, 0)
        bad_sha = deployment_state.payload_manifest(
            temp / "pages-payload")[1]
        self.assertNotEqual(bad_sha, live_sha)
        result = self.verify_fast_payload(temp)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("wind_global", result.stdout)
        # The failed step skips every later step: no deployment intent is
        # recorded, deployment state is byte-identical, and the previous live
        # payload is still intact and still passes site integrity.
        self.assertEqual(state_path.read_bytes(), state_before)
        loaded = deployment_state.load(state_path)
        self.assertIsNone(loaded.get("pending"))
        self.assertEqual(loaded["deployed"], state["deployed"])
        self.assertEqual(loaded["revision"], state["revision"])
        self.assertEqual(
            {p.relative_to(live).as_posix(): p.read_bytes()
             for p in live.rglob("*") if p.is_file()},
            live_before)
        self.assertEqual(
            verify_site_integrity.check_site(live, BASE, temp), [])

        # A valid candidate passes the same verify step and can record intent.
        shutil.copyfile(
            self.template / "wind_global" / "generations" / self.gen
            / "tiles" / self.tile().name, self.tile())
        self.assertEqual(self.stage_fast_payload(temp).returncode, 0)
        result = self.verify_fast_payload(temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        good_manifest, good_sha = deployment_state.payload_manifest(
            temp / "pages-payload")
        next_state = deployment_state.begin(
            state, publish_ledger.capture(temp / "pages-payload"),
            run_id="2", commit="c1", job="fast_publish",
            payload=good_manifest, payload_sha=good_sha)
        self.assertEqual(next_state["pending"]["run_id"], "2")
        self.assertEqual(next_state["pending"]["manifest_sha256"], good_sha)


class PublishWorkflowGateTests(unittest.TestCase):
    def read(self, name):
        return (REPO / ".github" / "workflows" / name).read_text()

    def test_main_publish_prunes_and_validates_before_staging_and_deploy(self):
        text = self.read("update_environment.yml")
        prune = text.index("wind_global_contract.py")
        merge = text.index("Merge product artifacts into site/")
        first_gate = text.index("Verify complete site integrity")
        stage = text.index("Stage immutable deployment payload")
        staged_gate = text.index("Verify staged payload integrity")
        intent = text.index("Record deployment intent")
        deploy = text.index("deploy_pages_unique.py")
        self.assertLess(merge, prune)
        self.assertLess(prune, first_gate)
        self.assertLess(first_gate, stage)
        self.assertLess(stage, staged_gate)
        self.assertLess(staged_gate, intent)
        self.assertLess(intent, deploy)

    def test_fast_lane_validates_staged_pages_payload_before_deploy(self):
        text = self.read("update_fast_live.yml")
        stage = text.index("Stage immutable deployment payload")
        staged_gate = text.index("Verify staged Pages payload integrity")
        intent = text.index("Record deployment intent")
        upload = text.index("upload-pages-artifact@")
        deploy = text.index("deploy_pages_unique.py")
        self.assertLess(stage, staged_gate)
        self.assertLess(staged_gate, intent)
        self.assertLess(intent, upload)
        self.assertLess(upload, deploy)
        self.assertIn("verify_site_integrity.py", text)
        self.assertIn('"numpy>=1.26"', text)

    def test_recovery_paths_validate_before_deploy(self):
        for name in ("deploy_artifact_only.yml", "deploy_pages_only.yml"):
            text = self.read(name)
            verify = text.index("verify_site_integrity.py")
            intent = text.index("Record deployment intent")
            deploy = text.index("deploy_pages_unique.py")
            self.assertLess(verify, intent, name)
            self.assertLess(intent, deploy, name)
            self.assertIn('"numpy>=1.26"', text, name)

    def test_validation_workflow_runs_publish_contract_tests(self):
        text = self.read("validate_pipeline.yml")
        self.assertIn("python scripts/test_wind_global_publish.py", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
