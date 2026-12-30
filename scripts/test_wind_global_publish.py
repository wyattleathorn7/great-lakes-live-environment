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
import tarfile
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

LIVE_LEGACY_GEN = "ada9425307dd54a0"
LIVE_LEGACY_PNGS = (REPO / "scripts" / "fixtures"
                    / "live_wind_legacy_ada9425307dd54a0_pngs.tar.gz")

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
        # Field-only tile at Beaufort force 2 (14A8DC): gradient present,
        # wind strong enough to support lines, no pure white lines.
        Image.new("RGBA", (2048, 89), (20, 168, 220, 205)).save(self.tile())
        self.assertFails("streamlines missing from combined tile")

    def test_tile_inspector_allows_calm_tile_and_rejects_windy_without_lines(self):
        gw_force0 = (27, 79, 216, 205)   # Beaufort force 0 (< 1 kt)
        gw_force2 = (20, 168, 220, 205)  # Beaufort force 2 (4-6 kt)
        calm = Image.new("RGBA", (2048, 89), gw_force0)
        problems, white = contract._inspect_combined_tile(
            calm, "tile", (2048, 89))
        self.assertEqual(problems, [])
        self.assertEqual(white, 0)
        windy = Image.new("RGBA", (2048, 89), gw_force2)
        problems, _ = contract._inspect_combined_tile(
            windy, "tile", (2048, 89))
        self.assertTrue(any("streamlines missing" in reason
                            for _rel, reason in problems), problems)
        lined = Image.new("RGBA", (2048, 89), gw_force2)
        for x in range(100):
            lined.putpixel((x, 10), (255, 255, 255, 255))
        problems, white = contract._inspect_combined_tile(
            lined, "tile", (2048, 89))
        self.assertEqual(problems, [])
        self.assertEqual(white, 100)

    def test_symlinked_generation_directory_rejected(self):
        real = Path(self._case.name) / "elsewhere"
        shutil.move(str(self.gen_dir), str(real))
        self.gen_dir.symlink_to(real)
        self.assertFails("symlink not allowed")

    def test_unreadable_non_utf8_kml_fails_closed_without_crash(self):
        child = self.gen_dir / "children" / "child_010.kml"
        child.write_bytes(b"\xff\xfe\x00not-utf8" * 8)
        failures = self.failures()
        self.assertTrue(failures)
        self.assertTrue(any(rel.startswith("wind_global/") or
                            "child_010" in reason
                            for rel, reason in failures), failures)

    def test_basin_must_stay_default_visible(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        text = live.read_text()
        old = ("<name>Great Lakes Basin Coverage</name>\n"
               "        <visibility>1</visibility>")
        self.assertIn(old, text)
        live.write_text(text.replace(old, old.replace(
            "<visibility>1</visibility>", "<visibility>0</visibility>")))
        self.assertFails("Basin coverage must stay the default-visible")

    def test_global_networklink_must_stay_hidden_by_default(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        text = live.read_text()
        old = "<name>Global Coverage</name><visibility>0</visibility>"
        self.assertIn(old, text)
        live.write_text(text.replace(
            old, "<name>Global Coverage</name><visibility>1</visibility>"))
        self.assertFails("Global Coverage must stay hidden by default")

    def test_missing_basin_overlay_rejected(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        text = live.read_text()
        basin = re.search(
            r"<GroundOverlay>\s*<name>Great Lakes Basin Coverage</name>"
            r".*?</GroundOverlay>", text, re.S)
        self.assertIsNotNone(basin)
        live.write_text(text[:basin.start()] + text[basin.end():])
        self.assertFails("expected exactly one Great Lakes Basin Coverage")

    def test_symlinked_wind_global_directory_rejected_and_prune_refuses(self):
        real = Path(self._case.name) / "elsewhere" / "wind_global"
        real.parent.mkdir()
        shutil.move(str(self.site / "wind_global"), str(real))
        (self.site / "wind_global").symlink_to(real)
        before = sorted(p.relative_to(real).as_posix() for p in real.rglob("*"))
        self.assertFails("wind_global must be a real directory")
        with self.assertRaises(ValueError):
            contract.prune_stale_generations(self.site, BASE)
        after = sorted(p.relative_to(real).as_posix() for p in real.rglob("*"))
        self.assertEqual(before, after)

    def test_symlinked_live_wind_kml_rejected(self):
        live = self.site / "kml" / "live" / "North_America_Live_Wind.kml"
        real = Path(self._case.name) / "live-real.kml"
        shutil.move(str(live), str(real))
        live.symlink_to(real)
        self.assertFails("live WIND KML must be a real file")

    def test_content_id_is_sorted_only_and_order_independent(self):
        import unittest.mock as mock
        self.assertEqual(contract._content_generation_id(self.gen_dir),
                         self.gen)
        real_walk = os.walk

        def reversed_walk(top, *args, **kwargs):
            for root, dirs, files in real_walk(top, *args, **kwargs):
                yield root, list(reversed(dirs)), list(reversed(files))

        with mock.patch.object(contract.os, "walk", reversed_walk):
            self.assertEqual(contract._content_generation_id(self.gen_dir),
                             self.gen)
            self.assertEqual(self.failures(), [])
        # Same-size, valid replacement tile: both the digest and the
        # contract reject it because the bytes differ from the payload.
        Image.new("RGBA", (2048, 89), (255, 255, 255, 255)).save(self.tile())
        self.assertNotEqual(contract._content_generation_id(self.gen_dir),
                            self.gen)
        self.assertFails("generation id does not match its staged PNG payload")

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


def _run_workflow_step(workflow, step, runner_temp, cwd=REPO,
                       extra_env=None):
    """Run a literal workflow run: step against a temp runner directory."""
    temp = Path(runner_temp)
    temp.mkdir(parents=True, exist_ok=True)
    bindir = temp / "bin"
    bindir.mkdir(exist_ok=True)
    link = bindir / "python"
    if not link.exists():
        link.symlink_to(Path(sys.executable))
    env = dict(os.environ)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["RUNNER_TEMP"] = str(temp)
    env.update(extra_env or {})
    script = render_workflow_script(
        workflow_step_run(workflow, step), temp)
    return subprocess.run(
        ["bash", "-c", script], cwd=str(cwd), env=env,
        capture_output=True, text=True)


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
        self.assertTrue((work / "site" / "wind_global" / "generations"
                         / self.gen).is_dir())
        self.assertIn("wind_global contract: OK", result.stdout)
        tile = (work / "site" / "wind_global" / "generations" / self.gen
                / "tiles" / "band_000_t0.png")
        tile.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        result = self.run_step("update_environment.yml", step, cwd=work)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("wind_global contract: FAILED", result.stdout)

    def test_failure_between_integration_and_prune_leaves_live_untouched(self):
        temp = Path(self._case.name)
        live = temp / "live"
        shutil.copytree(self.template, live)
        live_before = {p.relative_to(live).as_posix(): p.read_bytes()
                       for p in live.rglob("*") if p.is_file()}
        work = temp / "work"
        work.mkdir()
        (work / "scripts").symlink_to(REPO / "scripts")
        shutil.copytree(self.site, work / "site")
        result = self.run_step(
            "update_environment.yml",
            "Integrate Global Wind into LIVE WIND KML", cwd=work)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # Break the candidate loader after integration: the prune gate fails
        # closed and the deployed site copy is untouched.
        (work / "site" / "wind_global" / "loader.kml").write_text("<kml/>")
        result = self.run_step(
            "update_environment.yml",
            "Prune stale Global Wind generations and validate contract",
            cwd=work)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("FAIL", result.stdout)
        self.assertEqual(
            {p.relative_to(live).as_posix(): p.read_bytes()
             for p in live.rglob("*") if p.is_file()},
            live_before)
        self.assertEqual(
            verify_site_integrity.check_site(live, BASE, temp), [])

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
        merge = text.index("Merge product artifacts into site/")
        integrate = text.index("integrate_global_wind_kml.py")
        prune = text.index("wind_global_contract.py")
        first_gate = text.index("Verify complete site integrity")
        stage = text.index("Stage immutable deployment payload")
        staged_gate = text.index("Verify staged payload integrity")
        intent = text.index("Record deployment intent")
        deploy = text.index("deploy_pages_unique.py")
        self.assertLess(merge, integrate)
        self.assertLess(integrate, prune)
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

    def test_publish_workflows_add_no_schedule_or_cron(self):
        for name in ("update_environment.yml", "update_fast_live.yml",
                     "deploy_artifact_only.yml"):
            text = self.read(name)
            trigger_block = text.split("permissions:", 1)[0]
            body = "\n".join(
                line for line in trigger_block.splitlines()
                if not line.lstrip().startswith("#"))
            self.assertNotRegex(body, r"(?m)^\s*schedule:", name)
            self.assertNotIn("cron:", body, name)


def _legacy_children_kml(band, base, gen):
    hi, lo = gw.band_bounds(band)
    ovs = []
    for tile in range(4):
        west, east = gw.tile_lon(tile)
        ovs.append(
            f"<GroundOverlay><name>band {band:03d} tile {tile}</name>"
            f"<Icon><href>{base}/wind_global/generations/{gen}"
            f"/streamlet_raster/band_{band:03d}_t{tile}.png</href></Icon>"
            f"<LatLonBox><north>{gw._fmt(hi)}</north>"
            f"<south>{gw._fmt(lo)}</south><east>{gw._fmt(east)}</east>"
            f"<west>{gw._fmt(west)}</west></LatLonBox></GroundOverlay>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f"<name>Global Wind child {band:03d}</name>"
            f"<Folder>{''.join(ovs)}</Folder></Document></kml>\n")


def _make_legacy_wind_global(site, meta_template, png_source=None):
    """Replace wind_global with the pre-cutover legacy layout.

    The generation id uses the legacy builder's real hash order:
    streamlet_raster sorted, then field_layer_div4 sorted. With
    ``png_source`` the PNGs are copied from it instead of being rendered
    as transparent placeholders (used for the real live snapshot).
    """
    import hashlib
    wg = site / "wind_global"
    current = (wg / "current.png").read_bytes()
    shutil.rmtree(wg)
    (wg / "generations").mkdir(parents=True)
    staging = wg / ".legacy-staging"
    for sub in ("streamlet_raster", "field_layer_div4", "children"):
        (staging / sub).mkdir(parents=True)
    if png_source is not None:
        for sub in ("streamlet_raster", "field_layer_div4"):
            for src in sorted((Path(png_source) / sub).glob("*.png")):
                shutil.copyfile(src, staging / sub / src.name)
    else:
        for band in range(46):
            y0 = round(band * 2048 / 46)
            y1 = round((band + 1) * 2048 / 46)
            h = y1 - y0
            Image.new("RGBA", (4096, h), (0, 0, 0, 0)).save(
                staging / "field_layer_div4" / f"field_band_{band:02d}.png")
            for tile in range(4):
                Image.new("RGBA", (1024, h), (0, 0, 0, 0)).save(
                    staging / "streamlet_raster"
                    / f"band_{band:03d}_t{tile}.png")
    digest = hashlib.sha256()
    for sub in ("streamlet_raster", "field_layer_div4"):
        for path in sorted((staging / sub).glob("*.png"),
                           key=lambda p: p.name):
            digest.update(path.relative_to(staging).as_posix().encode())
            digest.update(path.read_bytes())
    gen = digest.hexdigest()[:16]
    gen_dir = wg / "generations" / gen
    staging.rename(gen_dir)
    base = BASE
    gen_base = f"{base}/wind_global/generations/{gen}"
    links = []
    for band in range(46):
        hi, lo = gw.band_bounds(band)
        links.append(
            f"<NetworkLink><name>Child {band:03d}</name><Region>"
            f"<LatLonAltBox><north>{gw._fmt(hi)}</north>"
            f"<south>{gw._fmt(lo)}</south><east>180</east>"
            "<west>-180</west></LatLonAltBox><Lod>"
            "<minLodPixels>1024</minLodPixels>"
            "<maxLodPixels>-1</maxLodPixels></Lod></Region>"
            f"<Link><href>{gen_base}/children/child_{band:03d}.kml"
            "</href></Link></NetworkLink>")
    links.append(
        "<NetworkLink><name>Wind field background</name><Link>"
        f"<href>{gen_base}/field_parent.kml</href></Link></NetworkLink>")
    (gen_dir / "parent_lod46_1024_field.kml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        "<name>Global Wind hierarchy (46 children + field)</name>"
        f"<Folder><name>Wind Coverage</name>{''.join(links)}</Folder>"
        "</Document></kml>\n")
    (gen_dir / "field_parent.kml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        "<Folder>" + "".join(
            f"<NetworkLink><name>Wind field part {c}</name><Link>"
            f"<href>{gen_base}/field_ext_{c}.kml</href></Link>"
            "</NetworkLink>" for c in range(3))
        + "</Folder></Document></kml>\n")
    for ci, bands in enumerate((list(range(0, 20)),
                                list(range(20, 40)),
                                list(range(40, 46)))):
        ovs = []
        for band in bands:
            hi, lo = gw.band_bounds(band)
            ovs.append(
                f"<GroundOverlay><name>field band {band}</name><Icon>"
                f"<href>{gen_base}/field_layer_div4/"
                f"field_band_{band:02d}.png</href></Icon>"
                f"<LatLonBox><north>{gw._fmt(hi)}</north>"
                f"<south>{gw._fmt(lo)}</south><east>180</east>"
                "<west>-180</west></LatLonBox></GroundOverlay>")
        (gen_dir / f"field_ext_{ci}.kml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f"<Folder>{''.join(ovs)}</Folder></Document></kml>\n")
    for band in range(46):
        (gen_dir / "children" / f"child_{band:03d}.kml").write_text(
            _legacy_children_kml(band, base, gen))
    (wg / "loader.kml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        "<name>Global Wind</name><NetworkLink><name>Global Wind</name>"
        f"<Link><href>{gen_base}/parent_lod46_1024_field.kml</href>"
        "</Link></NetworkLink></Document></kml>\n")
    meta = dict(meta_template)
    meta["generation"] = gen
    meta["counts"] = {"streamlets": 184, "field": 46, "children": 46}
    (wg / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    (wg / "current.png").write_bytes(current)
    return gen


class LegacyBaselineTests(SiteFixture, unittest.TestCase):
    """Pre-cutover live baseline must pass, fail closed, and survive prune."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.new_gen = cls.gen
        cls.legacy_template = Path(cls._tmp.name) / "legacy-template"
        shutil.copytree(cls.template, cls.legacy_template)
        live = (cls.legacy_template / "kml" / "live"
                / "North_America_Live_Wind.kml")
        live.write_text(LEGACY_WIND_KML)
        cls.legacy_gen = _make_legacy_wind_global(
            cls.legacy_template, cls.meta)
        status = integ.integrate(str(cls.legacy_template), BASE)
        assert "integrated" in status, status

    def setUp(self):
        self._case = tempfile.TemporaryDirectory()
        self.site = Path(self._case.name) / "site"
        shutil.copytree(self.legacy_template, self.site)
        self.gen = self.legacy_gen

    def test_legacy_live_baseline_passes_contract_and_site_integrity(self):
        self.assertEqual(self.failures(), [])
        self.assertEqual(
            verify_site_integrity.check_site(self.site, BASE, self.root), [])

    def test_legacy_missing_streamlet_rejected(self):
        (self.gen_dir / "streamlet_raster" / "band_023_t0.png").unlink()
        self.assertFails("missing generation resources")

    def test_legacy_href_outside_generation_rejected(self):
        child = self.gen_dir / "children" / "child_000.kml"
        child.write_text(child.read_text().replace(
            f"{BASE}/wind_global/generations/{self.gen}/streamlet_raster",
            "https://evil.example/streamlet_raster"))
        self.assertFails("href outside generation")

    def test_legacy_mixed_streamlet_rejected(self):
        # Same size and valid PNG, but not this generation's content.
        Image.new("RGBA", (1024, 45), (255, 0, 0, 128)).save(
            self.gen_dir / "streamlet_raster" / "band_000_t0.png")
        self.assertFails("generation id does not match")

    def test_legacy_symlinked_generation_rejected(self):
        real = Path(self._case.name) / "legacy-real"
        shutil.move(str(self.gen_dir), str(real))
        self.gen_dir.symlink_to(real)
        self.assertFails("symlink not allowed")

    def test_legacy_prune_keeps_loader_generation(self):
        stale = self.site / "wind_global" / "generations" / ("e" * 16)
        stale.mkdir()
        (stale / "old.bin").write_bytes(b"old")
        self.assertFails("stale or mixed generation resource")
        removed = contract.prune_stale_generations(self.site, BASE)
        self.assertEqual(removed, [
            f"wind_global/generations/{'e' * 16}"])
        self.assertTrue(self.gen_dir.is_dir())
        self.assertEqual(self.failures(), [])

    def test_legacy_missing_child_rejected(self):
        (self.gen_dir / "children" / "child_010.kml").unlink()
        self.assertFails("child_010.kml")

    def test_legacy_corrupt_png_rejected(self):
        tile = self.gen_dir / "streamlet_raster" / "band_005_t2.png"
        tile.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        self.assertFails("band_005_t2.png")
        self.assertFails("generation id does not match")

    def test_legacy_incorrect_bounds_rejected(self):
        child = self.gen_dir / "children" / "child_000.kml"
        child.write_text(child.read_text().replace(
            "<north>90</north>", "<north>89</north>", 1))
        self.assertFails("legacy child LatLonBox mismatch")
        field = self.gen_dir / "field_ext_0.kml"
        field.write_text(field.read_text().replace(
            "<south>86.0869565217</south>",
            "<south>85.0</south>", 1))
        self.assertFails("field band 00 LatLonBox mismatch")

    def test_legacy_incorrect_href_rejected(self):
        child = self.gen_dir / "children" / "child_000.kml"
        text = child.read_text()
        self.assertIn("band_000_t0.png", text)
        child.write_text(text.replace(
            "band_000_t0.png", "band_000_t1.png", 1))
        self.assertFails("legacy tile references wrong or out of order")

    def test_legacy_incorrect_metadata_rejected(self):
        meta = self.site / "wind_global" / "metadata.json"
        original = meta.read_text()
        data = json.loads(original)
        data["counts"] = {"tiles": 184, "children": 46}
        meta.write_text(json.dumps(data))
        self.assertFails("metadata counts")
        data["counts"] = {"streamlets": 184, "field": 46,
                          "children": 46}
        data["generation"] = "0" * 16
        meta.write_text(json.dumps(data))
        self.assertFails("metadata generation")

    def test_legacy_mixed_new_generation_files_rejected(self):
        (self.gen_dir / "tiles").mkdir()
        Image.new("RGBA", (2048, 89), (255, 255, 255, 255)).save(
            self.gen_dir / "tiles" / "band_000_t0.png")
        (self.gen_dir / "parent.kml").write_text("<kml/>")
        self.assertFails("unexpected generation resources")

    def test_legacy_loader_with_partially_replaced_tree_rejected(self):
        # New-layout child KML dropped into the legacy generation.
        new_child = (self.template / "wind_global" / "generations"
                     / self.new_gen / "children" / "child_010.kml")
        (self.gen_dir / "children" / "child_010.kml").write_bytes(
            new_child.read_bytes())
        self.assertFails("legacy tile references wrong or out of order")
        self.assertFails("href outside generation")

    def test_new_loader_cannot_treat_legacy_tree_as_new(self):
        gen_base = f"{BASE}/wind_global/generations/{self.gen}"
        (self.site / "wind_global" / "loader.kml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            "<NetworkLink><Link>"
            f"<href>{gen_base}/parent.kml</href>"
            "</Link></NetworkLink></Document></kml>\n")
        meta = self.site / "wind_global" / "metadata.json"
        data = json.loads(meta.read_text())
        data["counts"] = {"tiles": 184, "children": 46}
        meta.write_text(json.dumps(data))
        self.assertFails("missing generation resources")
        failures = self.failures()
        joined = "\n".join(reason for _rel, reason in failures)
        self.assertIn("parent.kml", joined)
        self.assertIn("tiles/band_000_t0.png", joined)

    def test_legacy_content_id_uses_legacy_walk_order(self):
        import unittest.mock as mock
        self.assertEqual(
            contract._legacy_content_generation_id(self.gen_dir), self.gen)
        # Combined sorted order must not be accepted for a legacy tree.
        self.assertNotEqual(
            contract._content_generation_id(self.gen_dir), self.gen)
        real_walk = os.walk

        def reversed_walk(top, *args, **kwargs):
            for root, dirs, files in real_walk(top, *args, **kwargs):
                yield root, list(reversed(dirs)), list(reversed(files))

        with mock.patch.object(contract.os, "walk", reversed_walk):
            self.assertEqual(
                contract._legacy_content_generation_id(self.gen_dir),
                self.gen)
            self.assertEqual(self.failures(), [])

    def test_legacy_fast_lane_verify_step_accepts_legacy_baseline(self):
        temp = Path(self._case.name)
        shutil.copytree(self.site, temp / "pages-payload")
        result = _run_workflow_step(
            "update_fast_live.yml",
            "Verify staged Pages payload integrity", temp)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 failure(s)", result.stdout)

    def test_real_live_generation_ada9425307dd54a0_and_fast_lane_baseline(self):
        # Rebuild a legacy site from the exact PNG payload of the live
        # generation that failed after the first merge. Its real builder
        # order must yield the live id, pass the contract, and pass the
        # fast-lane staged-payload verify step.
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            pngs = temp / "live-pngs"
            pngs.mkdir()
            with tarfile.open(LIVE_LEGACY_PNGS) as archive:
                for member in archive.getmembers():
                    name = Path(member.name)
                    if (name.is_absolute() or ".." in name.parts
                            or member.issym() or member.islnk()
                            or member.isdev()):
                        self.fail(f"unsafe live fixture member: {member.name}")
                archive.extractall(pngs, filter="data")
            self.assertEqual(
                len(list((pngs / "streamlet_raster").glob("*.png"))), 184)
            self.assertEqual(
                len(list((pngs / "field_layer_div4").glob("*.png"))), 46)
            site = temp / "site"
            shutil.copytree(self.template, site)
            live = (site / "kml" / "live"
                    / "North_America_Live_Wind.kml")
            live.write_text(LEGACY_WIND_KML)
            gen = _make_legacy_wind_global(
                site, self.meta, png_source=pngs)
            self.assertEqual(gen, LIVE_LEGACY_GEN)
            status = integ.integrate(str(site), BASE)
            self.assertIn("integrated", status, status)
            gen_dir = (site / "wind_global" / "generations"
                       / LIVE_LEGACY_GEN)
            self.assertEqual(
                contract._legacy_content_generation_id(gen_dir),
                LIVE_LEGACY_GEN)
            # The old sorted-only rule would reject this exact live tree.
            self.assertNotEqual(
                contract._content_generation_id(gen_dir), LIVE_LEGACY_GEN)
            self.assertEqual(contract.check_wind_global(site, BASE), [])
            self.assertEqual(
                verify_site_integrity.check_site(site, BASE, temp), [])
            shutil.copytree(site, temp / "pages-payload")
            result = _run_workflow_step(
                "update_fast_live.yml",
                "Verify staged Pages payload integrity", temp)
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertIn("0 failure(s)", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
