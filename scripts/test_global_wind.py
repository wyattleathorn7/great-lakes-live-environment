#!/usr/bin/env python3
"""Global Wind builder + LIVE WIND integrator tests (offline, synthetic)."""
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_global_wind as gw
import integrate_global_wind_kml as integ

BASE = "https://owner.github.io/repo"

LEGACY_KML = """<?xml version="1.0" encoding="utf-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>LIVE WIND</name>
    <Folder>
      <name>LIVE WIND</name>
      <GroundOverlay>
        <name>Global Coverage</name>
        <visibility>1</visibility>
        <Icon><href>https://owner.github.io/repo/wind_na/current.png?v=tok1</href></Icon>
        <LatLonBox><north>90.0</north><south>-90.0</south><east>180.0</east><west>-180.0</west></LatLonBox>
      </GroundOverlay>
      <GroundOverlay>
        <name>Great Lakes Basin Coverage</name>
        <visibility>0</visibility>
        <Icon><href>https://owner.github.io/repo/wind_na_basin/current.png?v=tok1</href></Icon>
        <LatLonBox><north>49.5</north><south>40.5</south><east>-73.5</east><west>-93.0</west></LatLonBox>
      </GroundOverlay>
    </Folder>
  </Document>
</kml>
"""


class BuildTests(unittest.TestCase):
    def test_synthetic_generation_validates(self):
        with tempfile.TemporaryDirectory() as td:
            site = os.path.join(td, "site")
            field, token, when = gw.synthetic_field()
            gen_id, counts, meta = gw.build(field, token, when, site, BASE)
            self.assertEqual(counts, {"tiles": 184, "children": 46})
            gen_dir = os.path.join(site, "wind_global", "generations", gen_id)
            self.assertEqual(gw.validate_generation(gen_dir, BASE, gen_id), counts)
            loader = open(os.path.join(site, "wind_global", "loader.kml")).read()
            self.assertIn(f"/wind_global/generations/{gen_id}/parent.kml", loader)
            self.assertNotIn("data:", loader)
            self.assertEqual(meta["counts"], counts)
            # Repo gradient-title contract: no worldwide wording in titles.
            self.assertNotIn("Global", meta["title"])
            self.assertNotIn("North America", meta["title"])
            # Publish-ledger ordering requires parseable timestamps.
            import publish_ledger
            self.assertIsNotNone(
                publish_ledger.parse_version_time(meta["source_version"]))
            self.assertIsNotNone(
                publish_ledger.parse_processing_time(meta["processing_time_utc"]))
            # Bootstrap: legacy unparseable accepted entry never blocks
            # the first ordered version.
            import publish_ledger as _pl
            legacy = {"source_version": "gfs-2026122918",
                      "version_epoch": None, "processing_epoch": None}
            new = {"source_version": meta["source_version"],
                   "version_epoch": _pl.parse_version_time(meta["source_version"]),
                   "processing_epoch": _pl.parse_processing_time(
                       meta["processing_time_utc"])}
            self.assertIsNone(_pl.check_entry(legacy, new))
            # Idempotent content id for identical winds.
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)

    def test_rebuild_repairs_damaged_generation_without_touching_valid_one(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            site = os.path.join(td, "site")
            field, token, when = gw.synthetic_field()
            gen_id, _, _ = gw.build(field, token, when, site, BASE)
            gen_dir = os.path.join(site, "wind_global", "generations", gen_id)
            child = os.path.join(gen_dir, "children", "child_010.kml")
            good_child = open(child, "rb").read()
            tile = os.path.join(gen_dir, "tiles", "band_023_t0.png")
            tile_bytes = open(tile, "rb").read()
            # Damaged active copy: rebuild must restore it.
            open(child, "wb").write(b"broken")
            # Stale staging leftovers must not leak into the generation.
            staging = os.path.join(site, "wind_global", ".staging-generation")
            os.makedirs(os.path.join(staging, "tiles"), exist_ok=True)
            open(os.path.join(staging, "tiles", "junk.png"), "wb").write(b"j")
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)
            self.assertEqual(open(child, "rb").read(), good_child)
            self.assertEqual(open(tile, "rb").read(), tile_bytes)
            self.assertFalse(os.path.exists(staging))
            self.assertEqual(
                gw.validate_generation(gen_dir, BASE, gen_id),
                {"tiles": 184, "children": 46})


def _tree_digest(root):
    import hashlib
    import os
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            out[rel] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return out


def _wind_paths(site, gen_id):
    wind = os.path.join(site, "wind_global")
    return {
        "wind": wind,
        "gen_dir": os.path.join(wind, "generations", gen_id),
        "loader": os.path.join(wind, "loader.kml"),
        "meta": os.path.join(wind, "metadata.json"),
    }


class AtomicReplacementTests(unittest.TestCase):
    """An existing valid generation survives every build failure path."""

    def _build_baseline(self, td):
        site = os.path.join(td, "site")
        field, token, when = gw.synthetic_field()
        gen_id, _, _ = gw.build(field, token, when, site, BASE)
        return site, field, token, when, gen_id

    def test_failed_render_keeps_existing_generation_and_loader(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            loader_before = open(p["loader"], "rb").read()
            tree_before = _tree_digest(p["gen_dir"])
            with mock.patch.object(gw, "render_field_canvas",
                                   side_effect=RuntimeError("render failed")):
                with self.assertRaises(RuntimeError):
                    gw.build(field, token, when, site, BASE)
            self.assertEqual(open(p["loader"], "rb").read(), loader_before)
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_before)
            self.assertEqual(len(os.listdir(os.path.join(
                p["wind"], "generations"))), 1)

    def test_failed_child_kml_generation_keeps_existing_generation(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            loader_before = open(p["loader"], "rb").read()
            tree_before = _tree_digest(p["gen_dir"])
            real_child_kml = gw.child_kml

            def failing_child_kml(band, base, gid):
                if band == 20:
                    raise ValueError("child kml failed")
                return real_child_kml(band, base, gid)

            with mock.patch.object(gw, "child_kml", failing_child_kml):
                with self.assertRaises(ValueError):
                    gw.build(field, token, when, site, BASE)
            self.assertEqual(open(p["loader"], "rb").read(), loader_before)
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_before)
            # A later clean build still works and leaves the generation valid.
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)
            self.assertEqual(gw.validate_generation(
                p["gen_dir"], BASE, gen_id), {"tiles": 184, "children": 46})
            self.assertFalse(os.path.exists(os.path.join(
                p["wind"], ".staging-generation")))

    def test_failed_staging_validation_keeps_existing_generation(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            loader_before = open(p["loader"], "rb").read()
            tree_before = _tree_digest(p["gen_dir"])
            with mock.patch.object(gw, "validate_generation",
                                   side_effect=ValueError("bad staging")):
                with self.assertRaises(ValueError):
                    gw.build(field, token, when, site, BASE)
            self.assertEqual(open(p["loader"], "rb").read(), loader_before)
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_before)
            self.assertEqual(len(os.listdir(os.path.join(
                p["wind"], "generations"))), 1)

    def test_failed_replacement_restores_previous_generation(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            loader_before = open(p["loader"], "rb").read()
            child = os.path.join(p["gen_dir"], "children", "child_010.kml")
            open(child, "wb").write(b"broken")
            broken_tree = _tree_digest(p["gen_dir"])
            real_rename = os.rename

            def failing_rename(src, dst):
                if os.path.basename(src) == ".staging-generation":
                    raise OSError("simulated replacement failure")
                return real_rename(src, dst)

            with mock.patch.object(gw.os, "rename", failing_rename):
                with self.assertRaises(OSError):
                    gw.build(field, token, when, site, BASE)
            # The old directory is back under its own name, not lost.
            self.assertTrue(os.path.isdir(p["gen_dir"]))
            self.assertEqual(_tree_digest(p["gen_dir"]), broken_tree)
            self.assertEqual(open(p["loader"], "rb").read(), loader_before)
            self.assertEqual([n for n in os.listdir(p["wind"])
                              if n.startswith(".retired-")], [])
            # A clean rebuild then repairs the generation.
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)
            self.assertEqual(gw.validate_generation(
                p["gen_dir"], BASE, gen_id), {"tiles": 184, "children": 46})

    def test_interrupted_replacement_is_recovered_on_next_build(self):
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            tree_before = _tree_digest(p["gen_dir"])
            retired = os.path.join(p["wind"], f".retired-{gen_id}")
            os.rename(p["gen_dir"], retired)  # crash between the two renames
            self.assertFalse(os.path.exists(p["gen_dir"]))
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)
            self.assertTrue(os.path.isdir(p["gen_dir"]))
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_before)
            self.assertFalse(os.path.exists(retired))
            self.assertEqual(gw.validate_generation(
                p["gen_dir"], BASE, gen_id), {"tiles": 184, "children": 46})

    def test_interruption_before_activation_keeps_old_loader(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            loader_before = open(p["loader"], "rb").read()
            tree_before = _tree_digest(p["gen_dir"])
            other = gw.WindField(field.u * 1.1, field.v, field.lats,
                                 field.lons)
            with mock.patch.object(gw, "loader_kml",
                                   side_effect=RuntimeError("loader write")):
                with self.assertRaises(RuntimeError):
                    gw.build(other, token, when, site, BASE)
            # Loader still points at the old generation; that generation is
            # intact and valid. The new generation directory is not active.
            self.assertEqual(open(p["loader"], "rb").read(), loader_before)
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_before)
            self.assertIn(gen_id, open(p["loader"]).read())
            self.assertEqual(gw.validate_generation(
                p["gen_dir"], BASE, gen_id), {"tiles": 184, "children": 46})
            gen_b, _, _ = gw.build(other, token, when, site, BASE)
            self.assertNotEqual(gen_b, gen_id)
            self.assertIn(gen_b, open(p["loader"]).read())

    def test_identical_rebuild_does_not_rewrite_valid_generation(self):
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_id = self._build_baseline(td)
            p = _wind_paths(site, gen_id)
            stat_before = os.stat(p["gen_dir"])
            child = os.path.join(p["gen_dir"], "children", "child_010.kml")
            child_before = os.stat(child)
            gen2, _, _ = gw.build(field, token, when, site, BASE)
            self.assertEqual(gen2, gen_id)
            self.assertEqual(os.stat(p["gen_dir"]).st_ino,
                             stat_before.st_ino)
            self.assertEqual(os.stat(child).st_mtime_ns,
                             child_before.st_mtime_ns)
            self.assertEqual([n for n in os.listdir(p["wind"])
                              if n.startswith(".")], [])

    def test_different_content_keeps_previous_valid_generation_until_prune(self):
        with tempfile.TemporaryDirectory() as td:
            site, field, token, when, gen_a = self._build_baseline(td)
            p = _wind_paths(site, gen_a)
            tree_a = _tree_digest(p["gen_dir"])
            other = gw.WindField(field.u * 1.1, field.v, field.lats,
                                 field.lons)
            gen_b, _, meta_b = gw.build(other, token, when, site, BASE)
            self.assertNotEqual(gen_b, gen_a)
            # Previous generation is still present and unchanged.
            self.assertEqual(_tree_digest(p["gen_dir"]), tree_a)
            self.assertEqual(gw.validate_generation(
                p["gen_dir"], BASE, gen_a), {"tiles": 184, "children": 46})
            gen_b_dir = os.path.join(p["wind"], "generations", gen_b)
            self.assertEqual(gw.validate_generation(
                gen_b_dir, BASE, gen_b), {"tiles": 184, "children": 46})
            self.assertIn(gen_b, open(p["loader"]).read())
            self.assertEqual(meta_b["generation"], gen_b)


class IntegratorTests(unittest.TestCase):
    def _site(self, td, with_loader=True, kml=LEGACY_KML):
        live = os.path.join(td, "site", "kml", "live")
        os.makedirs(live)
        with open(os.path.join(live, "North_America_Live_Wind.kml"), "w") as f:
            f.write(kml)
        if with_loader:
            wg = os.path.join(td, "site", "wind_global")
            os.makedirs(wg)
            open(os.path.join(wg, "loader.kml"), "w").write("<kml/>")
        return os.path.join(live, "North_America_Live_Wind.kml")

    def test_patches_global_only_and_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            live = self._site(td)
            status = integ.integrate(os.path.join(td, "site"), BASE)
            self.assertIn("integrated", status)
            text = open(live).read()
            self.assertIn("<NetworkLink><name>Global Coverage</name>", text)
            self.assertIn(f"{BASE}/wind_global/loader.kml", text)
            self.assertIn("Great Lakes Basin Coverage", text)
            self.assertIn("wind_na_basin/current.png?v=tok1", text)
            self.assertNotIn("wind_na/current.png", text)
            self.assertEqual(text.count("<GroundOverlay>"), 1)
            self.assertEqual(text.count("<visibility>1</visibility>"), 1)
            self.assertEqual(text.count("<visibility>0</visibility>"), 1)
            # Basin is the default-on coverage; Global defaults hidden.
            link_block = re.search(
                r"<NetworkLink><name>Global Coverage</name>.*?</NetworkLink>",
                text, re.S).group(0)
            self.assertIn("<visibility>0</visibility>", link_block)
            basin_block = re.search(
                r"<GroundOverlay>.*?</GroundOverlay>", text, re.S).group(0)
            self.assertIn("<visibility>1</visibility>", basin_block)
            again = integ.integrate(os.path.join(td, "site"), BASE)
            self.assertIn("already integrated", again)
            self.assertEqual(open(live).read(), text)

    def test_no_loader_leaves_legacy_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            live = self._site(td, with_loader=False)
            status = integ.integrate(os.path.join(td, "site"), BASE)
            self.assertIn("skipped", status)
            self.assertEqual(open(live).read(), LEGACY_KML)

    def test_missing_global_overlay_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            broken = LEGACY_KML.replace("<name>Global Coverage</name>",
                                        "<name>Renamed</name>")
            self._site(td, kml=broken)
            with self.assertRaises(ValueError):
                integ.integrate(os.path.join(td, "site"), BASE)


class PureWhiteTests(unittest.TestCase):
    def test_one_combined_tile_has_white_lines_over_gradient(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            site = os.path.join(td, "site")
            field, token, when = gw.synthetic_field()
            gen_id, _counts, _meta = gw.build(field, token, when, site, BASE)
            gen_dir = os.path.join(site, "wind_global", "generations", gen_id)
            # One layer only: every child overlay points at a combined tile.
            child = open(os.path.join(gen_dir, "children", "child_023.kml")).read()
            self.assertEqual(len(re.findall(r"<GroundOverlay>", child)), 4)
            self.assertEqual(child.count("<drawOrder>"), 0)
            self.assertEqual(child.count("streamlet_raster"), 0)
            self.assertEqual(child.count("field_layer"), 0)
            parent = open(os.path.join(gen_dir, "parent.kml")).read()
            self.assertEqual(parent.count("<NetworkLink>"), 46)
            self.assertNotIn("field", parent)
            self.assertNotIn("<Region>", parent)
            # The tile is gradient + pure white lines in ONE image.
            tile = np.asarray(Image.open(os.path.join(
                gen_dir, "tiles", "band_023_t0.png")).convert("RGBA"))
            self.assertEqual(tile.shape[1], 2048)
            alpha = tile[..., 3]
            white = ((tile[..., :3] == 255).all(axis=2)
                     & (alpha == 255))
            field_px = (alpha == 205) & ~white
            self.assertGreater(int(white.sum()), 100)
            self.assertGreater(int(field_px.sum()), 10000)
            # No blended line pixels: every visible pixel is either the
            # field (alpha 205) or pure opaque white (255,255,255,255).
            visible = alpha > 0
            self.assertTrue(bool((white | field_px)[visible].all()))

    def test_streamlines_are_pure_opaque_white(self):
        import numpy as np
        from PIL import Image
        field, _token, _when = gw.synthetic_field()
        img = gw.render_stream_canvas(field)
        a = np.asarray(img)
        painted = a[a[:, :, 3] > 0]
        self.assertGreater(len(painted), 1000)
        self.assertTrue(bool((painted == [255, 255, 255, 255]).all()))


class _LineRecorder:
    def __init__(self):
        self.lines = []

    def line(self, pts, **kwargs):
        self.lines.append((list(pts), kwargs))


class AntimeridianContinuityTests(unittest.TestCase):
    """Regression tests for exact seam clipping at +/-180 degrees."""

    @staticmethod
    def _white(img):
        import numpy as np
        a = np.asarray(img)
        return ((a[..., 3] == 255)
                & (a[..., 0] == 255)
                & (a[..., 1] == 255)
                & (a[..., 2] == 255))

    @staticmethod
    def _all_matched(a, b):
        import numpy as np
        expanded = b.copy()
        expanded[1:] |= b[:-1]
        expanded[:-1] |= b[1:]
        return bool(np.all(expanded[a]))

    @staticmethod
    def _zonal_field(u):
        import numpy as np
        lats = np.arange(90.0, -90.01, -1.0)
        lons = np.arange(0.0, 360.0, 1.0)
        u_grid = np.full((len(lats), len(lons)), float(u))
        v_grid = np.zeros_like(u_grid)
        return gw.WindField(u_grid, v_grid, lats, lons)

    def test_eastward_crossing_interpolates_and_maps_both_edges(self):
        import numpy as np
        cross = gw._antimeridian_crossing(178.0, 20.0, -178.0, 22.0)
        self.assertIsNotNone(cross)
        depart, arrive, cross_lat = cross
        self.assertEqual((depart, arrive), (180.0, -180.0))
        self.assertAlmostEqual(cross_lat, 21.0, places=9)
        pieces = gw._split_stream_trail(
            np.array([170.0, 178.0, -178.0, -170.0]),
            np.array([20.0, 20.0, 22.0, 22.0]))
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0][0], [170.0, 178.0, 180.0])
        self.assertEqual(pieces[0][1], [20.0, 20.0, 21.0])
        self.assertEqual(pieces[1][0], [-180.0, -178.0, -170.0])
        self.assertEqual(pieces[1][1], [21.0, 22.0, 22.0])
        self.assertEqual(gw._stream_px(180.0), float(gw.GLOBAL_W))
        self.assertEqual(gw._stream_px(-180.0), 0.0)
        self.assertEqual(gw._stream_py(pieces[0][1][-1]),
                         gw._stream_py(pieces[1][1][0]))

    def test_westward_crossing_interpolates_and_maps_both_edges(self):
        import numpy as np
        cross = gw._antimeridian_crossing(-178.0, 22.0, 178.0, 20.0)
        self.assertIsNotNone(cross)
        depart, arrive, cross_lat = cross
        self.assertEqual((depart, arrive), (-180.0, 180.0))
        self.assertAlmostEqual(cross_lat, 21.0, places=9)
        pieces = gw._split_stream_trail(
            np.array([-170.0, -178.0, 178.0, 170.0]),
            np.array([22.0, 22.0, 20.0, 20.0]))
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0][0], [-170.0, -178.0, -180.0])
        self.assertEqual(pieces[0][1], [22.0, 22.0, 21.0])
        self.assertEqual(pieces[1][0], [180.0, 178.0, 170.0])
        self.assertEqual(pieces[1][1], [21.0, 20.0, 20.0])
        self.assertEqual(gw._stream_px(pieces[0][0][-1]), 0.0)
        self.assertEqual(gw._stream_px(pieces[1][0][0]), float(gw.GLOBAL_W))

    def test_multiple_crossings_in_both_directions(self):
        pieces = gw._split_stream_trail(
            [175.0, -175.0, 175.0, -175.0],
            [10.0, 12.0, 14.0, 16.0])
        self.assertEqual(len(pieces), 4)
        expected_edges = [
            (180.0, -180.0, 11.0),
            (-180.0, 180.0, 13.0),
            (180.0, -180.0, 15.0),
        ]
        for index, (left_edge, right_edge, lat) in enumerate(expected_edges):
            self.assertEqual(pieces[index][0][-1], left_edge)
            self.assertEqual(pieces[index + 1][0][0], right_edge)
            self.assertAlmostEqual(pieces[index][1][-1], lat, places=9)
            self.assertAlmostEqual(pieces[index + 1][1][0], lat, places=9)
        self.assertEqual(pieces[-1][0][-1], -175.0)

    def test_crossings_near_top_and_bottom_stay_on_canvas(self):
        for lat0, lat1 in ((88.8, 89.0), (-89.0, -88.8)):
            cross = gw._antimeridian_crossing(179.0, lat0, -179.0, lat1)
            self.assertIsNotNone(cross)
            depart, arrive, cross_lat = cross
            y = gw._stream_py(cross_lat)
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(y, float(gw.GLOBAL_H - 1))
            self.assertEqual(gw._stream_px(depart), float(gw.GLOBAL_W))
            self.assertEqual(gw._stream_px(arrive), 0.0)
        self.assertEqual(gw._stream_py(90.0), 0.0)
        self.assertEqual(gw._stream_py(-90.0), float(gw.GLOBAL_H - 1))

    def test_approach_without_crossing_remains_one_unsplit_piece(self):
        lons = [170.0, 175.0, 179.5]
        lats = [20.0, 21.0, 22.0]
        pieces = gw._split_stream_trail(lons, lats)
        self.assertEqual(pieces, [(lons, lats)])
        self.assertNotIn(-180.0, pieces[0][0])
        self.assertNotIn(180.0, pieces[0][0])

    def test_no_artificial_connection_between_unrelated_trajectories(self):
        rec = _LineRecorder()
        gw._draw_stream_trail(rec, [170.0, -170.0], [20.0, 21.0],
                              (255, 255, 255, 255), 2)
        gw._draw_stream_trail(rec, [-160.0, 160.0], [30.0, 31.0],
                              (255, 255, 255, 255), 2)
        self.assertEqual(len(rec.lines), 4)
        for pts, _kwargs in rec.lines:
            xs = [x for x, _y in pts]
            self.assertFalse(0.0 in xs and float(gw.GLOBAL_W) in xs)
        first_left, first_right = rec.lines[0][0], rec.lines[1][0]
        self.assertEqual(first_left[-1][0], float(gw.GLOBAL_W))
        self.assertEqual(first_right[0][0], 0.0)
        self.assertEqual(first_left[-1][1], first_right[0][1])

    def test_no_regression_at_prime_meridian_or_ordinary_tile_seams(self):
        for lons in ([-1.0, 1.0], [89.0, 91.0], [-91.0, -89.0]):
            self.assertIsNone(gw._antimeridian_crossing(
                lons[0], 45.0, lons[1], 45.0))
            pieces = gw._split_stream_trail(lons, [45.0, 45.0])
            self.assertEqual(pieces, [(lons, [45.0, 45.0])])
            rec = _LineRecorder()
            gw._draw_stream_trail(rec, lons, [45.0, 45.0],
                                  (255, 255, 255, 255), 2)
            self.assertEqual(len(rec.lines), 1)

    def test_full_canvas_eastward_and_westward_seams_connect(self):
        for u in (6.0, -6.0):
            img = gw.render_stream_canvas(self._zonal_field(u))
            white = self._white(img)
            self.assertEqual(white.shape, (gw.GLOBAL_H, gw.GLOBAL_W))
            self.assertGreater(int(white[:, -1].sum()), 0)
            self.assertGreater(int(white[:, 0].sum()), 0)
            # The last column of tile 3 and the first column of tile 0
            # must have matching streamline rows on both sides.
            self.assertTrue(self._all_matched(white[:, -1], white[:, 0]))
            self.assertTrue(self._all_matched(white[:, 0], white[:, -1]))


class BaselineCrawlTests(unittest.TestCase):
    def test_wind_global_rels_crawls_hierarchy(self):
        import fetch_live_baseline as flb
        base = "https://owner.github.io/repo"
        docs = {
            f"{base}/wind_global/loader.kml":
                f'<kml><NetworkLink><Link><href>{base}/wind_global/generations/g1/parent.kml</href></Link></NetworkLink></kml>',
            f"{base}/wind_global/generations/g1/parent.kml":
                f'<kml><href>{base}/wind_global/generations/g1/children/child_000.kml</href></kml>',
            f"{base}/wind_global/generations/g1/children/child_000.kml":
                f'<kml><href>{base}/wind_global/generations/g1/tiles/band_000_t0.png</href></kml>',
        }
        rels = flb.wind_global_rels(base, docs.get)
        self.assertIn("wind_global/loader.kml", rels)
        self.assertIn("wind_global/metadata.json", rels)
        self.assertIn("wind_global/current.png", rels)
        self.assertIn("wind_global/generations/g1/children/child_000.kml", rels)
        self.assertIn("wind_global/generations/g1/tiles/band_000_t0.png", rels)
        self.assertEqual(flb.wind_global_rels(base, lambda u: None), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
