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
