#!/usr/bin/env python3
"""Tests for per-product snapshot retention. No artifacts are touched."""
from __future__ import annotations

import copy
import datetime as dt
import json
import unittest
from pathlib import Path

import snapshot_retention as sr

NOW = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)


def stamp(i: int) -> str:
    return (NOW - dt.timedelta(minutes=100 - i)).isoformat()


def materiality(total=None, region=None, critical=None, critical_product=None,
                baseline=True):
    metrics = {"baseline_available": baseline}
    if total is not None:
        metrics["coverage_lost_pct"] = total
    if region is not None:
        metrics.update(major_region_defined=True, major_region_lost_pct=region)
    if critical is not None:
        metrics.update(critical_product_defined=True,
                       critical_product=critical_product or "cloud_cover_na",
                       critical_lost_pct=critical)
    return sr.materiality(metrics)


def record(i, product="p", status="success", *, pinned=False,
           mat=None, verified=None, expires_days=90, digest=None):
    expires = (NOW + dt.timedelta(days=expires_days)).isoformat()
    if verified is None:
        verified = status == "success"
    return {
        "kind": "product",
        "artifact_id": str(i), "name": f"site-{product}", "product": product,
        "size": 1000 + i, "created": stamp(i), "expires": expires,
        "expired": False, "digest": digest if digest is not None else f"d{i}",
        "run_id": f"r{i}", "run_conclusion": "success",
        "status": status, "verified": verified, "pinned": pinned,
        "pin": {"reason": "x"} if pinned else None,
        "materiality": mat or materiality(baseline=False),
        "bundled_dirs": sr.bundled_dirs(product),
    }


def state(*, lkg=None, pins=(), product="p"):
    entry = {}
    if lkg is not None:
        entry["last_known_good"] = {"artifact_id": str(lkg), "digest": f"d{lkg}"}
    if pins:
        entry["pins"] = {str(pin): {"reason": "pinned"} for pin in pins}
    return {sr.STATE_KEY: {"schema": 1, "products": {product: entry}}}


def run(records, st, *, strict=False):
    # Legacy ring tests exercise the explicit 10/10 mode.
    return sr.plan(records, st, now=NOW, strict_products=strict,
                   success_limit=10, failed_limit=10)


def run_zero(records, st, *, strict=False):
    # Production default: zero historical snapshots, current LKG only.
    return sr.plan(records, st, now=NOW, strict_products=strict)


def blocked_text(result):
    return " ".join(" ".join(v) for v in
                    result["summary"].get("blocked_reasons", {}).values())


def decision(result, artifact_id):
    matches = [d for d in result["decisions"]
               if d["artifact_id"] == str(artifact_id)]
    assert len(matches) == 1, matches
    return matches[0]


class SuccessRingTests(unittest.TestCase):
    def test_exactly_ten_successful(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=12))
        kept = [d for d in result["decisions"]
                if d["tier"] == "success" and d["action"] == "keep"]
        deleted = [d["artifact_id"] for d in result["decisions"]
                   if d["tier"] == "success" and d["action"] == "delete"]
        self.assertEqual(len(kept), 10)
        self.assertEqual(set(deleted), {"1", "2"})

    def test_last_known_good_older_than_top_ten_is_protected(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=1))
        self.assertEqual(decision(result, 1)["action"], "keep")
        kept = [d for d in result["decisions"]
                if d["tier"] == "success" and d["action"] == "keep"]
        self.assertEqual(len(kept), 10)
        self.assertEqual(decision(result, 1)["action"], "keep")
        self.assertEqual(decision(result, 2)["action"], "delete")
        self.assertEqual(decision(result, 3)["action"], "delete")

    def test_lkg_and_pins_never_exceed_absolute_ceiling(self):
        records = [record(i, pinned=True) for i in range(1, 11)]
        records.append(record(11))  # LKG outside the 10 pinned snapshots
        result = run(records, state(lkg=11, pins=range(1, 11)))
        kept = [d for d in result["decisions"]
                if d["tier"] == "success" and d["action"] == "keep"]
        self.assertEqual(len(kept), 10)
        self.assertIn("11", {d["artifact_id"] for d in kept})
        self.assertIn("pinned snapshot outside success ceiling",
                      blocked_text(result))
        self.assertTrue(any(d["tier"] == "success-overflow"
                            for d in result["decisions"]))

    def test_success_ring_never_exceeds_ten_for_any_count(self):
        for count in (0, 1, 9, 10, 11, 25):
            for pin_count in (0, 1, 9, 10):
                records = [record(i, pinned=i <= pin_count)
                           for i in range(1, count + 1)]
                if not records:
                    continue
                lkg = count  # newest, always present
                result = run(records, state(lkg=lkg,
                                            pins=range(1, pin_count + 1)))
                kept = [d for d in result["decisions"]
                        if d["tier"] == "success" and d["action"] == "keep"]
                self.assertLessEqual(len(kept), 10, (count, pin_count))

    def test_missing_last_known_good_blocks_success_pruning(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=999))
        self.assertIn("last-known-good", blocked_text(result))
        self.assertFalse(any(d["tier"] == "success" and d["action"] == "delete"
                             for d in result["decisions"]))

    def test_unset_last_known_good_blocks_success_pruning(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state())
        self.assertIn("last-known-good", blocked_text(result))
        self.assertFalse(any(d["tier"] == "success" and d["action"] == "delete"
                             for d in result["decisions"]))

    def test_unverified_success_is_not_counted_or_pruned(self):
        records = [record(i) for i in range(1, 12)]
        records.append(record(20, verified=False, digest=""))
        result = run(records, state(lkg=11))
        self.assertEqual(decision(result, 20)["action"], "keep")
        self.assertIn("lacks verification", blocked_text(result))


class FailedRingTests(unittest.TestCase):
    def test_exactly_ten_failed(self):
        records = [record(i, status="failed", mat=materiality(2)) for i in range(1, 13)]
        result = run(records, state(lkg=99))
        kept = [d for d in result["decisions"]
                if d["tier"] == "failed" and d["action"] == "keep"]
        deleted = [d["artifact_id"] for d in result["decisions"]
                   if d["tier"] == "failed" and d["action"] == "delete"]
        self.assertEqual(len(kept), 10)
        self.assertEqual(set(deleted), {"1", "2"})

    def test_pinned_counts_and_oldest_unpinned_replaced(self):
        records = [record(i, status="failed", mat=materiality(2),
                          pinned=(i == 1)) for i in range(1, 11)]
        records.append(record(11, status="failed", mat=materiality(2)))
        result = run(records, state(lkg=99, pins={1}))
        self.assertEqual(decision(result, 1)["action"], "keep")
        self.assertEqual(decision(result, 2)["action"], "delete")
        self.assertEqual(decision(result, 11)["action"], "keep")
        kept = [d for d in result["decisions"]
                if d["tier"] == "failed" and d["action"] == "keep"]
        self.assertEqual(len(kept), 10)

    def test_all_pinned_overflow_is_lightweight_only(self):
        records = [record(i, status="failed", mat=materiality(2),
                          pinned=True) for i in range(1, 11)]
        records.append(record(11, status="failed", mat=materiality(2)))
        result = run(records, state(lkg=99, pins=range(1, 11)))
        self.assertEqual(decision(result, 11)["action"], "delete")
        self.assertEqual(decision(result, 11)["tier"], "failed-overflow")
        self.assertTrue(decision(result, 11)["diagnostic"])
        self.assertTrue(any(d["artifact_id"] == "11"
                            for d in result["diagnostics"]))
        kept = [d for d in result["decisions"]
                if d["tier"] == "failed" and d["action"] == "keep"]
        self.assertEqual(len(kept), 10)

    def test_pins_beyond_ceiling_are_blocked_not_counted_in_ring(self):
        records = [record(i, status="failed", mat=materiality(2),
                          pinned=True) for i in range(1, 12)]
        result = run(records, state(pins=range(1, 12)))
        kept = [d for d in result["decisions"]
                if d["tier"] == "failed" and d["action"] == "keep"]
        blocked = [d for d in result["decisions"]
                   if d["tier"] == "failed-overflow"
                   and d["action"] == "blocked"]
        self.assertEqual(len(kept), 10)
        self.assertEqual(len(blocked), 1)
        self.assertEqual(result["summary"]["physical_overflow"]["count"], 1)
        self.assertIn("exceed", blocked_text(result))
        self.assertTrue(any("physically retained" in d["reason"]
                            for d in blocked))

    def test_failed_duplicate_of_success_does_not_consume_slot(self):
        records = [record(1)]  # successful content digest d1
        records += [record(100 + i, status="failed", mat=materiality(2))
                    for i in range(1, 11)]
        records.append(record(99, status="failed", digest="d1",
                              mat=materiality(2)))
        result = run(records, state(lkg=1))
        self.assertEqual(decision(result, 99)["tier"], "duplicate")
        self.assertEqual(decision(result, 99)["action"], "delete")
        kept = [d for d in result["decisions"]
                if d["tier"] == "failed" and d["action"] == "keep"]
        self.assertEqual(len(kept), 10)

    def test_minor_failure_does_not_consume_slot(self):
        records = [record(i, status="failed", mat=materiality(2))
                   for i in range(1, 11)]
        records.append(record(11, status="failed", mat=materiality(0.5)))
        result = run(records, state(lkg=99))
        self.assertEqual(decision(result, 11)["tier"], "minor")
        self.assertEqual(decision(result, 11)["action"], "delete")
        self.assertTrue(decision(result, 11)["diagnostic"])

    def test_materiality_conditions_are_independent(self):
        # 1% total coverage alone, with no region mask or critical registry
        self.assertTrue(materiality(1.0)["qualifies"])
        self.assertFalse(materiality(0.99)["qualifies"])
        self.assertIsNotNone(materiality(0.99)["qualifies"])
        # no total baseline, but a real regional definition
        region = sr.materiality({"major_region_defined": True,
                                 "major_region_lost_pct": 5.0})
        self.assertTrue(region["qualifies"])
        # no total baseline, but a real critical-product definition
        critical = sr.materiality({"critical_product_defined": True,
                                   "critical_product": "cloud_cover_na",
                                   "critical_lost_pct": 10.0})
        self.assertTrue(critical["qualifies"])
        # no condition available at all
        self.assertIsNone(materiality(baseline=False)["qualifies"])

    def test_materiality_unavailable_disables_failed_pruning(self):
        records = [record(i, status="failed",
                          mat=materiality(baseline=False)) for i in range(1, 13)]
        result = run(records, state(lkg=99))
        self.assertIn("materiality unavailable", blocked_text(result))
        self.assertFalse(any(d["tier"] == "failed" and d["action"] == "delete"
                             for d in result["decisions"]))

    def test_thresholds(self):
        self.assertFalse(materiality(0.99)["qualifies"])
        self.assertTrue(materiality(1.0)["qualifies"])
        self.assertFalse(materiality(0, region=4.9)["qualifies"])
        self.assertTrue(materiality(0, region=5.0)["qualifies"])
        self.assertFalse(materiality(0, critical=9.9)["qualifies"])
        self.assertTrue(materiality(0, critical=10.0)["qualifies"])

    def test_separate_success_and_failed_rings(self):
        records = ([record(i) for i in range(1, 13)]
                   + [record(100 + i, status="failed", mat=materiality(2))
                      for i in range(1, 13)])
        result = run(records, state(lkg=12))
        success_kept = [d for d in result["decisions"]
                        if d["tier"] == "success" and d["action"] == "keep"]
        failed_kept = [d for d in result["decisions"]
                       if d["tier"] == "failed" and d["action"] == "keep"]
        self.assertEqual(len(success_kept), 10)
        self.assertEqual(len(failed_kept), 10)


class PruneTests(unittest.TestCase):
    def test_dry_run_never_deletes(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=1))
        called = []
        summary = sr.apply_deletions(result, called.append)
        self.assertEqual(called, [])
        self.assertEqual(summary["planned"], 2)
        self.assertFalse(summary["confirmed"])

    def test_confirm_deletes_only_ring_excess(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=1))
        called = []
        summary = sr.apply_deletions(result, called.append, confirm=True)
        self.assertEqual(sorted(called), ["2", "3"])
        self.assertNotIn("1", called)  # LKG
        self.assertEqual(summary["deleted"], 2)

    def test_failure_is_recorded(self):
        records = [record(i) for i in range(1, 13)]
        result = run(records, state(lkg=1))
        def delete(artifact_id):
            if artifact_id == "2":
                raise RuntimeError("boom")
            return 204
        audit = []
        summary = sr.apply_deletions(result, delete, confirm=True,
                                     audit_sink=audit.append)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["deleted"], 1)
        self.assertTrue(any(a["status"].startswith("failed") for a in audit))

    def test_all_pinned_overflow_deletes_only_new_unpinned(self):
        records = [record(i, status="failed", mat=materiality(2),
                          pinned=True) for i in range(1, 11)]
        records.append(record(11, status="failed", mat=materiality(2)))
        result = run(records, state(lkg=99, pins=range(1, 11)))
        called = []
        sr.apply_deletions(result, called.append, confirm=True)
        self.assertEqual(called, ["11"])

    def test_blocked_pins_are_never_deleted(self):
        records = [record(i, status="failed", mat=materiality(2),
                          pinned=True) for i in range(1, 12)]
        result = run(records, state(pins=range(1, 12)))
        called = []
        sr.apply_deletions(result, called.append, confirm=True)
        self.assertEqual(called, [])


class ZeroRetentionTests(unittest.TestCase):
    def test_zero_mode_keeps_only_lkg(self):
        records = [record(i) for i in range(1, 13)]
        result = run_zero(records, state(lkg=1))
        kept = [d for d in result["decisions"]
                if d["tier"] == "success" and d["action"] == "keep"]
        self.assertEqual([d["artifact_id"] for d in kept], ["1"])
        self.assertEqual(len([d for d in result["decisions"]
                              if d["action"] == "delete"]), 11)

    def test_zero_mode_missing_lkg_blocks(self):
        records = [record(i) for i in range(1, 13)]
        result = run_zero(records, state())
        self.assertIn("last-known-good", blocked_text(result))
        self.assertFalse(any(d["action"] == "delete" for d in result["decisions"]))

    def test_zero_mode_failed_snapshots_become_diagnostics(self):
        records = [record(i, status="failed", mat=materiality(2))
                   for i in range(1, 4)]
        result = run_zero(records, state(lkg=99))
        self.assertFalse(any(d["tier"] == "failed" and d["action"] == "keep"
                             for d in result["decisions"]))
        self.assertEqual(len([d for d in result["decisions"]
                              if d["action"] == "delete"]), 3)
        self.assertEqual(len(result["diagnostics"]), 3)

    def test_zero_mode_pinned_failed_is_blocked_not_kept(self):
        records = [record(1, status="failed", mat=materiality(2), pinned=True)]
        result = run_zero(records, state(lkg=99, pins={1}))
        entry = decision(result, 1)
        self.assertEqual(entry["action"], "blocked")

    def test_zero_mode_no_accumulation_across_repeated_runs(self):
        for count in range(2, 8):
            records = [record(i) for i in range(1, count + 1)]
            result = run_zero(records, state(lkg=count))
            kept = [d for d in result["decisions"]
                    if d["tier"] == "success" and d["action"] == "keep"]
            self.assertEqual(len(kept), 1, count)

    def test_pin_rejects_full_snapshot_by_default(self):
        with self.assertRaises(ValueError):
            sr.pin({}, product="p", artifact_id="1", digest="d", reason="r",
                   operator="o", now=NOW)


class ProductAndStateTests(unittest.TestCase):
    def test_products_are_independent(self):
        records = ([record(i, "a") for i in range(1, 13)]
                   + [record(100 + i, "b") for i in range(1, 3)])
        st = {sr.STATE_KEY: {"schema": 1, "products": {
            "a": {"last_known_good": {"artifact_id": "12"}},
            "b": {"last_known_good": {"artifact_id": "101"}}}}}
        result = run(records, st)
        self.assertEqual(
            len([d for d in result["decisions"]
                 if d["product"] == "a" and d["action"] == "delete"]), 2)
        self.assertEqual(
            len([d for d in result["decisions"]
                 if d["product"] == "b" and d["action"] == "delete"]), 0)

    def test_failed_never_becomes_last_known_good(self):
        records = [record(1), record(2, status="failed", mat=materiality(2))]
        st = state(lkg=1)
        result = run(records, st)
        proposed = sr.propose_state(st, result, now=NOW)
        self.assertEqual(
            proposed[sr.STATE_KEY]["products"]["p"]["last_known_good"]["artifact_id"],
            "1")

    def test_propose_state_rings(self):
        records = [record(i) for i in range(1, 13)]
        st = state(lkg=12)
        result = run(records, st)
        proposed = sr.propose_state(st, result, now=NOW)
        entry = proposed[sr.STATE_KEY]["products"]["p"]
        self.assertEqual(len(entry["success_ring"]), 10)
        self.assertIn("12", entry["success_ring"])

    def test_pin_and_unpin(self):
        st = {}
        sr.pin(st, product="p", artifact_id="7", digest="d7", reason="keep",
               operator="me", now=NOW, allow_full_snapshot=True)
        self.assertIn("7", st[sr.STATE_KEY]["products"]["p"]["pins"])
        sr.unpin(st, product="p", artifact_id="7")
        self.assertNotIn("7", st[sr.STATE_KEY]["products"]["p"]["pins"])

    def test_set_last_known_good(self):
        st = {}
        sr.set_last_known_good(st, product="p", artifact_id="9", digest="d9",
                               now=NOW)
        self.assertEqual(
            st[sr.STATE_KEY]["products"]["p"]["last_known_good"]["artifact_id"],
            "9")

    def test_pin_expiry_warning_is_honest(self):
        records = [record(1, status="failed", mat=materiality(2), pinned=True,
                          expires_days=3)]
        result = run(records, state(lkg=99, pins={1}))
        warnings = [d for d in result["diagnostics"]
                    if "90-day" in d["reason"] or "pin expires" in d["reason"]]
        self.assertTrue(warnings)

    def test_unknown_conclusion_retained(self):
        records = [record(1, status="unknown")]
        records[0]["verified"] = False
        result = run(records, state(lkg=99))
        self.assertEqual(decision(result, 1)["action"], "keep")

    def test_expired_artifact_is_metadata_only(self):
        records = [record(1, status="failed", mat=materiality(2))]
        records[0]["expired"] = True
        result = run(records, state(lkg=99))
        self.assertEqual(decision(result, 1)["tier"], "expired")
        self.assertEqual(decision(result, 1)["action"], "keep")

    def test_no_mutation_of_inputs(self):
        records = [record(i) for i in range(1, 13)]
        st = state(lkg=12)
        before_records, before_state = copy.deepcopy(records), copy.deepcopy(st)
        run(records, st)
        self.assertEqual(records, before_records)
        self.assertEqual(st, before_state)

    def test_duplicate_artifact_yields_one_decision(self):
        records = [record(1), record(1, status="failed", mat=materiality(2))]
        result = run(records, state(lkg=99))
        self.assertEqual(len([d for d in result["decisions"]
                              if d["artifact_id"] == "1"]), 1)

    def test_repetitive_legacy_diagnostics_are_aggregated(self):
        records = [record(i, status="unknown") for i in range(1, 51)]
        for item in records:
            item["verified"] = False
        result = run(records, state(lkg=99))
        aggregates = [d for d in result["diagnostics"]
                      if d.get("kind") == "aggregate"]
        self.assertTrue(aggregates)
        self.assertEqual(sum(a["count"] for a in aggregates), 50)
        self.assertLess(len(result["diagnostics"]), 10)

    def test_diagnostic_fields(self):
        records = [record(1, status="failed", mat=materiality(0.1))]
        result = run(records, state(lkg=99))
        diag = result["diagnostics"][0]
        for key in ("artifact_id", "name", "product", "size", "created",
                    "expires", "digest", "run_id", "status", "materiality",
                    "reason"):
            self.assertIn(key, diag)


class ClassificationTests(unittest.TestCase):
    def test_coverage_metrics_from_actual_alpha(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "expected" / "p"
            candidate = Path(tmp) / "candidate" / "p"
            expected.mkdir(parents=True)
            candidate.mkdir(parents=True)
            Image.new("RGBA", (10, 10), (0, 0, 0, 255)).save(
                expected / "current.png")
            img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
            for x in range(10):
                for y in range(9):
                    img.putpixel((x, y), (0, 0, 0, 255))
            img.save(candidate / "current.png")
            metrics = sr.coverage_metrics(expected.parent,
                                          candidate.parent)
            self.assertTrue(metrics["baseline_available"])
            self.assertEqual(metrics["coverage_lost_pct"], 10.0)
            self.assertFalse(metrics["major_region_defined"])
            self.assertFalse(metrics["critical_product_defined"])

    def test_collect_runs_paginates(self):
        pages = {
            1: {"workflow_runs": [{"id": 1, "conclusion": "success"},
                                  {"id": 2, "conclusion": "failure"}]},
        }
        runs = sr.collect_runs(lambda page: pages.get(
            page, {"workflow_runs": []}))
        self.assertEqual(runs, {"1": "success", "2": "failure"})
        cache = sr.collect_runs(lambda page: pages.get(
            page, {"workflow_runs": []}), return_meta=True)
        self.assertEqual(cache, {"runs": {"1": "success", "2": "failure"},
                                 "complete": True, "pages": 1})

    def test_collect_runs_marks_page_limit_as_incomplete(self):
        page = {"workflow_runs": [{"id": i, "conclusion": "success"}
                                  for i in range(100)]}
        cache = sr.collect_runs(lambda _: page, max_pages=2, return_meta=True)
        self.assertFalse(cache["complete"])
        self.assertEqual(cache["pages"], 2)

    def test_run_conclusions(self):
        self.assertEqual(sr.classify_run("success"), "success")
        self.assertEqual(sr.classify_run("failure"), "failed")
        self.assertEqual(sr.classify_run("timed_out"), "failed")
        self.assertEqual(sr.classify_run("cancelled"), "ignored")
        self.assertEqual(sr.classify_run(None), "unknown")

    def test_build_record_joins_runs_metrics_and_pins(self):
        row = {"id": "7", "name": "site-cloud_cover_na", "size": "123",
               "created": stamp(7), "expires": (NOW + dt.timedelta(days=30)).isoformat(),
               "expired": "False", "digest": "sha256:abc", "run_id": "r7",
               "head_sha": "abc", "head_branch": "main"}
        st = state(lkg=7, pins={7}, product="cloud_cover_na")
        rec = sr.build_record(
            row, runs={"r7": "failure"},
            metrics={"7": {"baseline_available": True,
                           "coverage_lost_pct": 1.5}}, state=st, now=NOW)
        self.assertEqual(rec["product"], "cloud_cover_na")
        self.assertEqual(rec["status"], "failed")
        self.assertTrue(rec["pinned"])
        self.assertTrue(rec["materiality"]["qualifies"])

    def test_non_snapshot_artifacts_not_in_product_rings(self):
        records = [
            {"kind": "transport", "artifact_id": "1", "name": "github-pages",
             "product": "github_pages", "size": 10, "created": stamp(1),
             "expires": None, "expired": False, "digest": "d", "run_id": "r",
             "run_conclusion": None, "status": "unknown", "verified": False,
             "pinned": False, "pin": None,
             "materiality": materiality(baseline=False), "bundled_dirs": []},
            record(2),
        ]
        result = run(records, state(lkg=2))
        self.assertEqual(decision(result, 1)["tier"], "non-snapshot")
        self.assertNotIn("github_pages", result["summary"]["products"])

    def test_job_level_conclusion_preferred(self):
        row = {"id": "7", "name": "site-cloud_cover_na", "size": "1",
               "created": stamp(7), "expires": (NOW + dt.timedelta(days=30)).isoformat(),
               "expired": "False", "digest": "d", "run_id": "r7",
               "head_sha": "x", "head_branch": "main"}
        rec = sr.build_record(
            row, runs={"r7": "success"},
            jobs={"r7": {"cloud_cover_na": "failure"}},
            metrics={}, state={}, now=NOW)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["conclusion_source"], "job-conclusion")

    def test_bundled_streams(self):
        records = [record(i, "cloud_cover_na") for i in range(1, 13)]
        st = state(lkg=12, product="cloud_cover_na")
        strict = run(records, st, strict=True)
        stream = run(records, st, strict=False)
        self.assertIn("bundled", blocked_text(strict))
        self.assertFalse(any(d["action"] == "delete"
                             for d in strict["decisions"]))
        self.assertEqual(len([d for d in stream["decisions"]
                              if d["action"] == "delete"]), 2)


class EndToEndTests(unittest.TestCase):
    def test_new_success_and_failure_rings_together(self):
        records = [record(i, "a") for i in range(1, 13)]
        records += [record(100 + i, "b", status="failed",
                           mat=materiality(2), pinned=(i == 1))
                    for i in range(1, 13)]
        st = {sr.STATE_KEY: {"schema": 1, "products": {
            "a": {"last_known_good": {"artifact_id": "1"}},
            "b": {}}}}
        result = run(records, st)
        a_keep = [d for d in result["decisions"]
                  if d["product"] == "a" and d["tier"] == "success"
                  and d["action"] == "keep"]
        b_keep = [d for d in result["decisions"]
                  if d["product"] == "b" and d["tier"] == "failed"
                  and d["action"] == "keep"]
        self.assertEqual(len(a_keep), 10)
        self.assertIn("1", {d["artifact_id"] for d in a_keep})
        self.assertEqual(len(b_keep), 10)
        self.assertIn("101", {d["artifact_id"] for d in b_keep})
        self.assertFalse(any(d["action"] == "keep" and d["tier"] == "minor"
                             for d in result["decisions"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
