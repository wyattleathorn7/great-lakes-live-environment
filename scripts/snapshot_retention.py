#!/usr/bin/env python3
"""Per-product snapshot retention for GLLE artifact snapshots.

Zero-history policy:
  * zero successful historical snapshots per product;
  * zero failed historical snapshots per product;
  * only currently deployed products and artifacts needed by an active or
    incomplete publication are protected;
  * failed snapshots become lightweight diagnostics, never full archives;
  * active deletion is enforced automatically by zero_history_cleanup.py
    under the deployment-state CAS and active-run checks.

This module is a classification planner. It never deletes an artifact.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import deployment_state

SUCCESS_LIMIT = 0
FAILED_LIMIT = 0
TOTAL_COVERAGE_LOSS_PCT = 1.0
MAJOR_REGION_LOSS_PCT = 5.0
CRITICAL_LOSS_PCT = 10.0
PIN_EXPIRY_WARNING_DAYS = 7
STATE_KEY = "snapshot_retention"

# Artifact streams that currently bundle more than one site directory.  In
# stream mode they share one ring; strict mode refuses to prune them until the
# uploads are split.
BUNDLED_STREAMS = {
    "wind_na": ["wind_na", "wind_na_basin", "wind_na_global",
                "wind_na_continental"],
    "air_temperature_na": ["air_temperature_na", "air_temperature_na_basin",
                           "air_temperature_na_global",
                           "air_temperature_na_continental"],
    "cloud_cover_na": ["cloud_cover_na", "cloud_cover_na_basin",
                       "cloud_cover_na_global", "cloud_cover_na_continental"],
    "precipitation_na": ["precipitation_na", "precipitation_na_basin",
                         "precipitation_na_global",
                         "precipitation_na_continental"],
    "water_temperature": ["water_temperature",
                          "water_temperature_global",
                          "water_temperature_continental"],
}

TERMINAL_SUCCESS = {"success"}
TERMINAL_FAILED = {"failure", "timed_out", "action_required",
                   "startup_failure"}
IGNORED = {"cancelled", "skipped", "neutral"}


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def parse_time(value):
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def artifact_kind(artifact_name: str) -> str:
    name = str(artifact_name or "")
    if name == "github-pages" or name.startswith("github-pages-"):
        return "transport"
    if name.startswith("site-"):
        return "product"
    return "other"


def product_of(artifact_name: str) -> str:
    name = str(artifact_name or "")
    if name.startswith("site-"):
        name = name[len("site-"):]
    return name.replace("-", "_")


def bundled_dirs(product: str) -> list[str]:
    return list(BUNDLED_STREAMS.get(product, [product]))


def classify_run(conclusion: str | None) -> str:
    if conclusion in TERMINAL_SUCCESS:
        return "success"
    if conclusion in TERMINAL_FAILED:
        return "failed"
    if conclusion in IGNORED:
        return "ignored"
    return "unknown"


def materiality(metrics: dict | None) -> dict:
    """Evaluate each established threshold independently.

    A missing regional mask or critical-product registry does not disable the
    1% total-coverage condition.  A condition is evaluated only when its own
    real baseline/definition is available; if none are available the result is
    qualifies=None and the caller must block pruning for that product.
    """
    result = {
        "qualifies": None,
        "reason": "materiality baselines unavailable",
        "thresholds": {
            "total_coverage_pct": TOTAL_COVERAGE_LOSS_PCT,
            "major_region_pct": MAJOR_REGION_LOSS_PCT,
            "critical_pct": CRITICAL_LOSS_PCT,
        },
        "checks": {},
    }
    if not isinstance(metrics, dict):
        return result
    checks = {}
    total = metrics.get("coverage_lost_pct")
    if metrics.get("baseline_available") and isinstance(total, (int, float)):
        checks["total_coverage"] = float(total) >= TOTAL_COVERAGE_LOSS_PCT
    if metrics.get("major_region_defined"):
        region = metrics.get("major_region_lost_pct")
        if isinstance(region, (int, float)):
            checks["major_region"] = float(region) >= MAJOR_REGION_LOSS_PCT
    if metrics.get("critical_product_defined") and metrics.get("critical_product"):
        critical = metrics.get("critical_lost_pct")
        if isinstance(critical, (int, float)):
            checks["critical"] = float(critical) >= CRITICAL_LOSS_PCT
    if not checks:
        return result
    result.update(
        qualifies=any(checks.values()), checks=checks,
        reason=("qualifying material failure" if any(checks.values())
                else "below materiality thresholds"),
        coverage_lost_pct=total,
        major_region_lost_pct=metrics.get("major_region_lost_pct"),
        critical_product=metrics.get("critical_product"),
        critical_lost_pct=metrics.get("critical_lost_pct"))
    return result


def coverage_metrics(expected_root, candidate_root) -> dict:
    """Measure valid-pixel coverage from actual current.png alpha channels.

    No expected mask or regional definition is invented.  Only the total
    coverage-loss threshold can be evaluated from this data; region and
    critical checks stay explicitly undefined.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - CI installs Pillow
        raise RuntimeError("Pillow is required for coverage measurement") from exc
    expected_root, candidate_root = Path(expected_root), Path(candidate_root)
    products = {}
    total_expected = total_candidate = 0
    for expected in sorted(expected_root.rglob("current.png")):
        rel = expected.relative_to(expected_root)
        candidate = candidate_root / rel
        expected_img = Image.open(expected).convert("RGBA")
        expected_valid = sum(count for value, count in
                             enumerate(expected_img.getchannel("A").histogram())
                             if value > 0)
        if candidate.is_file():
            candidate_img = Image.open(candidate).convert("RGBA")
            candidate_valid = sum(count for value, count in
                                  enumerate(candidate_img.getchannel("A").histogram())
                                  if value > 0)
        else:
            candidate_valid = 0
        product = rel.parent.as_posix()
        lost = (max(0, expected_valid - candidate_valid) / expected_valid * 100
                if expected_valid else 0.0)
        products[product] = {
            "expected_valid_pixels": expected_valid,
            "candidate_valid_pixels": candidate_valid,
            "coverage_lost_pct": round(lost, 4),
        }
        total_expected += expected_valid
        total_candidate += candidate_valid
    if not products or total_expected == 0:
        return {"baseline_available": False,
                "reason": "no expected current.png coverage data",
                "major_region_defined": False,
                "critical_product_defined": False,
                "products": products}
    total_lost = (max(0, total_expected - total_candidate)
                  / total_expected * 100)
    return {
        "baseline_available": True,
        "coverage_lost_pct": round(total_lost, 4),
        "expected_valid_pixels": total_expected,
        "candidate_valid_pixels": total_candidate,
        "major_region_defined": False,
        "critical_product_defined": False,
        "products": products,
    }


def product_state(state: dict, product: str) -> dict:
    return (((state or {}).get(STATE_KEY) or {}).get("products") or {}).get(
        product) or {}


def pins_for(state: dict, product: str) -> dict:
    return dict(product_state(state, product).get("pins") or {})


def collect_runs(fetch_page, *, max_pages: int = 300,
                 return_meta: bool = False) -> dict:
    """Collect run conclusions and optionally report whether pagination completed."""
    runs = {}
    complete = False
    pages = 0
    for page in range(1, max_pages + 1):
        pages = page
        data = fetch_page(page)
        items = data.get("workflow_runs") or []
        for item in items:
            runs[str(item.get("id"))] = item.get("conclusion")
        if len(items) < 100:
            complete = True
            break
    if return_meta:
        return {"runs": runs, "complete": complete, "pages": pages}
    return runs


def fetch_runs_page(api_url, repo, token, page, per_page=100, timeout=60):
    url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/runs"
           f"?per_page={per_page}&page={page}")
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "great-lakes-live-environment retention/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def load_artifacts(path) -> list[dict]:
    lines = Path(path).read_text().splitlines()
    if not lines:
        return []
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        row = dict(zip(header, line.split("\t")))
        row["size"] = int(row.get("size") or 0)
        rows.append(row)
    return rows


def load_json(path) -> dict:
    if not path or not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text())


def job_conclusion(product: str, jobs_for_run: dict) -> str | None:
    """Match an artifact stream to a job conclusion when a mapping is given."""
    target = product.replace("_", "-").lower()
    species = (product.split("_", 1)[1]
               if product.startswith("gamefish_") else None)
    for name, conclusion in (jobs_for_run or {}).items():
        key = str(name).replace("_", "-").lower()
        if key == target or key.startswith(target + " ") or target in key:
            return conclusion
        if species and species.replace("_", "-") in key:
            return conclusion
    return None


def build_record(row: dict, *, runs: dict, metrics: dict, state: dict,
                 now: dt.datetime, jobs: dict | None = None) -> dict:
    product = product_of(row.get("name"))
    run_id = str(row.get("run_id") or "")
    conclusion = job_conclusion(product, (jobs or {}).get(run_id) or {})
    source = "job-conclusion" if conclusion is not None else "run-conclusion"
    if conclusion is None:
        conclusion = runs.get(run_id)
    status = classify_run(conclusion)
    created = parse_time(row.get("created"))
    expires = parse_time(row.get("expires"))
    expired = (str(row.get("expired")).lower() == "true"
               or (expires is not None and expires <= now))
    digest = row.get("digest")
    pins = pins_for(state, product)
    pin = pins.get(str(row.get("id")))
    record = {
        "kind": artifact_kind(row.get("name")),
        "artifact_id": str(row.get("id")),
        "name": row.get("name"),
        "product": product,
        "size": int(row.get("size") or 0),
        "created": created.isoformat() if created else None,
        "expires": expires.isoformat() if expires else None,
        "expired": expired,
        "digest": digest,
        "run_id": run_id,
        "run_conclusion": conclusion,
        "conclusion_source": source,
        "status": status,
        "verified": bool(status == "success" and digest and not expired),
        "pinned": pin is not None,
        "pin": pin,
        "materiality": materiality(metrics.get(str(row.get("id")))),
        "bundled_dirs": bundled_dirs(product),
    }
    if expires and pin:
        days = (expires - now).total_seconds() / 86400
        record["pin_expires_in_days"] = round(days, 2)
        record["pin_expiring_soon"] = days <= PIN_EXPIRY_WARNING_DAYS
    return record


def _newest(records):
    return sorted(records, key=lambda r: (r.get("created") or "",
                                         r.get("artifact_id") or ""),
                  reverse=True)


def _decision(record, *, tier, action, reason, diagnostic=False):
    return {
        "artifact_id": record["artifact_id"], "name": record["name"],
        "product": record["product"], "size": record["size"],
        "created": record["created"], "expires": record["expires"],
        "status": record["status"], "pinned": record["pinned"],
        "tier": tier, "action": action, "reason": reason,
        "diagnostic": diagnostic,
        "materiality": record["materiality"],
        "pin_expires_in_days": record.get("pin_expires_in_days"),
    }


AGGREGATE_REASONS = (
    "workflow-run conclusion unknown",
    "materiality unavailable; failed snapshot retained",
    "last-known-good missing; success pruning disabled",
    "successful artifact lacks verification",
    "pin expires with the 90-day artifact limit",
)


def compact_diagnostics(diagnostics: list[dict]) -> list[dict]:
    """Collapse repetitive per-artifact legacy records into one per product."""
    grouped = {}
    individual = []
    for item in diagnostics:
        reason = item.get("reason") or ""
        if any(reason.startswith(prefix) for prefix in AGGREGATE_REASONS):
            key = (item.get("product"), reason)
            entry = grouped.setdefault(key, {
                "schema": 1, "kind": "aggregate", "product": item.get("product"),
                "reason": reason, "count": 0, "bytes": 0,
                "first_artifact_id": None, "last_artifact_id": None,
                "created_min": None, "created_max": None,
                "note": "individual legacy records elided; counts preserved"})
            entry["count"] += 1
            entry["bytes"] += int(item.get("size") or 0)
            created = item.get("created") or ""
            if entry["created_min"] is None or created < entry["created_min"]:
                entry["created_min"] = created
                entry["first_artifact_id"] = item.get("artifact_id")
            if entry["created_max"] is None or created > entry["created_max"]:
                entry["created_max"] = created
                entry["last_artifact_id"] = item.get("artifact_id")
        else:
            individual.append(item)
    aggregates = [grouped[key] for key in sorted(grouped)]
    return aggregates + individual


def _diagnostic(record, reason):
    return {
        "schema": 1, "artifact_id": record["artifact_id"],
        "name": record["name"], "product": record["product"],
        "size": record["size"], "created": record["created"],
        "expires": record["expires"], "digest": record["digest"],
        "run_id": record["run_id"], "run_conclusion": record["run_conclusion"],
        "status": record["status"], "pinned": record["pinned"],
        "materiality": record["materiality"], "reason": reason,
    }


def plan(records: list[dict], state: dict, *, now: dt.datetime | None = None,
         strict_products: bool = False, success_limit: int = SUCCESS_LIMIT,
         failed_limit: int = FAILED_LIMIT) -> dict:
    now = now or now_utc()
    grouped = defaultdict(list)
    non_snapshot = []
    for record in records:
        if record.get("kind", "product") != "product":
            non_snapshot.append(record)
        else:
            grouped[record["product"]].append(record)
    decisions, diagnostics, products = [], [], {}
    for record in non_snapshot:
        decisions.append(_decision(
            record, tier="non-snapshot", action="keep",
            reason="not an environmental product snapshot artifact"))
    for product in sorted(grouped):
        items = grouped[product]
        pstate = product_state(state, product)
        lkg = pstate.get("last_known_good") or {}
        pins = pins_for(state, product)
        blocked = []
        if strict_products and len(bundled_dirs(product)) > 1:
            blocked.append("bundled artifact: split uploads for independent "
                           "product retention")
        success = [r for r in items
                   if r["status"] == "success" and r["verified"]
                   and not r["expired"]]
        failed = [r for r in items
                  if r["status"] == "failed" and not r["expired"]]
        unknown = [r for r in items
                   if (r["status"] in ("unknown", "ignored")
                       or (r["status"] == "success" and not r["verified"]))
                   and not r["expired"]]
        if any(r["status"] == "success" and not r["verified"] for r in unknown):
            blocked.append("successful artifact lacks verification")
        for record in items:
            if record["expired"]:
                decisions.append(_decision(
                    record, tier="expired", action="keep",
                    reason="expired artifact: metadata only"))
        kept_success, kept_failed = [], []
        # ---- success ring
        if (lkg.get("artifact_id") and not any(
                r["artifact_id"] == str(lkg["artifact_id"]) for r in success)):
            blocked.append("last-known-good artifact missing from inventory")
        if blocked:
            kept_success = success
            for record in success:
                diagnostics.append(_diagnostic(record, "; ".join(blocked)))
        elif not lkg.get("artifact_id"):
            kept_success = success
            blocked.append("last-known-good not recorded")
            for record in success:
                diagnostics.append(_diagnostic(
                    record, "last-known-good not recorded; success pruning disabled"))
        else:
            ranked = _newest(success)
            lkg_record = next(
                (r for r in ranked
                 if r["artifact_id"] == str(lkg.get("artifact_id"))), None)
            if lkg_record is None:
                kept_success = success
                blocked.append("last-known-good artifact missing from inventory")
                for record in success:
                    diagnostics.append(_diagnostic(
                        record, "last-known-good missing; success pruning disabled"))
            else:
                # LKG is always inside the 10, never an 11th entry.
                ring = [lkg_record]
                for record in ranked:
                    if len(ring) >= max(1, success_limit):
                        break
                    if record["artifact_id"] not in {
                            r["artifact_id"] for r in ring}:
                        ring.append(record)
                kept_success = ring
                keep_ids = {r["artifact_id"] for r in ring}
                for record in ranked:
                    if record["artifact_id"] in keep_ids:
                        continue
                    if record["pinned"]:
                        diagnostics.append(_diagnostic(
                            record, "pinned snapshot outside the 10-item "
                                    "ceiling; operator must unpin"))
                        blocked.append(
                            "pinned snapshot outside success ceiling")
                        decisions.append(_decision(
                            record, tier="success-overflow",
                            action="blocked",
                            reason="pin cannot increase the 10-item ceiling; "
                                   "operator must unpin"))
                    else:
                        decisions.append(_decision(
                            record, tier="success", action="delete",
                            reason="older than LKG plus newest 9 successful "
                                   "verified snapshots"))
        # ---- failed ring
        # A failed job can upload the previous good raster unchanged.  Such
        # an artifact is a duplicate, not a newly generated failed snapshot.
        seen_digests = {r["digest"] for r in success if r["digest"]}
        duplicate_ids = {}
        for record in _newest(failed):
            digest = record["digest"]
            if digest and digest in seen_digests:
                duplicate_ids[record["artifact_id"]] = (
                    "duplicate of previously successful content")
            elif digest:
                seen_digests.add(digest)
        for record in failed:
            reason = duplicate_ids.get(record["artifact_id"])
            if not reason:
                continue
            diagnostics.append(_diagnostic(record, reason))
            if record["pinned"]:
                decisions.append(_decision(
                    record, tier="duplicate", action="keep",
                    reason=reason + " (pinned)"))
            else:
                decisions.append(_decision(
                    record, tier="duplicate", action="delete",
                    reason=reason + "; lightweight diagnostic kept",
                    diagnostic=True))
        failed = [r for r in failed
                  if r["artifact_id"] not in duplicate_ids]
        materiality_unknown = [r for r in failed
                               if r["materiality"].get("qualifies") is None]
        qualifying = [r for r in failed
                      if r["materiality"].get("qualifies") is True]
        minor = [r for r in failed
                 if r["materiality"].get("qualifies") is False]
        if materiality_unknown:
            blocked.append("materiality unavailable: failed pruning disabled")
            kept_failed = failed
            for record in failed:
                diagnostics.append(_diagnostic(
                    record, "materiality unavailable; failed snapshot retained"))
        else:
            pinned = [r for r in qualifying if r["pinned"]]
            if len(pinned) >= failed_limit:
                ordered_pins = _newest(pinned)
                kept_failed = ordered_pins[:failed_limit]
                overflow_pins = ordered_pins[failed_limit:]
                if overflow_pins:
                    blocked.append("pinned failed snapshots exceed ceiling")
                for record in overflow_pins:
                    diagnostics.append(_diagnostic(
                        record, "pinned failed snapshot outside the 10-item "
                                "ceiling; physically retained, operator must unpin"))
                    decisions.append(_decision(
                        record, tier="failed-overflow", action="blocked",
                        reason="pin cannot increase the 10-item ceiling; "
                               "artifact is physically retained until unpinned"))
                for record in qualifying:
                    if record in overflow_pins:
                        continue
                    if record not in kept_failed:
                        diagnostics.append(_diagnostic(
                            record, "all 10 failed slots pinned; lightweight record only"))
                        if not record["pinned"]:
                            decisions.append(_decision(
                                record, tier="failed-overflow", action="delete",
                                reason="all 10 failed slots pinned; lightweight diagnostic kept",
                                diagnostic=True))
            else:
                ranked = _newest([r for r in qualifying if not r["pinned"]])
                slots = failed_limit - len(pinned)
                kept_failed = pinned + ranked[:slots]
                keep_ids = {r["artifact_id"] for r in kept_failed}
                for record in qualifying:
                    if record["artifact_id"] not in keep_ids:
                        decisions.append(_decision(
                            record, tier="failed", action="delete",
                            reason="older than newest 10 failed snapshots"))
        for record in minor:
            diagnostics.append(_diagnostic(record, "minor failure"))
            if record["pinned"]:
                decisions.append(_decision(
                    record, tier="minor", action="keep",
                    reason="pinned minor failure retained"))
            else:
                decisions.append(_decision(
                    record, tier="minor", action="delete",
                    reason="minor failure: lightweight diagnostic kept",
                    diagnostic=True))
        for record in unknown:
            diagnostics.append(_diagnostic(
                record, "workflow-run conclusion unknown; retained"))
            decisions.append(_decision(
                record, tier="unknown", action="keep",
                reason="workflow-run conclusion unknown; retained"))
        for record in items:
            expires = parse_time(record.get("expires"))
            if (record["pinned"] and expires is not None
                    and (expires - now).total_seconds() <=
                    PIN_EXPIRY_WARNING_DAYS * 86400):
                diagnostics.append(_diagnostic(
                    record, "pin expires with the 90-day artifact limit"))
        for record in kept_success:
            decisions.append(_decision(
                record, tier="success", action="keep",
                reason="within newest 10 successful verified snapshots"))
        for record in kept_failed:
            decisions.append(_decision(
                record, tier="failed", action="keep",
                reason="within 10 failed snapshots or pinned"))
        products[product] = {
            "success_kept": len(kept_success),
            "failed_kept": len(kept_failed),
            "pinned": len([r for r in items if r["pinned"]]),
            "blocked": blocked,
            "last_known_good": lkg or None,
        }
    diagnostics = compact_diagnostics(diagnostics)
    # One decision per artifact: a delete decision wins over a duplicate keep.
    unique = {}
    for decision in decisions:
        old = unique.get(decision["artifact_id"])
        if old is None or (old["action"] == "keep"
                           and decision["action"] == "delete"):
            unique[decision["artifact_id"]] = decision
    decisions = list(unique.values())
    summary = {
        "total_artifacts": len(records),
        "keep": sum(1 for d in decisions if d["action"] == "keep"),
        "delete": sum(1 for d in decisions if d["action"] == "delete"),
        "delete_bytes": sum(d["size"] for d in decisions
                            if d["action"] == "delete"),
        "diagnostics": len(diagnostics),
        "blocked_products": sorted(
            p for p, info in products.items() if info["blocked"]),
        "blocked_reasons": {p: info["blocked"] for p, info in products.items()
                            if info["blocked"]},
        "physical_overflow": {
            "count": sum(1 for d in decisions if d["action"] == "blocked"),
            "bytes": sum(d["size"] for d in decisions
                         if d["action"] == "blocked"),
            "note": "artifacts blocked by unknown dependency or active "
                    "publication; retained until safely classifiable",
        },
        "products": products,
    }
    return {"decisions": decisions, "diagnostics": diagnostics,
            "summary": summary}


def propose_state(state: dict, result: dict, *, now: dt.datetime | None = None) -> dict:
    now = now or now_utc()
    proposed = json.loads(json.dumps(state or {}))
    bucket = proposed.setdefault(STATE_KEY, {"schema": 1, "products": {}})
    products = bucket.setdefault("products", {})
    grouped = defaultdict(list)
    for decision in result["decisions"]:
        grouped[decision["product"]].append(decision)
    for product, decisions in grouped.items():
        if product not in result["summary"]["products"]:
            continue
        entry = products.setdefault(product, {})
        entry["success_ring"] = [
            d["artifact_id"] for d in decisions
            if d["tier"] == "success" and d["action"] == "keep"]
        entry["failed_ring"] = [
            d["artifact_id"] for d in decisions
            if d["tier"] == "failed" and d["action"] == "keep"]
        entry["pins"] = dict(entry.get("pins") or {})
        entry["last_known_good"] = entry.get("last_known_good")
        entry["blocked"] = result["summary"]["products"][product]["blocked"]
    bucket["updated_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    return proposed


# ---------------------------------------------------------------- pruning
def deletions(result: dict) -> list[dict]:
    """Only explicit delete decisions; never keep/blocked/pinned overflow."""
    return [d for d in result["decisions"] if d["action"] == "delete"]


def apply_deletions(result: dict, delete_fn=None, *, confirm=False,
                    audit_sink=None) -> dict:
    """Apply only planned deletions. Dry-run unless confirm=True."""
    planned = deletions(result)
    summary = {"planned": len(planned), "deleted": 0, "failed": 0,
               "planned_bytes": sum(d["size"] for d in planned),
               "deleted_bytes": 0, "confirmed": bool(confirm),
               "results": []}
    if not confirm:
        for decision in planned:
            summary["results"].append({"artifact_id": decision["artifact_id"],
                                       "status": "dry-run"})
        return summary
    if delete_fn is None:
        raise ValueError("delete_fn required when confirm=True")
    for decision in planned:
        entry = {"artifact_id": decision["artifact_id"],
                 "product": decision["product"], "tier": decision["tier"],
                 "size": decision["size"]}
        try:
            status = delete_fn(decision["artifact_id"])
            entry["status"] = str(status)
            summary["deleted"] += 1
            summary["deleted_bytes"] += decision["size"]
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                entry["status"] = "already-absent"
                summary["deleted"] += 1
            else:
                entry["status"] = f"http-{exc.code}"
                summary["failed"] += 1
        except Exception as exc:  # noqa: BLE001
            entry["status"] = f"failed: {type(exc).__name__}"
            entry["error"] = str(exc)[:200]
            summary["failed"] += 1
        summary["results"].append(entry)
        if audit_sink is not None:
            audit_sink(entry)
    return summary


def delete_artifact_api(api_url, repo, token, artifact_id, timeout=30):
    url = (f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts/"
           f"{artifact_id}")
    request = urllib.request.Request(url, method="DELETE", headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "great-lakes-live-environment retention/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status


# ---------------------------------------------------------------- pinning
def _entry(state: dict, product: str) -> dict:
    bucket = state.setdefault(STATE_KEY, {"schema": 1, "products": {}})
    return bucket.setdefault("products", {}).setdefault(product, {})


def pin(state: dict, *, product: str, artifact_id: str, digest: str,
        reason: str, operator: str, now: dt.datetime | None = None,
        allow_full_snapshot: bool = False) -> dict:
    if not reason or not operator:
        raise ValueError("pin requires a reason and operator")
    if not allow_full_snapshot:
        raise ValueError(
            "zero-retention policy forbids pinning full snapshots in Actions; "
            "store protected recovery assets outside Actions")
    entry = _entry(state, product)
    pins = entry.setdefault("pins", {})
    pins[str(artifact_id)] = {
        "digest": digest, "reason": reason, "operator": operator,
        "pinned_utc": (now or now_utc()).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return state


def unpin(state: dict, *, product: str, artifact_id: str) -> dict:
    entry = _entry(state, product)
    pins = entry.setdefault("pins", {})
    pins.pop(str(artifact_id), None)
    return state


def set_last_known_good(state: dict, *, product: str, artifact_id: str,
                        digest: str, now: dt.datetime | None = None) -> dict:
    entry = _entry(state, product)
    entry["last_known_good"] = {
        "artifact_id": str(artifact_id), "digest": digest,
        "recorded_utc": (now or now_utc()).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return state


# ---------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--artifacts", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--runs", default=None,
                   help="JSON {run_id: conclusion}; absent => unknown/no pruning")
    p.add_argument("--jobs", default=None,
                   help="JSON {run_id: {job_name: conclusion}} for job-level status")
    p.add_argument("--metrics", default=None,
                   help="JSON {artifact_id: materiality metrics}; absent => no pruning")
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--diagnostics", required=True)
    p.add_argument("--state-out", required=True)
    p.add_argument("--strict-products", action="store_true")
    q = sub.add_parser("measure")
    q.add_argument("--expected", required=True)
    q.add_argument("--candidate", required=True)
    q.add_argument("--out", required=True)
    q = sub.add_parser("runs-cache")
    q.add_argument("--repo", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--api-url", default=os.environ.get(
        "GITHUB_API_URL", "https://api.github.com"))
    q.add_argument("--token-env", default="GITHUB_TOKEN")
    q.add_argument("--max-pages", type=int, default=300)
    q = sub.add_parser("prune")
    q.add_argument("--artifacts", required=True)
    q.add_argument("--state", required=True)
    q.add_argument("--runs", default=None)
    q.add_argument("--jobs", default=None)
    q.add_argument("--metrics", default=None)
    q.add_argument("--audit", required=True)
    q.add_argument("--api-url", default=os.environ.get(
        "GITHUB_API_URL", "https://api.github.com"))
    q.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    q.add_argument("--token-env", default="GITHUB_TOKEN")
    q.add_argument("--strict-products", action="store_true")
    q.add_argument("--confirm-delete", action="store_true")
    for name in ("pin", "unpin", "set-known-good"):
        q = sub.add_parser(name)
        q.add_argument("--state", required=True)
        q.add_argument("--product", required=True)
        q.add_argument("--artifact-id", required=True)
        q.add_argument("--digest", default="")
        q.add_argument("--reason", default="")
        q.add_argument("--operator", default="")
    args = parser.parse_args(argv)
    if args.command == "measure":
        metrics = coverage_metrics(args.expected, args.candidate)
        Path(args.out).write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: metrics.get(k) for k in (
            "baseline_available", "coverage_lost_pct", "major_region_defined",
            "critical_product_defined")}, indent=1))
        return 0
    if args.command == "runs-cache":
        token = os.environ.get(args.token_env, "")
        if not token:
            print(f"FAIL: {args.token_env} is not set", file=sys.stderr)
            return 2
        cache = collect_runs(
            lambda page: fetch_runs_page(args.api_url, args.repo, token, page),
            max_pages=args.max_pages, return_meta=True)
        Path(args.out).write_text(json.dumps(cache, indent=1, sort_keys=True) + "\n")
        print(f"runs cached: {len(cache['runs'])}; complete={cache['complete']} "
              f"pages={cache['pages']} -> {args.out}")
        if not cache["complete"]:
            print("FAIL: max-pages reached before workflow-run history was exhausted",
                  file=sys.stderr)
            return 1
        return 0
    if args.command == "prune":
        state = deployment_state.load(args.state)
        rows = load_artifacts(args.artifacts)
        runs = load_json(args.runs)
        jobs = load_json(args.jobs)
        metrics = load_json(args.metrics)
        now = now_utc()
        records = [build_record(row, runs=runs, jobs=jobs, metrics=metrics,
                                state=state, now=now) for row in rows]
        result = plan(records, state, now=now,
                      strict_products=args.strict_products)
        delete_fn = None
        if args.confirm_delete:
            token = os.environ.get(args.token_env, "")
            if not args.repo or not token:
                print("FAIL: --repo and token are required for deletion",
                      file=sys.stderr)
                return 2
            delete_fn = lambda artifact_id: delete_artifact_api(  # noqa: E731
                args.api_url, args.repo, token, artifact_id)
        audit_path = Path(args.audit)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a") as audit:
            def sink(entry):
                audit.write(json.dumps(entry) + "\n")
                audit.flush()
            summary = apply_deletions(result, delete_fn,
                                      confirm=args.confirm_delete,
                                      audit_sink=sink)
        print(json.dumps({k: summary[k] for k in (
            "confirmed", "planned", "deleted", "failed", "planned_bytes",
            "deleted_bytes")}, indent=1))
        return 0 if summary["failed"] == 0 else 1
    if args.command == "plan":
        state = deployment_state.load(args.state)
        rows = load_artifacts(args.artifacts)
        runs = load_json(args.runs)
        jobs = load_json(args.jobs)
        metrics = load_json(args.metrics)
        now = now_utc()
        records = [build_record(row, runs=runs, jobs=jobs, metrics=metrics,
                                state=state, now=now) for row in rows]
        result = plan(records, state, now=now,
                      strict_products=args.strict_products)
        Path(args.out).write_text("".join(
            json.dumps(d) + "\n" for d in result["decisions"]))
        Path(args.summary).write_text(
            json.dumps(result["summary"], indent=1, sort_keys=True) + "\n")
        Path(args.diagnostics).write_text("".join(
            json.dumps(d) + "\n" for d in result["diagnostics"]))
        Path(args.state_out).write_text(json.dumps(
            propose_state(state, result, now=now), indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: result["summary"][k] for k in (
            "total_artifacts", "keep", "delete", "delete_bytes",
            "diagnostics", "blocked_products")}, indent=1))
        return 0
    state = deployment_state.load(args.state)
    if args.command == "pin":
        pin(state, product=args.product, artifact_id=args.artifact_id,
            digest=args.digest, reason=args.reason, operator=args.operator)
    elif args.command == "unpin":
        unpin(state, product=args.product, artifact_id=args.artifact_id)
    else:
        set_last_known_good(state, product=args.product,
                            artifact_id=args.artifact_id, digest=args.digest)
    deployment_state.write_atomic(args.state, state)
    print(f"{args.command}: state updated locally at {args.state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
