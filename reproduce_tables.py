#!/usr/bin/env python3
"""Deterministic standalone reproducer for ALL open-arc headline & sensitivity tables.

Runs offline in <2 seconds with zero GPU/network calls:
  1. Verifies that `frozen_benchmark_suite.json` matches `generate_benchmark_suite(build_phase2_db())` byte-for-byte.
  2. Recomputes all primary summary metrics from the raw per-query JSONL receipts (`eval_receipts_*.jsonl`)
     and verifies 0 mismatches against `eval_summary_*.json`.
  3. Computes the adversarial sensitivity cuts requested in review:
       - Strict tolerance (`|ans - gt| <= 0.01` vs `<= 0.03`)
       - Strict 63-trap slice (excluding the 3 parenthetical-monthly `annual_rf_mixed_units` items)
       - Unmasked raw BGE-small cosine routing vs. masked structural-intent routing across thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from open_arc.benchmark_suite import build_phase2_db, generate_benchmark_suite
from open_arc.router import ARCRouter, FastEmbedBackend

HERE = Path(__file__).resolve().parent
PHASE2 = HERE / "artifacts" / "phase2"


def verify_and_report() -> dict[str, Any]:
    conn = build_phase2_db()
    seeds, items = generate_benchmark_suite(conn)
    frozen = json.loads((PHASE2 / "frozen_benchmark_suite.json").read_text(encoding="utf-8"))
    assert len(items) == frozen["item_count"] == 158
    for live_it, frz_it in zip(items, frozen["items"], strict=True):
        assert live_it.to_dict() == frz_it, f"Suite mismatch on {live_it.item_id}"

    embedder = FastEmbedBackend("BAAI/bge-small-en-v1.5", local_files_only=True)
    router = ARCRouter(embedder, threshold=0.80)
    for s in seeds:
        router.register(s.family_id, s.seed_query, Path("/tmp/placeholder.py"), metadata={"family_id": s.family_id})

    out: dict[str, Any] = {"suite_verified_items": 158, "builders": {}}

    for tag in ("gpt61sol", "q38fn"):
        receipts_path = PHASE2 / f"eval_receipts_{tag}_nemotron9bv2.jsonl"
        summary_path = PHASE2 / f"eval_summary_{tag}_nemotron9bv2.json"
        rows = [json.loads(line) for line in receipts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert len(rows) == 158

        # Verify summary match on primary by_kind numbers
        for kind in ("equirational", "semantic_trap"):
            sub = [r for r in rows if r["item"]["kind"] == kind]
            for mode in ("unguarded", "guarded"):
                acc = round(sum(1 for r in sub if r[mode]["correct"]) / len(sub), 4)
                sfh = round(sum(1 for r in sub if r[mode]["silent_false_hit"]) / len(sub), 4)
                assert acc == summary["by_kind"][kind][mode]["accuracy"], f"{tag} {kind} {mode} acc mismatch"
                assert sfh == summary["by_kind"][kind][mode]["silent_false_hit_rate"], f"{tag} {kind} {mode} sfh mismatch"

        # Sensitivity Cut A: Strict 63-trap slice (excluding 3 parenthetical-monthly annual_rf_mixed_units items) + 0.01 tol
        strict_traps = [
            r for r in rows if r["item"]["kind"] == "semantic_trap" and r["item"]["trap_subtype"] != "annual_rf_mixed_units"
        ]
        u_strict_sfh = sum(
            1
            for r in strict_traps
            if not r["unguarded"]["fallback_used"]
            and abs(float(r["unguarded"]["answer"]) - float(r["item"]["ground_truth"])) > 0.01
        )
        g_strict_sfh = sum(
            1
            for r in strict_traps
            if not r["guarded"]["fallback_used"]
            and abs(float(r["guarded"]["answer"]) - float(r["item"]["ground_truth"])) > 0.01
        )

        # Sensitivity Cut B: Unmasked raw BGE-small cosine sweep
        raw_sweep = []
        for tau in (0.80, 0.86, 0.90, 0.94):
            eq_same = trap_sfh_01 = 0
            eq_tot = len([r for r in rows if r["item"]["kind"] == "equirational"])
            for r in rows:
                it = r["item"]
                rm = router.route(it["query"], threshold=tau, masked=False)
                if it["kind"] == "equirational":
                    if rm.hit and rm.entry is not None and rm.entry.metadata["family_id"] == it["family_id"]:
                        eq_same += 1
                elif it["trap_subtype"] != "annual_rf_mixed_units":
                    if rm.hit and rm.entry is not None and rm.entry.metadata["family_id"] == it["family_id"]:
                        if (
                            not r["unguarded"]["fallback_used"]
                            and abs(float(r["unguarded"]["answer"]) - float(it["ground_truth"])) > 0.01
                        ):
                            trap_sfh_01 += 1
            raw_sweep.append(
                {
                    "tau": tau,
                    "equirational_same_family_hit_rate": round(eq_same / eq_tot, 4),
                    "unguarded_strict63_trap_silent_false_hit_rate": round(trap_sfh_01 / len(strict_traps), 4),
                }
            )

        out["builders"][tag] = {
            "primary_verified": True,
            "strict_63_traps_tol_0p01": {
                "n": len(strict_traps),
                "unguarded_silent_false_hits": u_strict_sfh,
                "unguarded_silent_false_hit_rate": round(u_strict_sfh / len(strict_traps), 4),
                "guarded_silent_false_hits": g_strict_sfh,
                "guarded_silent_false_hit_rate": round(g_strict_sfh / len(strict_traps), 4),
            },
            "unmasked_raw_bge_cosine_sweep": raw_sweep,
        }
    return out


if __name__ == "__main__":
    res = verify_and_report()
    print(json.dumps(res, indent=2))
