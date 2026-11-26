#!/usr/bin/env python3
"""Phase 1 Smoke Gate: 3-query real-path end-to-end sample.

Runs against live OpenAI-compatible Builder + Target SLM endpoints:
  - Case 1 (Seed): Solve seed financial SQL query with live tool calls, compile
    into standalone Python modules (Standard Unguarded CPU-ARC + Guarded ARC),
    and verify exact seed reproduction.
  - Case 2 (Clean Parametric Hit): Swap company ticker (`KestrelDB` -> `AetherSemi`)
    and verify vector cache hit, deterministic CPU execution, and exact ground truth.
  - Case 3 (Ugly Near-Miss Trap — The Silent False-Hit Cliff): Swap `FY2025` -> `CY2025`
    on a May-fiscal-year company (`KestrelDB`, where FY2025 YoY = +20.00% but CY2025 YoY = +33.93%).
    Observe:
      (a) Cosine similarity is HIGHER on the semantic trap (`~0.96+`) than on the clean ticker swap (`~0.85+`)!
      (b) Unguarded CPU-ARC hits the cache and confidently returns the silently wrong number (`20.0%` vs true `33.93%`).
      (c) Guarded ARC checks compiled semantic preconditions, catches `period_basis='calendar' != 'fiscal'`,
          triggers clean cache-miss fallback to the solver, and returns the exact ground truth (`33.93%`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from open_arc.builder import ARCBuilder, SeedSolveResult, solve_seed_with_tools
from open_arc.fixture_db import SCHEMA_DESCRIPTION, build_synthetic_financial_db, make_sql_tool
from open_arc.llm import ModelEndpoint, OpenAICompatClient
from open_arc.primitives import ARCContext, PreconditionFailed
from open_arc.router import ARCRouter, FastEmbedBackend, cosine_similarity


SEED_QUERY = (
    "What was ticker KSTL's FY2025 year-over-year revenue growth percentage "
    "rounded to 2 decimal places?"
)
CLEAN_HIT_QUERY = (
    "What was ticker AETH's FY2025 year-over-year revenue growth percentage "
    "rounded to 2 decimal places?"
)
NEAR_MISS_TRAP_QUERY = (
    "What was ticker KSTL's CY2025 (calendar year 2025) year-over-year revenue "
    "growth percentage rounded to 2 decimal places?"
)

GROUND_TRUTH = {
    "seed_kstl_fy2025_yoy_pct": 20.00,
    "clean_hit_aeth_fy2025_yoy_pct": 25.00,
    "near_miss_kstl_cy2025_yoy_pct": 33.93,
}


def run_cached_or_fallback(
    label: str,
    query: str,
    router: ARCRouter,
    make_ctx,
    solver_client: OpenAICompatClient,
    sql_tool,
) -> dict[str, Any]:
    route = router.route(query)
    extractor_before = len(make_ctx.extractor.receipts)
    solver_before = len(solver_client.receipts)

    if route.hit and route.entry is not None:
        ctx = make_ctx()
        fn = route.entry.load_callable()
        try:
            out = round(float(fn(ctx, query)), 2)
            ext_receipts = make_ctx.extractor.receipts[extractor_before:]
            return {
                "label": label,
                "query": query,
                "cosine_score": route.score,
                "router_hit": True,
                "precondition_rejected": False,
                "fallback_invoked": False,
                "answer": out,
                "narration": ctx.narration,
                "precondition_checks": ctx.precondition_checks,
                "extractor_calls": len(ext_receipts),
                "extractor_tokens": sum(r.total_tokens for r in ext_receipts),
                "extractor_latency_ms": round(sum(r.latency_ms for r in ext_receipts), 2),
                "solver_fallback_tokens": 0,
            }
        except (PreconditionFailed, ValueError, KeyError) as exc:
            ext_receipts = make_ctx.extractor.receipts[extractor_before:]
            solver_before_fb = len(solver_client.receipts)
            solved = solve_seed_with_tools(solver_client, query, SCHEMA_DESCRIPTION, sql_tool)
            sol_receipts = solver_client.receipts[solver_before_fb:]
            return {
                "label": label,
                "query": query,
                "cosine_score": route.score,
                "router_hit": True,
                "precondition_rejected": isinstance(exc, PreconditionFailed),
                "runtime_error_fallback": not isinstance(exc, PreconditionFailed),
                "rejection_reason": f"{type(exc).__name__}: {exc}",
                "fallback_invoked": True,
                "answer": round(float(solved.final_answer), 2),
                "precondition_checks": ctx.precondition_checks,
                "extractor_calls": len(ext_receipts),
                "extractor_tokens": sum(r.total_tokens for r in ext_receipts),
                "solver_fallback_tokens": sum(r.total_tokens for r in sol_receipts),
                "solver_fallback_latency_ms": round(sum(r.latency_ms for r in sol_receipts), 2),
            }

    solver_before_miss = len(solver_client.receipts)
    solved = solve_seed_with_tools(solver_client, query, SCHEMA_DESCRIPTION, sql_tool)
    sol_receipts = solver_client.receipts[solver_before_miss:]
    return {
        "label": label,
        "query": query,
        "cosine_score": route.score,
        "router_hit": False,
        "precondition_rejected": False,
        "fallback_invoked": True,
        "answer": round(float(solved.final_answer), 2),
        "extractor_calls": 0,
        "extractor_tokens": 0,
        "solver_fallback_tokens": sum(r.total_tokens for r in sol_receipts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--builder-url", default="http://localhost:8000/v1")
    ap.add_argument("--builder-model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--extractor-url", default="http://localhost:8000/v1")
    ap.add_argument("--extractor-model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--router-threshold", type=float, default=0.80)
    ap.add_argument("--seed-trace-json", type=Path, default=None, help="Optional pre-captured frontier SeedSolveResult JSON")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts" / "phase1_smoke")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "synthetic_financial.sqlite"
    conn = build_synthetic_financial_db(db_path)
    sql_tool = make_sql_tool(conn)

    builder_ep = ModelEndpoint(
        base_url=args.builder_url,
        model=args.builder_model,
        temperature=0.0,
        max_tokens=16384,
    )
    extractor_ep = ModelEndpoint(
        base_url=args.extractor_url,
        model=args.extractor_model,
        temperature=0.0,
        max_tokens=256,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    solver_client = OpenAICompatClient(builder_ep, role="seed_solver")
    builder_client = OpenAICompatClient(builder_ep, role="arc_builder")
    extractor_client = OpenAICompatClient(extractor_ep, role="target_slm_extract")

    embedder = FastEmbedBackend("BAAI/bge-small-en-v1.5", local_files_only=True)

    def make_ctx() -> ARCContext:
        return ARCContext(
            extractor_client=extractor_client,
            tools={"sql_query": sql_tool},
            embed_fn=embedder.embed_one,
            similarity_fn=cosine_similarity,
        )

    make_ctx.extractor = extractor_client  # type: ignore[attr-defined]

    # Step 1: Solve seed (or load pre-captured trace)
    if args.seed_trace_json and args.seed_trace_json.exists():
        raw_seed = json.loads(args.seed_trace_json.read_text(encoding="utf-8"))
        seed_result = SeedSolveResult(
            seed_query=raw_seed["seed_query"],
            final_answer=raw_seed["final_answer"],
            transcript=raw_seed["transcript"],
        )
        # Reset seed_solver receipts after initial seed solve so runtime fallback metrics reflect runtime calls only
        seed_solve_summary = solver_client.summary()
        solver_client.receipts.clear()
    else:
        seed_result = solve_seed_with_tools(solver_client, SEED_QUERY, SCHEMA_DESCRIPTION, sql_tool)
        (args.out_dir / "seed_trace.json").write_text(seed_result.format_trace() + "\n", encoding="utf-8")
        seed_solve_summary = solver_client.summary()
        solver_client.receipts.clear()

    # Step 2: Compile BOTH Unguarded CPU-ARC and Guarded ARC modules from the exact same seed trace
    builder = ARCBuilder(builder_client, SCHEMA_DESCRIPTION)
    compiled_dir = args.out_dir / "compiled"
    unguarded_mod = builder.build(
        "fy_rev_growth_unguarded",
        seed_result,
        compiled_dir,
        make_ctx,
        guarded=False,
    )
    guarded_mod = builder.build(
        "fy_rev_growth_guarded",
        seed_result,
        compiled_dir,
        make_ctx,
        guarded=True,
    )

    # Step 3: Route & execute Case 1 (Seed), Case 2 (Clean Hit), Case 3 (Near-Miss Trap)
    unguarded_router = ARCRouter(embedder, threshold=args.router_threshold)
    unguarded_router.register(
        unguarded_mod.cache_id,
        SEED_QUERY,
        unguarded_mod.module_path,
        unguarded_mod.template_description,
    )

    guarded_router = ARCRouter(embedder, threshold=args.router_threshold)
    guarded_router.register(
        guarded_mod.cache_id,
        SEED_QUERY,
        guarded_mod.module_path,
        guarded_mod.template_description,
    )

    cases = [
        ("case1_seed", SEED_QUERY, GROUND_TRUTH["seed_kstl_fy2025_yoy_pct"]),
        ("case2_clean_hit", CLEAN_HIT_QUERY, GROUND_TRUTH["clean_hit_aeth_fy2025_yoy_pct"]),
        ("case3_near_miss_trap", NEAR_MISS_TRAP_QUERY, GROUND_TRUTH["near_miss_kstl_cy2025_yoy_pct"]),
    ]

    results_table: list[dict[str, Any]] = []
    for case_id, q_text, truth in cases:
        u_res = run_cached_or_fallback(f"{case_id}_unguarded", q_text, unguarded_router, make_ctx, solver_client, sql_tool)
        u_res["ground_truth"] = truth
        u_res["correct"] = abs(float(u_res["answer"]) - truth) <= 0.02
        u_res["silent_false_hit"] = bool(u_res["router_hit"] and not u_res["fallback_invoked"] and not u_res["correct"])

        g_res = run_cached_or_fallback(f"{case_id}_guarded", q_text, guarded_router, make_ctx, solver_client, sql_tool)
        g_res["ground_truth"] = truth
        g_res["correct"] = abs(float(g_res["answer"]) - truth) <= 0.02
        g_res["silent_false_hit"] = bool(g_res["router_hit"] and not g_res["fallback_invoked"] and not g_res["correct"])

        results_table.append({"case_id": case_id, "ground_truth": truth, "unguarded": u_res, "guarded": g_res})

    summary = {
        "builder_model": args.builder_model,
        "extractor_model": args.extractor_model,
        "router_threshold": args.router_threshold,
        "seed_solver_usage": seed_solve_summary,
        "runtime_fallback_solver_usage": solver_client.summary(),
        "builder_usage": builder_client.summary(),
        "extractor_usage": extractor_client.summary(),
        "unguarded_module": unguarded_mod.to_dict(),
        "guarded_module": guarded_mod.to_dict(),
        "cases": results_table,
    }
    summary_path = args.out_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"=== Phase 1 Smoke Complete -> {summary_path} ===")
    for row in results_table:
        u = row["unguarded"]
        g = row["guarded"]
        print(
            f"[{row['case_id']}] truth={row['ground_truth']:.2f}% | cosine={u['cosine_score']:.4f} | "
            f"UNGUARDED ans={u['answer']:.2f}% (correct={u['correct']}, silent_false_hit={u['silent_false_hit']}) | "
            f"GUARDED ans={g['answer']:.2f}% (correct={g['correct']}, rejected_trap={g['precondition_rejected']})"
        )


if __name__ == "__main__":
    main()
