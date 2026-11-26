#!/usr/bin/env python3
"""Compile all 6 Phase 2 seed families (Unguarded + Guarded) or run the full 158-query benchmark.

Supports two decoupled steps so any Builder endpoint (e.g., GPT-6.1 Sol or
Qwen3.8-Flash-Next) can compile seed caches cleanly, and any Target SLM endpoint
(e.g., NVIDIA Nemotron-Nano-9B-v2) can execute the frozen 158-query sweep:

  1. Compile 6 seed caches (12 modules: 6 unguarded + 6 guarded):
       python benchmark_phase2.py compile --builder-tag q38fn --builder-url http://localhost:8000/v1 --builder-model Qwen3.8-Flash-Next
  2. Evaluate the frozen 156-query benchmark across threshold sweeps + runtime execution:
       python benchmark_phase2.py eval --compiled-dir artifacts/phase2/compiled_q38fn --extractor-url http://localhost:8001/v1 --extractor-model <nemotron>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from open_arc.benchmark_suite import (
    BENCHMARK_SCHEMA_DESCRIPTION,
    BenchmarkItem,
    SeedSpec,
    build_phase2_db,
    generate_benchmark_suite,
)
from open_arc.builder import ARCBuilder, SeedSolveResult, solve_seed_with_tools
from open_arc.fixture_db import make_sql_tool
from open_arc.llm import ModelEndpoint, OpenAICompatClient
from open_arc.primitives import ARCContext, PreconditionFailed
from open_arc.router import ARCRouter, FastEmbedBackend, cosine_similarity


HERE = Path(__file__).resolve().parent


def solve_math_seed(solver_client: OpenAICompatClient, seed_query: str) -> SeedSolveResult:
    """Solve a pure-math Regime A seed problem without SQL tools."""
    sys_prompt = (
        "You are a quantitative financial analyst. Show your step-by-step algebraic derivation clearly, "
        'and end your response on the final line with strict JSON: {"answer": <number rounded to 2 decimal places>}.'
    )
    raw = solver_client.chat_text(sys_prompt, seed_query)
    from open_arc.llm import parse_json_object

    obj = parse_json_object(raw)
    ans = obj["answer"] if isinstance(obj, dict) and "answer" in obj else obj
    return SeedSolveResult(
        seed_query=seed_query,
        final_answer=round(float(ans), 2),
        transcript=[{"role": "assistant", "content": raw}],
    )


def export_frozen_suite(out_path: Path) -> dict[str, Any]:
    conn = build_phase2_db()
    seeds, items = generate_benchmark_suite(conn)
    payload = {
        "suite_version": "open-arc-phase2-v1",
        "seed_count": len(seeds),
        "item_count": len(items),
        "counts_by_regime_and_kind": dict(Counter(f"{it.regime}:{it.kind}" for it in items)),
        "counts_by_trap_subtype": dict(Counter(it.trap_subtype for it in items)),
        "seeds": [
            {
                "family_id": s.family_id,
                "regime": s.regime,
                "uses_sql": s.uses_sql,
                "seed_query": s.seed_query,
                "ground_truth": s.ground_truth,
                "description": s.description,
            }
            for s in seeds
        ],
        "items": [it.to_dict() for it in items],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return payload


def cmd_compile(args: argparse.Namespace) -> None:
    conn = build_phase2_db()
    sql_tool = make_sql_tool(conn)
    seeds, _ = generate_benchmark_suite(conn)

    out_dir = Path(args.out_dir) / f"compiled_{args.builder_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    builder_ep = ModelEndpoint(
        base_url=args.builder_url,
        model=args.builder_model,
        api_key=args.builder_api_key,
        temperature=0.0,
        max_tokens=16384,
    )
    extractor_ep = ModelEndpoint(
        base_url=args.extractor_url,
        model=args.extractor_model,
        api_key=args.extractor_api_key,
        temperature=0.0,
        max_tokens=256,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}} if args.extractor_disable_thinking else {},
    )

    solver_client = OpenAICompatClient(builder_ep, role="seed_solver")
    builder_client = OpenAICompatClient(builder_ep, role="arc_builder")
    extractor_client = OpenAICompatClient(extractor_ep, role="verify_extractor")
    embedder = FastEmbedBackend("BAAI/bge-small-en-v1.5", local_files_only=True)

    def make_ctx() -> ARCContext:
        return ARCContext(
            extractor_client=extractor_client,
            tools={"sql_query": sql_tool},
            embed_fn=embedder.embed_one,
            similarity_fn=cosine_similarity,
        )

    manifest: dict[str, Any] = {
        "builder_tag": args.builder_tag,
        "builder_model": args.builder_model,
        "verify_extractor_model": args.extractor_model,
        "families": {},
    }
    manifest_path = out_dir / "compile_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for seed_spec in seeds:
        u_file = out_dir / f"{seed_spec.family_id}_unguarded.py"
        g_file = out_dir / f"{seed_spec.family_id}_guarded.py"
        if seed_spec.family_id in manifest.get("families", {}) and u_file.exists() and g_file.exists():
            print(f"[{args.builder_tag}] Skipping already-compiled family={seed_spec.family_id}", flush=True)
            continue
        print(f"[{args.builder_tag}] Solving & compiling family={seed_spec.family_id} (gt={seed_spec.ground_truth})...", flush=True)
        if seed_spec.uses_sql:
            solved = solve_seed_with_tools(solver_client, seed_spec.seed_query, BENCHMARK_SCHEMA_DESCRIPTION, sql_tool)
        else:
            solved = solve_math_seed(solver_client, seed_spec.seed_query)

        if abs(float(solved.final_answer) - seed_spec.ground_truth) > 0.03:
            raise AssertionError(
                f"Seed solver got {solved.final_answer} != ground_truth {seed_spec.ground_truth} on {seed_spec.family_id}"
            )

        schema_doc = BENCHMARK_SCHEMA_DESCRIPTION if seed_spec.uses_sql else "Pure financial math problem (no SQL tables required; compute in Python using `math`)."
        builder = ARCBuilder(builder_client, schema_doc)

        u_mod = builder.build(f"{seed_spec.family_id}_unguarded", solved, out_dir, make_ctx, guarded=False, tolerance=0.03)
        g_mod = builder.build(f"{seed_spec.family_id}_guarded", solved, out_dir, make_ctx, guarded=True, tolerance=0.03)

        manifest["families"][seed_spec.family_id] = {
            "seed_query": seed_spec.seed_query,
            "ground_truth": seed_spec.ground_truth,
            "seed_trace": json.loads(solved.format_trace()),
            "unguarded": u_mod.to_dict(),
            "guarded": g_mod.to_dict(),
        }
        manifest["seed_solver_usage"] = solver_client.summary()
        manifest["builder_usage"] = builder_client.summary()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Compiled all {len(seeds)} families (12 modules) -> {manifest_path}")


def _build_routers(compiled_dir: Path, embedder: FastEmbedBackend, threshold: float) -> tuple[ARCRouter, ARCRouter, dict[str, Any]]:
    manifest = json.loads((compiled_dir / "compile_manifest.json").read_text(encoding="utf-8"))
    u_router = ARCRouter(embedder, threshold=threshold)
    g_router = ARCRouter(embedder, threshold=threshold)
    for fam_id, fam_data in manifest["families"].items():
        seed_q = fam_data["seed_query"]
        u_path = compiled_dir / f"{fam_id}_unguarded.py"
        g_path = compiled_dir / f"{fam_id}_guarded.py"
        u_router.register(f"{fam_id}_unguarded", seed_q, u_path, fam_data["unguarded"]["template_description"], metadata={"family_id": fam_id})
        g_router.register(f"{fam_id}_guarded", seed_q, g_path, fam_data["guarded"]["template_description"], metadata={"family_id": fam_id})
    return u_router, g_router, manifest


def cmd_eval(args: argparse.Namespace) -> None:
    conn = build_phase2_db()
    sql_tool = make_sql_tool(conn)
    seeds, items = generate_benchmark_suite(conn)
    seed_by_fam = {s.family_id: s for s in seeds}

    compiled_dir = Path(args.compiled_dir)
    embedder = FastEmbedBackend("BAAI/bge-small-en-v1.5", local_files_only=True)
    u_router, g_router, compile_manifest = _build_routers(compiled_dir, embedder, threshold=args.router_threshold)

    extra_body: dict[str, Any] = {}
    if args.extractor_extra_json:
        extra_body = json.loads(args.extractor_extra_json)
    elif args.extractor_disable_thinking:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    extractor_ep = ModelEndpoint(
        base_url=args.extractor_url,
        model=args.extractor_model,
        api_key=args.extractor_api_key,
        temperature=0.0,
        max_tokens=384,
        system_prefix=args.extractor_system_prefix,
        extra_body=extra_body,
    )
    fallback_ep = ModelEndpoint(
        base_url=args.fallback_url,
        model=args.fallback_model,
        api_key=args.fallback_api_key,
        temperature=0.0,
        max_tokens=8192,
    )

    extractor_client = OpenAICompatClient(extractor_ep, role="target_slm")
    fallback_client = OpenAICompatClient(fallback_ep, role="fallback_solver")

    # Cache fallback answers per item_id so unguarded misses & guarded fallbacks share deterministic solver cost
    fallback_cache: dict[str, dict[str, Any]] = {}

    def solve_fallback(item: BenchmarkItem) -> dict[str, Any]:
        if item.item_id in fallback_cache:
            return fallback_cache[item.item_id]
        before = len(fallback_client.receipts)
        if seed_by_fam[item.family_id].uses_sql:
            res = solve_seed_with_tools(fallback_client, item.query, BENCHMARK_SCHEMA_DESCRIPTION, sql_tool)
        else:
            res = solve_math_seed(fallback_client, item.query)
        recs = fallback_client.receipts[before:]
        out = {
            "answer": round(float(res.final_answer), 2),
            "tokens": sum(r.total_tokens for r in recs),
            "latency_ms": round(sum(r.latency_ms for r in recs), 2),
        }
        fallback_cache[item.item_id] = out
        return out

    def eval_mode(item: BenchmarkItem, router: ARCRouter, mode_name: str) -> dict[str, Any]:
        route = router.route(item.query)
        matched_fam = route.entry.metadata["family_id"] if route.entry is not None else None
        ext_before = len(extractor_client.receipts)

        if route.hit and route.entry is not None:
            ctx = ARCContext(
                extractor_client=extractor_client,
                tools={"sql_query": sql_tool},
                embed_fn=embedder.embed_one,
                similarity_fn=cosine_similarity,
            )
            fn = route.entry.load_callable()
            t0 = time.perf_counter()
            try:
                ans = round(float(fn(ctx, item.query)), 2)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ext_recs = extractor_client.receipts[ext_before:]
                correct = abs(ans - item.ground_truth) <= 0.03
                return {
                    "mode": mode_name,
                    "cosine_score": route.score,
                    "raw_cosine_score": route.score_seed,
                    "matched_family": matched_fam,
                    "router_hit": True,
                    "precondition_rejected": False,
                    "runtime_error": False,
                    "fallback_used": False,
                    "answer": ans,
                    "ground_truth": item.ground_truth,
                    "correct": correct,
                    "silent_false_hit": not correct,
                    "extractor_calls": len(ext_recs),
                    "extractor_tokens": sum(r.total_tokens for r in ext_recs),
                    "cache_wall_ms": wall_ms,
                    "fallback_tokens": 0,
                    "total_wall_ms": wall_ms,
                }
            except PreconditionFailed as exc:
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ext_recs = extractor_client.receipts[ext_before:]
                fb = solve_fallback(item)
                correct = abs(fb["answer"] - item.ground_truth) <= 0.03
                return {
                    "mode": mode_name,
                    "cosine_score": route.score,
                    "raw_cosine_score": route.score_seed,
                    "matched_family": matched_fam,
                    "router_hit": True,
                    "precondition_rejected": True,
                    "rejection_reason": str(exc),
                    "runtime_error": False,
                    "fallback_used": True,
                    "answer": fb["answer"],
                    "ground_truth": item.ground_truth,
                    "correct": correct,
                    "silent_false_hit": False,
                    "extractor_calls": len(ext_recs),
                    "extractor_tokens": sum(r.total_tokens for r in ext_recs),
                    "cache_wall_ms": wall_ms,
                    "fallback_tokens": fb["tokens"],
                    "total_wall_ms": round(wall_ms + fb["latency_ms"], 2),
                }
            except Exception as exc:
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ext_recs = extractor_client.receipts[ext_before:]
                fb = solve_fallback(item)
                correct = abs(fb["answer"] - item.ground_truth) <= 0.03
                return {
                    "mode": mode_name,
                    "cosine_score": route.score,
                    "raw_cosine_score": route.score_seed,
                    "matched_family": matched_fam,
                    "router_hit": True,
                    "precondition_rejected": False,
                    "rejection_reason": f"{type(exc).__name__}: {exc}",
                    "runtime_error": True,
                    "fallback_used": True,
                    "answer": fb["answer"],
                    "ground_truth": item.ground_truth,
                    "correct": correct,
                    "silent_false_hit": False,
                    "extractor_calls": len(ext_recs),
                    "extractor_tokens": sum(r.total_tokens for r in ext_recs),
                    "cache_wall_ms": wall_ms,
                    "fallback_tokens": fb["tokens"],
                    "total_wall_ms": round(wall_ms + fb["latency_ms"], 2),
                }

        fb = solve_fallback(item)
        correct = abs(fb["answer"] - item.ground_truth) <= 0.03
        return {
            "mode": mode_name,
            "cosine_score": route.score,
            "raw_cosine_score": route.score_seed,
            "matched_family": matched_fam,
            "router_hit": False,
            "precondition_rejected": False,
            "runtime_error": False,
            "fallback_used": True,
            "answer": fb["answer"],
            "ground_truth": item.ground_truth,
            "correct": correct,
            "silent_false_hit": False,
            "extractor_calls": 0,
            "extractor_tokens": 0,
            "cache_wall_ms": 0.0,
            "fallback_tokens": fb["tokens"],
            "total_wall_ms": fb["latency_ms"],
        }

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        u_out = eval_mode(item, u_router, "unguarded")
        g_out = eval_mode(item, g_router, "guarded")
        records.append({"item": item.to_dict(), "unguarded": u_out, "guarded": g_out})
        if idx % 20 == 0 or idx == len(items):
            print(f"Evaluated {idx}/{len(items)} benchmark queries...", flush=True)

    # Cosine-threshold sweep curve (0.70 -> 0.99): pure geometry vs empirical cache outcomes
    thresholds = [round(0.70 + 0.02 * k, 2) for k in range(15)] + [0.99]
    threshold_curve = []
    for tau in thresholds:
        eq_records = [r for r in records if r["item"]["kind"] == "equirational"]
        trap_records = [r for r in records if r["item"]["kind"] == "semantic_trap"]
        u_eq_hit = sum(1 for r in eq_records if r["unguarded"]["cosine_score"] >= tau)
        u_trap_false_hit = sum(
            1
            for r in trap_records
            if r["unguarded"]["cosine_score"] >= tau and r["unguarded"]["silent_false_hit"]
        )
        g_eq_exec_hit = sum(
            1
            for r in eq_records
            if r["guarded"]["cosine_score"] >= tau and not r["guarded"]["fallback_used"] and r["guarded"]["correct"]
        )
        g_trap_false_hit = sum(
            1
            for r in trap_records
            if r["guarded"]["cosine_score"] >= tau and r["guarded"]["silent_false_hit"]
        )
        threshold_curve.append(
            {
                "threshold": tau,
                "equirational_router_hit_rate": round(u_eq_hit / len(eq_records), 4),
                "unguarded_trap_silent_false_hit_rate": round(u_trap_false_hit / len(trap_records), 4),
                "guarded_equirational_clean_hit_rate": round(g_eq_exec_exec := g_eq_exec_hit / len(eq_records), 4),
                "guarded_trap_silent_false_hit_rate": round(g_trap_false_hit / len(trap_records), 4),
            }
        )

    def summarize_slice(sub: list[dict[str, Any]], key: str) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {}
        return {
            "n": n,
            "accuracy": round(sum(1 for r in sub if r[key]["correct"]) / n, 4),
            "silent_false_hit_rate": round(sum(1 for r in sub if r[key]["silent_false_hit"]) / n, 4),
            "router_hit_rate": round(sum(1 for r in sub if r[key]["router_hit"]) / n, 4),
            "clean_cache_served_rate": round(sum(1 for r in sub if r[key]["router_hit"] and not r[key]["fallback_used"]) / n, 4),
            "precondition_reject_rate": round(sum(1 for r in sub if r[key]["precondition_rejected"]) / n, 4),
            "mean_extractor_tokens": round(sum(r[key]["extractor_tokens"] for r in sub) / n, 1),
            "mean_fallback_tokens": round(sum(r[key]["fallback_tokens"] for r in sub) / n, 1),
            "mean_cache_wall_ms": round(sum(r[key]["cache_wall_ms"] for r in sub) / n, 1),
            "mean_total_wall_ms": round(sum(r[key]["total_wall_ms"] for r in sub) / n, 1),
        }

    report = {
        "builder_tag": compile_manifest["builder_tag"],
        "builder_model": compile_manifest["builder_model"],
        "extractor_model": args.extractor_model,
        "fallback_model": args.fallback_model,
        "router_threshold": args.router_threshold,
        "total_items": len(records),
        "overall": {
            "unguarded": summarize_slice(records, "unguarded"),
            "guarded": summarize_slice(records, "guarded"),
        },
        "by_kind": {
            kind: {
                "unguarded": summarize_slice([r for r in records if r["item"]["kind"] == kind], "unguarded"),
                "guarded": summarize_slice([r for r in records if r["item"]["kind"] == kind], "guarded"),
            }
            for kind in ("equirational", "semantic_trap")
        },
        "by_regime_and_kind": {
            f"{reg}:{kind}": {
                "unguarded": summarize_slice(
                    [r for r in records if r["item"]["regime"] == reg and r["item"]["kind"] == kind], "unguarded"
                ),
                "guarded": summarize_slice(
                    [r for r in records if r["item"]["regime"] == reg and r["item"]["kind"] == kind], "guarded"
                ),
            }
            for reg in ("A_math", "B_sql")
            for kind in ("equirational", "semantic_trap")
        },
        "threshold_sweep": threshold_curve,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"eval_receipts_{compile_manifest['builder_tag']}_{args.run_tag}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    summary_path = out_dir / f"eval_summary_{compile_manifest['builder_tag']}_{args.run_tag}.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path} and {jsonl_path}")
    print(json.dumps(report["by_kind"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-suite", help="Export frozen 156-query JSON benchmark suite")
    p_exp.add_argument("--out", type=Path, default=HERE / "artifacts" / "phase2" / "frozen_benchmark_suite.json")

    p_comp = sub.add_parser("compile", help="Solve and compile all 6 seed families (12 modules)")
    p_comp.add_argument("--builder-tag", required=True)
    p_comp.add_argument("--builder-url", default="http://localhost:8000/v1")
    p_comp.add_argument("--builder-model", default="Qwen3.8-Flash-Next")
    p_comp.add_argument("--builder-api-key", default="EMPTY")
    p_comp.add_argument("--extractor-url", default="http://localhost:8000/v1")
    p_comp.add_argument("--extractor-model", default="Qwen3.8-Flash-Next")
    p_comp.add_argument("--extractor-api-key", default="EMPTY")
    p_comp.add_argument("--extractor-disable-thinking", action="store_true", default=True)
    p_comp.add_argument("--out-dir", type=Path, default=HERE / "artifacts" / "phase2")

    p_eval = sub.add_parser("eval", help="Evaluate compiled ARC modules across all 156 queries")
    p_eval.add_argument("--compiled-dir", type=Path, required=True)
    p_eval.add_argument("--run-tag", default="nemotron")
    p_eval.add_argument("--extractor-url", default="http://localhost:8001/v1")
    p_eval.add_argument("--extractor-model", required=True)
    p_eval.add_argument("--extractor-api-key", default="EMPTY")
    p_eval.add_argument("--extractor-disable-thinking", action="store_true", default=False)
    p_eval.add_argument("--extractor-system-prefix", default="")
    p_eval.add_argument("--extractor-extra-json", default="")
    p_eval.add_argument("--fallback-url", default="http://localhost:8000/v1")
    p_eval.add_argument("--fallback-model", default="Qwen3.8-Flash-Next")
    p_eval.add_argument("--fallback-api-key", default="EMPTY")
    p_eval.add_argument("--router-threshold", type=float, default=0.80)
    p_eval.add_argument("--out-dir", type=Path, default=HERE / "artifacts" / "phase2")

    args = ap.parse_args()
    if args.cmd == "export-suite":
        meta = export_frozen_suite(args.out)
        print(f"Exported {meta['item_count']} benchmark items ({meta['seed_count']} seeds), sha256={meta['sha256']}")
    elif args.cmd == "compile":
        cmd_compile(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
