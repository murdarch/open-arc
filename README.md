# open-arc

Clean-room MIT Python reference implementation of **CPU-ARC** (*Agentic Reasoning Caching for on-CPU Reasoning Reuse*, Belcak et al., [`arXiv:2611.09891`](https://arxiv.org/abs/2611.09891)), paired with **Guarded ARC** (compiled semantic precondition witnesses) and a reproducible 158-query financial & SQL benchmark testing the **Silent False-Hit Cliff**.

## Why this repository exists

CPU-ARC (`arXiv:2611.09891`, NVIDIA Deep Learning Efficiency Research, Nov 2026) compiles an expensive frontier reasoning trace into a deterministic, CPU-executable Python program calling a lightweight small language model (`extract()`) for parameter extraction — cutting per-query inference cost by `16–291×` across math and science benchmarks (`96.7%` on AIME '26).

No official code repository accompanied the paper, and every benchmark in the paper evaluates **equirational neighborhoods**: phrasal and numeric variations that share the *exact same underlying equation graph*.

In tool-using SQL and financial agents, nearby prompts routinely flip a subtle domain boundary while keeping nearly identical surface wording:
- **Fiscal year vs. calendar year** (`FY2025` vs. `CY2025` on a May-fiscal-year software company)
- **Split-adjusted vs. raw unadjusted close prices** across a 4-for-1 stock split
- **Survivorship-inclusive vs. active-only sector aggregates**
- **Fiscal Q4 vs. calendar Q4** revenue seasonality

When a vector router matches one of these near-miss queries to a cached Python procedure, standard unguarded CPU-ARC executes deterministically and returns a **confident, fast, 50×-cheaper wrong number** (*a silent false hit*).

**Guarded ARC** fixes this boundary at compile time: Stage 3 of the Builder emits explicit, prompt-observable **semantic precondition witnesses** alongside runtime parameters, and `extract_bundle()` extracts both in a single small-model JSON call (`~0.5–1.8s` on `NVIDIA-Nemotron-Nano-9B-v2`) before executing SQL or math. When a precondition fails (`observed='calendar' != expected='fiscal'`), the cache raises `PreconditionFailed` and falls back cleanly to the full reasoning solver.

---

## Headline Benchmark Summary (`N = 158` Queries, Target SLM = `NVIDIA-Nemotron-Nano-9B-v2`)

Evaluated across 6 seed cache families (2 closed-form financial math, 4 SQLite financial analytics; 100% synthetic data, zero proprietary data) compiled independently and blind to held-out queries by two Builders — **Frontier (`GPT-6.1 Sol`)** and **Open-Weights (`Qwen3.8-Flash-Next`)** — using `BAAI/bge-small-en-v1.5` masked structural-intent cosine routing at default threshold `τ = 0.80` (with `Qwen3.8-Flash-Next` as the fallback solver on cache misses / precondition rejects):

| Builder × Cache Mode (`τ = 0.80`, masked router) | Equirational Hit / Acc (`n = 92`) | Trap **Silent False-Hit Rate** (`n = 66` nominal / `63` strict) | Trap Accuracy (`guard + fallback`) | Mean Cache Wall Time (Equirational / Trap Total) |
| :--- | :---: | :---: | :---: | :---: |
| **`GPT-6.1 Sol` — Unguarded CPU-ARC** | `100.0%` (`92/92`) | **`93.9%`** (`62/66`; **`100.0%` `63/63`** strict at `±0.01`) | `6.1%` | `533 ms` / `523 ms` (`240` extract tok) |
| **`GPT-6.1 Sol` — Guarded ARC** | **`100.0%`** (`92/92`, `0%` false rejects) | **`0.0%`** (`0/66` & `0/63`) | **`100.0%`** (`95.5%` rejected -> solver) | `1,043 ms` / `4,587 ms` (`535` extract + `3,147` fb tok) |
| **`Qwen3.8-Flash-Next` — Unguarded CPU-ARC** | `92.4%` (`85/92`)* | **`63.6%`** (`42/66`; **`68.3%` `43/63`** strict at `±0.01`) | `36.4%`† | `776 ms` / `1,026 ms` (`350` extract tok) |
| **`Qwen3.8-Flash-Next` — Guarded ARC** | **`100.0%`** (`92/92`, `0%` false rejects) | **`0.0%`** (`0/66` & `0/63`) | **`100.0%`** (`86.4%` rejected -> solver) | `1,766 ms` / `4,478 ms` (`736` extract + `2,751` fb tok) |

*\*`Qwen3.8-Flash-Next` unguarded lost `7/92` (`7.6%`) on clean equirational queries due to a single Builder defect (`sql_sector_op_margin_unguarded.py` hard-coded an incomplete sector `allowed_values` list that coerced `'Retail'` to `0.0%` silently).*  
*†`Qwen3.8-Flash-Next` unguarded answered `20/66` traps via incidental over-parameterization and `4/66` via `ValueError` fallback (runtime errors trigger fallback rather than silent false hits).*

Even under **unmasked raw `BAAI/bge-small-en-v1.5` cosine routing** (no placeholder masking), raising `τ` cannot separate valid ticker/date swaps from semantic traps: at `τ = 0.86`, `GPT-6.1 Sol` unguarded still suffers a **`55.6%` (`35/63`) silent false-hit rate**; raising `τ` to `0.94` still leaves **`12.7%` (`8/63`) silent false hits** while destroying **`57.6%`** of valid equirational cache hits (`42.4%` hit rate).

---

## Quickstart & One-Command Verification

```bash
pip install -e ".[dev]"
pytest -v

# Reproduce and verify all summary + sensitivity tables offline in <2s from raw JSONL receipts:
python reproduce_tables.py
```

### Run the 3-Query Live End-to-End Smoke Gate

Point at any OpenAI-compatible Builder and Target SLM endpoint (e.g., local `vLLM` serving `Qwen/Qwen3.8-Flash-Next` or `nvidia/NVIDIA-Nemotron-Nano-9B-v2`):

```bash
python smoke_phase1.py \
  --builder-url http://localhost:8000/v1 \
  --builder-model Qwen3.8-Flash-Next \
  --extractor-url http://localhost:8001/v1 \
  --extractor-model nemotron-nano-9b-v2
```

---

## Repository Layout

- `open_arc/primitives.py` — The 7 CPU-ARC runtime primitives (`load`, `do`, `extract`, `lm`, `convert`, `invoke_tool`, `narrate`), isolated stack frames (`ARCContext`), single-pass batched extraction (`extract_bundle`), and `check_precondition`.
- `open_arc/builder.py` — 5-stage Builder pipeline (*Isolation → Decomposition → Parameter & Precondition Recognition → Planning → Static Python Implementation & Seed Validation*) + AST safety verifier.
- `open_arc/router.py` — CPU `fastembed` (`BAAI/bge-small-en-v1.5`) cosine router supporting both masked structural-intent routing and raw unmasked query cosine routing.
- `open_arc/fixture_db.py` & `open_arc/benchmark_suite.py` — Deterministic 100% synthetic StockQL-shaped SQLite mini-databases and the frozen 158-query benchmark generator.
- `smoke_phase1.py` & `benchmark_phase2.py` — Live 3-query smoke gate and 6-family / 158-query benchmark compiler & evaluator.
- `reproduce_tables.py` — Zero-network reproducer verifying suite determinism, byte-level receipt aggregation, strict `±0.01` / 63-trap cuts, and unmasked raw-cosine curves.
- `artifacts/` — Complete compiled Python modules (`compiled_gpt61sol/`, `compiled_q38fn/`), Stage 1–4 manifests, frozen suite JSON, and per-query raw `.jsonl` evaluation receipts.

## License

MIT License.
