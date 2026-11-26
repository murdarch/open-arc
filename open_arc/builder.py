"""5-stage CPU-ARC Builder pipeline, seed solver, and static Python module compiler."""

from __future__ import annotations

import ast
import json
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .llm import OpenAICompatClient, parse_json_object, strip_code_fences
from .primitives import ARCContext


@dataclass
class SeedSolveResult:
    seed_query: str
    final_answer: Any
    transcript: list[dict[str, Any]]

    def format_trace(self) -> str:
        return json.dumps(
            {
                "seed_query": self.seed_query,
                "transcript": self.transcript,
                "final_answer": self.final_answer,
            },
            indent=2,
        )


@dataclass
class CompiledModule:
    cache_id: str
    guarded: bool
    seed_query: str
    template_description: str
    module_path: Path
    stages: dict[str, Any] = field(default_factory=dict)
    seed_verification_output: Any = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["module_path"] = str(self.module_path)
        return d


def solve_seed_with_tools(
    solver_client: OpenAICompatClient,
    seed_query: str,
    schema_description: str,
    sql_tool: Callable[..., list[dict[str, Any]]],
    max_turns: int = 10,
) -> SeedSolveResult:
    """Solve a seed problem end-to-end with live SQL tool calls to produce a ground-truth reasoning trace."""
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "sql_query",
                "description": "Execute a read-only SQLite SELECT query against the financial database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "Read-only SELECT query."}
                    },
                    "required": ["sql"],
                },
            },
        }
    ]
    sys_prompt = (
        "You are a precise quantitative financial analyst. Use sql_query in minimal calls (1-2 queries max) "
        "to inspect exact rows and compute the requested metric accurately. When finished, end your response "
        'with strict JSON on the final line: {"answer": <number rounded to 2 decimal places>}.\n\n'
        f"{schema_description}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": seed_query},
    ]
    transcript: list[dict[str, Any]] = []

    for _turn in range(max_turns):
        msg = solver_client.chat(messages, tools=tools_spec)
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""

        assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            assistant_entry["reasoning"] = reasoning
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        transcript.append(assistant_entry)

        if not tool_calls:
            if not content.strip():
                # Model emitted reasoning without content or tool_calls; ask without tools for final JSON
                messages.append({"role": "assistant", "content": str(reasoning or "")})
                messages.append(
                    {"role": "user", "content": 'Return the final answer now as strict JSON: {"answer": <number>}.'}
                )
                final_msg = solver_client.chat(messages)
                final_content = str(final_msg.get("content") or "")
                transcript.append({"role": "assistant", "content": final_content})
                ans_obj = parse_json_object(final_content)
                answer = ans_obj["answer"] if isinstance(ans_obj, dict) and "answer" in ans_obj else ans_obj
                return SeedSolveResult(seed_query=seed_query, final_answer=answer, transcript=transcript)
            ans_obj = parse_json_object(content)
            answer = ans_obj["answer"] if isinstance(ans_obj, dict) and "answer" in ans_obj else ans_obj
            return SeedSolveResult(seed_query=seed_query, final_answer=answer, transcript=transcript)

        # Preserve reasoning_content alongside tool_calls for Qwen3/vLLM multi-turn templates
        hist_msg = {"role": "assistant", "content": content if content else None, "tool_calls": tool_calls}
        if reasoning:
            hist_msg["reasoning_content"] = reasoning
        messages.append(hist_msg)

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if fn_name != "sql_query":
                tool_res: Any = {"error": f"Unknown tool {fn_name}"}
            else:
                try:
                    tool_res = sql_tool(sql=parsed_args["sql"])
                except Exception as exc:
                    tool_res = {"error": str(exc)}
            tool_str = json.dumps(tool_res)
            transcript.append({"role": "tool", "name": fn_name, "args": parsed_args, "result": tool_res})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", "call_1"),
                    "name": fn_name,
                    "content": tool_str,
                }
            )

    raise RuntimeError(f"Seed solver exceeded max_turns={max_turns} on query={seed_query!r}")


FORBIDDEN_AST_NAMES = {"eval", "exec", "compile", "__import__", "open", "input"}
ALLOWED_IMPORTS = {"math", "statistics"}


def validate_generated_python(code: str) -> None:
    """Static AST safety check ensuring generated ARC modules only import primitives/math."""
    tree = ast.parse(code)
    has_run_arc = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_arc":
            has_run_arc = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import {alias.name!r} in compiled ARC module")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ("open_arc.primitives", "math", "statistics", "typing"):
                raise ValueError(f"Disallowed from-import {node.module!r} in compiled ARC module")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_AST_NAMES:
                raise ValueError(f"Disallowed builtin call {node.func.id!r} in compiled ARC module")
    if not has_run_arc:
        raise ValueError("Compiled ARC module must define `def run_arc(ctx, query: str):`")


class ARCBuilder:
    """5-stage CPU-ARC Builder compiling a solved reasoning trace into a standalone Python module.

    Stages (per Belcak et al., arXiv:2611.09891 Section 3):
      1. Input-Output Isolation
      2. Decomposition
      3. Parameter Recognition (and, in Guarded mode, Semantic Precondition Invariants)
      4. Planning
      5. Static Python Module Implementation & Seed Validation
    """

    def __init__(self, builder_client: OpenAICompatClient, schema_description: str) -> None:
        self.client = builder_client
        self.schema_description = schema_description

    def build(
        self,
        cache_id: str,
        seed: SeedSolveResult,
        out_dir: Path,
        verify_ctx_factory: Callable[[], ARCContext],
        *,
        guarded: bool = False,
        tolerance: float = 1e-2,
    ) -> CompiledModule:
        trace_str = seed.format_trace()
        stages: dict[str, Any] = {}

        # Stage 1: Input-Output Isolation
        s1_raw = self.client.chat_text(
            "CPU-ARC Builder Stage 1 (Input-Output Isolation). Think briefly, then return strict JSON only.",
            f"Analyze this solved reasoning trace and isolate the concrete input problem, database entities touched, "
            f"and exact target output type/format.\n\nSchema:\n{self.schema_description}\n\nTrace:\n{trace_str}\n\n"
            'Return JSON: {"problem_type": str, "seed_inputs": dict, "output_type": "float", "seed_answer": number}',
        )
        stages["stage1_isolation"] = parse_json_object(s1_raw)

        # Stage 2: Decomposition
        s2_raw = self.client.chat_text(
            "CPU-ARC Builder Stage 2 (Decomposition). Think briefly, then return strict JSON only.",
            f"Decompose the seed reasoning trace into minimal single-responsibility computational steps.\n\n"
            f"Stage 1:\n{json.dumps(stages['stage1_isolation'], indent=2)}\n\nTrace:\n{trace_str}\n\n"
            'Return JSON: {"steps": [{"id": str, "responsibility": str, "uses_tool": bool}]}',
        )
        stages["stage2_decomposition"] = parse_json_object(s2_raw)

        # Stage 3: Parameter Recognition (+ Precondition Invariants if Guarded)
        if not guarded:
            s3_prompt = (
                "Identify which entity/value parameters vary across equirational phrasings of this query "
                "(e.g., company ticker, target year) so `extract(ctx, query, ...)` can pull them at runtime.\n\n"
                f"Stage 1:\n{json.dumps(stages['stage1_isolation'], indent=2)}\n"
                f"Stage 2:\n{json.dumps(stages['stage2_decomposition'], indent=2)}\n\n"
                'Return JSON: {"template_description": str, "parameters": [{"name": str, "type": str, "extraction_prompt": str}]}'
            )
        else:
            s3_prompt = (
                "Identify BOTH:\n"
                "1. Runtime varying parameters (`parameters`, e.g., company ticker, target year, start/end dates, numeric inputs).\n"
                "2. **Semantic Precondition Invariants (`preconditions`)**: subtle domain or mathematical qualifiers baked into "
                "the seed's SQL/math formula that could silently change in a high-cosine near-miss query! "
                "Inspect the problem carefully and include preconditions for every assumption baked into the formula — for example:\n"
                "   - SQL queries: period basis (`'fiscal'` vs `'calendar'`), fiscal/calendar quarter target (`'Q4'` vs `'Q1'`/`'Q2'`/`'Q3'`), "
                "price basis (`'split_adjusted'` vs `'raw'` vs `'split_factor_ratio'`), universe scope (`'all_including_delisted'` vs `'active_only'`), "
                "aggregation weighting (`'revenue_weighted'` vs `'equal_weighted'`), and exact metric identity (`'revenue_musd'` vs `'operating_income_musd'`).\n"
                "   - Pure math queries: return convention (`'annualized_cagr'` vs `'cumulative_unannualized'`), horizon time unit (`'years'` vs `'months'`/`'days'`), "
                "observation frequency / annualization factor (`'monthly_sqrt12'` vs `'daily_sqrt252'`), and risk-free rate unit (`'same_period_monthly'` vs `'annualized_mixed'`).\n"
                "Each precondition MUST specify a crisp `allowed_values` list (2-4 strings) and the exact `expected_value` required by this compiled seed logic. "
                "CRITICAL: Every precondition MUST be observable directly from the natural-language `query` text alone (so `extract_bundle` returns `expected_value` on the `seed_query` itself!). NEVER create preconditions about hidden database row counts or internal table state that are not stated in `seed_query`.\n\n"
                f"Schema:\n{self.schema_description}\n"
                f"Stage 1:\n{json.dumps(stages['stage1_isolation'], indent=2)}\n"
                f"Stage 2:\n{json.dumps(stages['stage2_decomposition'], indent=2)}\n\n"
                'Return JSON: {"template_description": str, "parameters": [{"name": str, "type": str, "extraction_prompt": str}], '
                '"preconditions": [{"name": str, "extraction_prompt": str, "allowed_values": [str], "expected_value": str, "reason": str}]}'
            )
        s3_raw = self.client.chat_text(
            "CPU-ARC Builder Stage 3 (Parameter & Boundary Recognition). Think briefly, then return strict JSON only.",
            s3_prompt,
        )
        stages["stage3_parameters"] = parse_json_object(s3_raw)

        # Stage 4: Planning
        s4_raw = self.client.chat_text(
            "CPU-ARC Builder Stage 4 (Static Function Graph Planning). Think briefly (<=5 sentences), then return strict JSON only.",
            f"Assemble a deterministic execution plan mapping extracted parameters -> SQL tool calls -> Python math -> narration.\n\n"
            f"Stage 3:\n{json.dumps(stages['stage3_parameters'], indent=2)}\n\nTrace:\n{trace_str}\n\n"
            'Return JSON: {"functions": [{"name": str, "inputs": [str], "sql_template": str, "formula": str}]}',
        )
        stages["stage4_plan"] = parse_json_object(s4_raw)

        # Stage 5: Static Python Implementation & Seed Validation
        code = self._emit_and_validate_code(seed, stages, verify_ctx_factory, guarded=guarded, tolerance=tolerance)
        out_dir.mkdir(parents=True, exist_ok=True)
        module_path = out_dir / f"{cache_id}.py"
        module_path.write_text(code, encoding="utf-8")

        # Final verification from disk
        ctx = verify_ctx_factory()
        namespace: dict[str, Any] = {}
        exec(compile(code, str(module_path), "exec"), namespace)
        verified_out = namespace["run_arc"](ctx, seed.seed_query)

        tmpl_desc = str(stages["stage3_parameters"].get("template_description") or seed.seed_query)
        return CompiledModule(
            cache_id=cache_id,
            guarded=guarded,
            seed_query=seed.seed_query,
            template_description=tmpl_desc,
            module_path=module_path,
            stages=stages,
            seed_verification_output=verified_out,
        )

    def _emit_and_validate_code(
        self,
        seed: SeedSolveResult,
        stages: dict[str, Any],
        verify_ctx_factory: Callable[[], ARCContext],
        *,
        guarded: bool,
        tolerance: float,
    ) -> str:
        guard_rules = (
            "- Prefer `extract_bundle(ctx, query, fields)` to extract all Stage 3 `parameters` in ONE fast SLM call (or `extract(...)` if single-parameter), run the seed's SQL/math pattern parameterized by those extracted values, call `narrate(ctx, ...)`, and return `round(float(result), 2)`. Do NOT add `check_precondition` calls."
            if not guarded
            else "- Use `extract_bundle(ctx, query, fields)` to extract BOTH Stage 3 `parameters` AND Stage 3 `preconditions` together in a SINGLE fast SLM JSON round-trip! Immediately after `extract_bundle`, for EVERY precondition in Stage 3 `preconditions`, call `check_precondition(ctx, name, bundle[name], expected, reason=...)` BEFORE running SQL/math so near-miss semantic flips raise `PreconditionFailed` with near-zero latency overhead."
        )

        impl_prompt = textwrap.dedent(
            f"""\
            Emit a standalone Python module implementing `def run_arc(ctx, query: str) -> float:`.

            Available imports ONLY:
            `from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition`
            (plus `import math` if needed; NO other imports, NO file/network I/O).

            Rules:
            - `extract_bundle(ctx, query, fields)` takes `fields = [{{"name": str, "prompt": str, "type": "string"|"integer"|"float", "allowed_values": [...]}}]` and returns `dict[str, Any]` in ONE SLM call.
            - `extract(ctx, query, prompt, d_type, allowed_values=None)` extracts a single parameter.
              Whenever an extracted string represents an enum, SQL column name, sector name, or finite choice, ALWAYS pass `allowed_values=[...]` so the small extractor model emits the exact canonical identifier.
            - `invoke_tool(ctx, "sql_query", {{"sql": ..., "params": [...]}})` executes parameterized read-only SQLite SQL and returns `list[dict]`.
            {guard_rules}
            - Reproduce the exact seed answer `{seed.final_answer}` when `query == {seed.seed_query!r}`.
            - Return ONLY valid Python source code inside a ```python ... ``` block.

            Database Schema:
            {self.schema_description}

            Seed Trace:
            {seed.format_trace()}

            Stage 3 Specification:
            {json.dumps(stages["stage3_parameters"], indent=2)}

            Stage 4 Plan:
            {json.dumps(stages["stage4_plan"], indent=2)}
            """
        )

        last_err = ""
        for attempt in range(3):
            prompt = impl_prompt if not last_err else (
                impl_prompt + f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION WITH ERROR:\n{last_err}\nFix the Python module."
            )
            raw_code = self.client.chat_text(
                "CPU-ARC Builder Stage 5 (Python Compiler). Emit clean, deterministic Python code only.",
                prompt,
            )
            code = strip_code_fences(raw_code) + "\n"
            try:
                validate_generated_python(code)
                ctx = verify_ctx_factory()
                ns: dict[str, Any] = {}
                exec(compile(code, f"<arc_stage5_attempt_{attempt}>", "exec"), ns)
                out = ns["run_arc"](ctx, seed.seed_query)
                if abs(float(out) - float(seed.final_answer)) > tolerance:
                    raise AssertionError(
                        f"Seed reproduction mismatch: compiled returned {out!r}, expected {seed.final_answer!r}"
                    )
                return code
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"

        raise RuntimeError(f"Builder Stage 5 failed seed validation after 3 attempts: {last_err}")
