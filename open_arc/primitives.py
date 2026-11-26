"""The 7 CPU-ARC runtime primitives + Guarded ARC semantic precondition witnesses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from .llm import OpenAICompatClient, parse_json_object

T = TypeVar("T")


class PreconditionFailed(RuntimeError):
    """Raised when a Guarded ARC semantic precondition witness rejects a near-miss query."""


@dataclass
class MemoryEntry:
    key: str
    description: str
    value: Any
    vector: Any | None = None


@dataclass
class ARCContext:
    """Execution context holding layered memory frames, target SLM, tools, and narration."""

    extractor_client: OpenAICompatClient
    tools: dict[str, Callable[..., Any]] = field(default_factory=dict)
    embed_fn: Callable[[str], Any] | None = None
    similarity_fn: Callable[[Any, Any], float] | None = None
    semantic_functions: dict[str, tuple[str, Callable[..., Any], Any | None]] = field(default_factory=dict)
    frames: list[dict[str, MemoryEntry]] = field(default_factory=lambda: [{}])
    narration: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    precondition_checks: list[dict[str, Any]] = field(default_factory=list)

    def store(self, key: str, value: Any, description: str = "") -> None:
        desc = description or key
        vec = self.embed_fn(desc) if self.embed_fn is not None else None
        self.frames[-1][key] = MemoryEntry(key=key, description=desc, value=value, vector=vec)

    def register_function(self, name: str, description: str, fn: Callable[..., Any]) -> None:
        vec = self.embed_fn(description) if self.embed_fn is not None else None
        self.semantic_functions[name] = (description, fn, vec)


def convert(value: Any, d_type: type[T] | str) -> Any:
    """Primitive 5: Coerce an untyped or extracted value into the requested Python type."""
    if d_type in (str, "str", "string"):
        return str(value).strip()
    if d_type in (int, "int", "integer"):
        if isinstance(value, bool):
            return int(value)
        cleaned = str(value).replace(",", "").strip()
        return int(float(cleaned))
    if d_type in (float, "float", "number"):
        cleaned = str(value).replace(",", "").replace("$", "").replace("%", "").strip()
        return float(cleaned)
    if d_type in (bool, "bool", "boolean"):
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("true", "1", "yes", "y"):
            return True
        if s in ("false", "0", "no", "n"):
            return False
        raise ValueError(f"Cannot convert {value!r} to bool")
    if d_type in (dict, "dict", "object", list, "list", "array"):
        if isinstance(value, (dict, list)):
            return value
        return json.loads(str(value))
    if callable(d_type):
        return d_type(value)
    return value


def load(ctx: ARCContext, query: str, d_type: type[T] | str = str) -> Any:
    """Primitive 1: Retrieve a typed value from layered context memory (exact key or vector similarity)."""
    for frame in reversed(ctx.frames):
        if query in frame:
            return convert(frame[query].value, d_type)

    if ctx.embed_fn is not None and ctx.similarity_fn is not None:
        q_vec = ctx.embed_fn(query)
        best_val: Any = None
        found = False
        best_score = -1.0
        for frame in reversed(ctx.frames):
            for entry in frame.values():
                if entry.vector is not None:
                    score = ctx.similarity_fn(q_vec, entry.vector)
                    if score >= 0.70 and score > best_score:
                        try:
                            converted = convert(entry.value, d_type)
                        except (ValueError, TypeError):
                            continue
                        best_score = score
                        best_val = converted
                        found = True
        if found:
            return best_val

    raise KeyError(f"ARC memory miss for query={query!r}")


def do(ctx: ARCContext, query: str, payloads: dict[str, Any] | None = None) -> Any:
    """Primitive 2: Dispatch a semantic function in an isolated memory stack frame."""
    payloads = payloads or {}
    target_fn: Callable[..., Any] | None = None

    if query in ctx.semantic_functions:
        target_fn = ctx.semantic_functions[query][1]
    elif ctx.embed_fn is not None and ctx.similarity_fn is not None and ctx.semantic_functions:
        q_vec = ctx.embed_fn(query)
        best_score = -1.0
        for _name, (_desc, fn, vec) in ctx.semantic_functions.items():
            if vec is not None:
                score = ctx.similarity_fn(q_vec, vec)
                if score > best_score:
                    best_score = score
                    target_fn = fn
        if best_score < 0.55:
            target_fn = None

    if target_fn is None:
        raise KeyError(f"No semantic function matched query={query!r}")

    new_frame: dict[str, MemoryEntry] = {}
    for k, v in payloads.items():
        vec = ctx.embed_fn(k) if ctx.embed_fn is not None else None
        new_frame[k] = MemoryEntry(key=k, description=k, value=v, vector=vec)

    ctx.frames.append(new_frame)
    try:
        return target_fn(ctx, **payloads)
    finally:
        ctx.frames.pop()


def extract(
    ctx: ARCContext,
    text: str,
    prompt: str,
    d_type: type[T] | str = str,
    *,
    allowed_values: list[str] | None = None,
) -> Any:
    """Primitive 3: Invoke the lightweight target SLM to extract a typed parameter from unstructured text."""
    type_name = d_type.__name__ if hasattr(d_type, "__name__") else str(d_type)
    constraint_line = ""
    if allowed_values:
        constraint_line = f"\nAllowed values ONLY: {json.dumps(allowed_values)}. Choose the exact matching string."

    sys_prompt = (
        "You are a deterministic parameter extractor inside a compiled reasoning cache. "
        "Extract ONLY the requested parameter from the input text and return strict JSON "
        'of the form {"value": <extracted_value>}. Never guess defaults not supported by the text.'
    )
    user_prompt = (
        f"Input text:\n{text}\n\n"
        f"Extraction instruction: {prompt}\n"
        f"Target type: {type_name}{constraint_line}\n"
        'Respond ONLY with valid JSON: {"value": ...}'
    )
    raw = ctx.extractor_client.chat_text(sys_prompt, user_prompt, max_tokens=256)
    obj = parse_json_object(raw)
    if not isinstance(obj, dict) or "value" not in obj:
        raise ValueError(f"Malformed extract() JSON response: {raw!r}")
    val = convert(obj["value"], d_type)
    if allowed_values is not None and str(val) not in allowed_values:
        raise ValueError(f"Extracted value {val!r} not in allowed_values={allowed_values}")
    return val


def lm(ctx: ARCContext, prompt: str, *, max_tokens: int = 256) -> str:
    """Primitive 4: Micro-LLM completion for lightweight local step fallback."""
    return ctx.extractor_client.chat_text(
        "You are a concise helper inside a compiled procedure. Answer directly.",
        prompt,
        max_tokens=max_tokens,
    ).strip()


def invoke_tool(ctx: ARCContext, name: str, args: dict[str, Any] | None = None) -> Any:
    """Primitive 6: Execute a registered external tool (e.g., SQLite query, calculator, API)."""
    if name not in ctx.tools:
        raise KeyError(f"Tool {name!r} is not registered in ARCContext (available: {sorted(ctx.tools)})")
    call_args = args or {}
    result = ctx.tools[name](**call_args)
    ctx.tool_calls.append({"tool": name, "args": call_args, "result": result})
    return result


def narrate(ctx: ARCContext, message: str) -> str:
    """Primitive 7: Append a deterministic, code-rendered reasoning/audit line."""
    line = str(message)
    ctx.narration.append(line)
    return line


def extract_bundle(
    ctx: ARCContext,
    text: str,
    fields: list[dict[str, Any]],
) -> dict[str, Any]:
    """Batched single-pass SLM extraction for parameters + Guarded ARC precondition witnesses.

    Collapses K sequential `extract()` round-trips into ONE small-model JSON completion (~150-200ms).
    Each entry in `fields` specifies:
      {"name": str, "prompt": str, "type": str, "allowed_values": list[str] | None}
    """
    spec_lines = []
    for f in fields:
        line = f'- "{f["name"]}" (type: {f.get("type", "string")}): {f["prompt"]}'
        if f.get("allowed_values"):
            line += f' [ALLOWED VALUES ONLY: {json.dumps(f["allowed_values"])}]'
        spec_lines.append(line)

    sys_prompt = (
        "You are a deterministic parameter and semantic-invariant extractor inside a compiled reasoning cache. "
        "Extract ALL requested keys from the input text in a single JSON object matching the exact field names "
        "and allowed_values constraints. Never guess defaults unsupported by the text."
    )
    user_prompt = (
        f"Input text:\n{text}\n\n"
        f"Fields to extract:\n" + "\n".join(spec_lines) + "\n\n"
        "Respond ONLY with a single valid JSON object mapping each field name to its extracted value."
    )
    raw = ctx.extractor_client.chat_text(sys_prompt, user_prompt, max_tokens=384)
    obj = parse_json_object(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"Malformed extract_bundle() JSON object: {raw!r}")

    result: dict[str, Any] = {}
    for f in fields:
        name = f["name"]
        if name not in obj:
            raise KeyError(f"Missing field {name!r} in extract_bundle() output: {obj!r}")
        val = convert(obj[name], f.get("type", "string"))
        allowed = f.get("allowed_values")
        if allowed is not None and str(val) not in allowed:
            raise ValueError(f"Field {name!r}={val!r} not in allowed_values={allowed}")
        result[name] = val
    return result


def check_precondition(
    ctx: ARCContext,
    name: str,
    observed: Any,
    expected: Any,
    reason: str = "",
) -> None:
    """Guarded ARC extension: Verify a semantic invariant before executing cached logic."""
    passed = observed == expected
    record = {
        "name": name,
        "observed": observed,
        "expected": expected,
        "passed": passed,
        "reason": reason,
    }
    ctx.precondition_checks.append(record)
    if not passed:
        detail = f" ({reason})" if reason else ""
        raise PreconditionFailed(
            f"Precondition {name!r} failed: observed={observed!r} != expected={expected!r}{detail}"
        )
