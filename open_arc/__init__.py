"""open-arc: Clean-room CPU-ARC reference implementation + Guarded ARC."""

from .benchmark_suite import (
    BENCHMARK_SCHEMA_DESCRIPTION,
    BenchmarkItem,
    SeedSpec,
    build_phase2_db,
    generate_benchmark_suite,
)
from .builder import ARCBuilder, CompiledModule, SeedSolveResult, solve_seed_with_tools
from .fixture_db import build_synthetic_financial_db, make_sql_tool
from .llm import LLMCallReceipt, ModelEndpoint, OpenAICompatClient
from .primitives import (
    ARCContext,
    PreconditionFailed,
    check_precondition,
    convert,
    do,
    extract,
    extract_bundle,
    invoke_tool,
    lm,
    load,
    narrate,
)
from .router import ARCCacheEntry, ARCRouter, EmbeddingBackend, FastEmbedBackend

__all__ = [
    "ARCBuilder",
    "ARCCacheEntry",
    "ARCContext",
    "ARCRouter",
    "CompiledModule",
    "EmbeddingBackend",
    "FastEmbedBackend",
    "LLMCallReceipt",
    "ModelEndpoint",
    "OpenAICompatClient",
    "PreconditionFailed",
    "SeedSolveResult",
    "build_synthetic_financial_db",
    "check_precondition",
    "convert",
    "do",
    "extract",
    "invoke_tool",
    "lm",
    "load",
    "narrate",
    "solve_seed_with_tools",
]
