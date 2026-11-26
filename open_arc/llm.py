"""OpenAI-compatible LLM client with token/latency receipts for Builder and Target SLMs."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import requests


@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 180.0
    system_prefix: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMCallReceipt:
    role: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = re.search(r"```(?:json|python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_json_object(text: str) -> Any:
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Search from the END of the text backwards so LaTeX braces `\frac{a}{b}` in prose derivations never shadow the trailing JSON object!
        decoder = json.JSONDecoder()
        for idx in range(len(cleaned) - 1, -1, -1):
            if cleaned[idx] == "{":
                try:
                    obj, _end = decoder.raw_decode(cleaned[idx:])
                    return obj
                except json.JSONDecodeError:
                    continue
        raise


class OpenAICompatClient:
    """Thin HTTP client for vLLM / OpenAI-compatible chat & tool endpoints."""

    def __init__(
        self,
        endpoint: ModelEndpoint,
        role: str = "llm",
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.role = role
        self._transport = transport
        self.receipts: list[LLMCallReceipt] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "temperature": self.endpoint.temperature if temperature is None else temperature,
            "max_tokens": self.endpoint.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
        if self.endpoint.extra_body:
            payload.update(self.endpoint.extra_body)

        t0 = time.perf_counter()
        if self._transport is not None:
            data = self._transport(payload)
        else:
            url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.endpoint.api_key}",
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=self.endpoint.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
        self.receipts.append(
            LLMCallReceipt(
                role=self.role,
                model=str(data.get("model") or self.endpoint.model),
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                total_tokens=total_tok,
            )
        )
        return data["choices"][0]["message"]

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        eff_system = f"{self.endpoint.system_prefix}\n{system_prompt}".strip() if self.endpoint.system_prefix else system_prompt
        messages = [
            {"role": "system", "content": eff_system},
            {"role": "user", "content": user_prompt},
        ]
        rf = {"type": "json_object"} if json_mode else None
        msg = self.chat(messages, response_format=rf, max_tokens=max_tokens)
        content = msg.get("content")
        if content is None:
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            # Retry once with thinking disabled so reasoning budget exhaustion never drops a stage
            retry_ep = ModelEndpoint(
                base_url=self.endpoint.base_url,
                model=self.endpoint.model,
                api_key=self.endpoint.api_key,
                temperature=self.endpoint.temperature,
                max_tokens=4096,
                timeout_s=self.endpoint.timeout_s,
                extra_body={**self.endpoint.extra_body, "chat_template_kwargs": {"enable_thinking": False}},
            )
            retry_client = OpenAICompatClient(retry_ep, role=f"{self.role}_retry_nothink", transport=self._transport)
            retry_msg = retry_client.chat(messages, response_format=rf, max_tokens=4096)
            self.receipts.extend(retry_client.receipts)
            content = retry_msg.get("content")
            if content is None:
                raise RuntimeError(
                    f"Model {self.endpoint.model} returned null content (reasoning chars={len(str(reasoning))}); "
                    "increase max_tokens or disable thinking for extraction."
                )
        return str(content)

    def summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.receipts),
            "prompt_tokens": sum(r.prompt_tokens for r in self.receipts),
            "completion_tokens": sum(r.completion_tokens for r in self.receipts),
            "total_tokens": sum(r.total_tokens for r in self.receipts),
            "latency_ms": round(sum(r.latency_ms for r in self.receipts), 2),
        }
