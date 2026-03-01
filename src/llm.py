"""LLM 客户端：BaseLLM Protocol + OpenAI 兼容实现"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol, runtime_checkable

import httpx

from models import LLMResponse

logger = logging.getLogger(__name__)


@runtime_checkable
class BaseLLM(Protocol):
    """LLM 协议 -- 任何实现了 chat 方法的对象都能用"""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """支持任何 OpenAI 兼容 API（自定义端点、本地模型等）"""

    def __init__(self, base_url: str, api_key: str = "", model: str = "gpt-4o", **kwargs: Any):
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=120.0,
        )
        self.model = model
        self.default_params = kwargs

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            **self.default_params,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        logger.debug("LLM request: model=%s, messages=%d", self.model, len(messages))
        resp = await self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        return self._parse(resp.json())

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})

        content = message.get("content", "") or ""
        tool_calls_raw = message.get("tool_calls", []) or []

        tool_calls = []
        for tc in tool_calls_raw:
            func = tc.get("function", {})
            args = func.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            tool_calls.append({"name": func.get("name", ""), "arguments": args})

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=data.get("usage"),
        )

    async def close(self):
        await self.client.aclose()
