"""WebSearchSkill：搜索互联网获取信息（code 型 Skill）"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from models import SkillResult
from skills.base import BaseCodeSkill

logger = logging.getLogger(__name__)


class WebSearchSkill(BaseCodeSkill):
    """Web 搜索 Skill -- 当前使用 DuckDuckGo HTML 搜索作为默认实现"""

    name = "web_search"
    description = "搜索互联网获取最新信息"
    max_retries = 2
    timeout_seconds = 15.0

    def __init__(self, timeout: int = 10, **kwargs: Any):
        self.timeout_seconds = float(timeout)
        self._client = httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers={"User-Agent": "Mozilla/5.0 (compatible; AIWorker/0.1)"},
            follow_redirects=True,
        )

    def prep(self, params: dict[str, Any]) -> dict[str, Any]:
        query = params.get("query", "")
        if not query:
            raise ValueError("web_search requires 'query' parameter")
        return {"query": query, "max_results": params.get("max_results", 5)}

    async def exec(self, prep_result: Any) -> Any:
        query = prep_result["query"]
        max_results = prep_result.get("max_results", 5)

        # 使用 DuckDuckGo Lite 作为免费搜索后端
        resp = await self._client.get(
            "https://lite.duckduckgo.com/lite/",
            params={"q": query},
        )
        resp.raise_for_status()

        # 简单解析搜索结果
        results = self._parse_results(resp.text, max_results)
        return results

    def post(self, prep_result: Any, exec_result: Any) -> SkillResult:
        results = exec_result
        if not results:
            return SkillResult(success=True, output=[], summary="未找到相关结果")

        summary_parts = [f"{i+1}. {r}" for i, r in enumerate(results[:5])]
        return SkillResult(
            success=True,
            output=results,
            summary="\n".join(summary_parts),
        )

    def to_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "搜索关键词",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "最大返回结果数",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    @staticmethod
    def _parse_results(html: str, max_results: int) -> list[str]:
        """从 DuckDuckGo Lite HTML 中提取搜索结果摘要"""
        results: list[str] = []
        # 简单提取 <a> 标签后的文本片段
        lines = html.split("\n")
        for line in lines:
            line = line.strip()
            # 跳过空行和 HTML 标签行
            if not line or line.startswith("<"):
                continue
            # 跳过过短的行
            if len(line) < 20:
                continue
            # 简单去除 HTML 标签
            clean = ""
            in_tag = False
            for ch in line:
                if ch == "<":
                    in_tag = True
                elif ch == ">":
                    in_tag = False
                elif not in_tag:
                    clean += ch
            clean = clean.strip()
            if len(clean) > 30:
                results.append(clean)
                if len(results) >= max_results:
                    break

        return results
