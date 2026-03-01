"""BaseCodeSkill：code 型 Skill 的基类，三阶段 prep/exec/post + 重试"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

from models import SkillResult

logger = logging.getLogger(__name__)


class BaseCodeSkill(ABC):
    """
    code 型 Skill 基类。

    三阶段生命周期（借鉴 PocketFlow Node）：
      prep:  预处理参数
      exec:  纯执行（API 调用等），可重试
      post:  后处理，构建 SkillResult
    """

    name: str = ""
    description: str = ""
    max_retries: int = 1
    timeout_seconds: float = 30.0

    def prep(self, params: dict[str, Any]) -> Any:
        """预处理参数，子类可覆盖"""
        return params

    @abstractmethod
    async def exec(self, prep_result: Any) -> Any:
        """执行核心逻辑，子类必须实现"""
        ...

    def post(self, prep_result: Any, exec_result: Any) -> SkillResult:
        """后处理，子类可覆盖"""
        output_str = str(exec_result)
        return SkillResult(
            success=True,
            output=exec_result,
            summary=output_str[:500],
        )

    async def run(self, params: dict[str, Any]) -> SkillResult:
        """完整执行：prep -> exec（带重试）-> post"""
        prep_result = self.prep(params)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                exec_result = await asyncio.wait_for(
                    self.exec(prep_result),
                    timeout=self.timeout_seconds,
                )
                return self.post(prep_result, exec_result)
            except Exception as e:
                last_exc = e
                logger.warning(
                    "Skill '%s' attempt %d/%d failed: %s",
                    self.name,
                    attempt + 1,
                    self.max_retries,
                    e,
                )

        return SkillResult(success=False, output=None, summary=f"执行失败: {last_exc}")

    @abstractmethod
    def to_tool_schema(self) -> dict[str, Any]:
        """返回 OpenAI function calling 格式的 JSON Schema"""
        ...
