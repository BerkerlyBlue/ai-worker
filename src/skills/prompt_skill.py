"""PromptSkill：通用 prompt 型 Skill 执行器，从 YAML 配置创建"""

from __future__ import annotations

import logging
from typing import Any

from models import LLMResponse, SkillResult

logger = logging.getLogger(__name__)


class PromptSkill:
    """
    prompt 型 Skill：用配置中的 prompt 模板 + 参数调用 LLM。

    不需要写 Python 代码，只需在 config/skills/ 下定义 YAML 文件即可。
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, dict[str, Any]],
        prompt_template: str,
        llm: Any,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.prompt_template = prompt_template
        self.llm = llm

    async def run(self, params: dict[str, Any]) -> SkillResult:
        """填充 prompt 模板并调用 LLM"""
        filled = self._fill_defaults(params)
        try:
            prompt = self.prompt_template.format(**filled)
        except KeyError as e:
            return SkillResult(success=False, output=None, summary=f"缺少参数: {e}")

        logger.debug("PromptSkill '%s' calling LLM with prompt length=%d", self.name, len(prompt))
        resp: LLMResponse = await self.llm.chat([{"role": "user", "content": prompt}])
        return SkillResult(
            success=True,
            output=resp.content,
            summary=resp.content[:300],
        )

    def to_tool_schema(self) -> dict[str, Any]:
        """从 YAML 参数定义生成 OpenAI function calling 格式的 JSON Schema"""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for pname, pdef in self.parameters.items():
            prop: dict[str, Any] = {"type": pdef.get("type", "string")}
            if "description" in pdef:
                prop["description"] = pdef["description"]
            if "default" in pdef:
                prop["default"] = pdef["default"]
            else:
                required.append(pname)
            properties[pname] = prop

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def _fill_defaults(self, params: dict[str, Any]) -> dict[str, Any]:
        """用配置中的 default 值填充缺失参数"""
        filled = dict(params)
        for pname, pdef in self.parameters.items():
            if pname not in filled and "default" in pdef:
                filled[pname] = pdef["default"]
        return filled
