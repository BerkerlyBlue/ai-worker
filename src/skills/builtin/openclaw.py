"""OpenClawSkill：调用本地 OpenClaw 服务（code 型 Skill）"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from models import SkillResult
from skills.base import BaseCodeSkill

logger = logging.getLogger(__name__)


class OpenClawSkill(BaseCodeSkill):
    """通过本地 OpenClaw HTTP API 执行本地操作"""

    name = "openclaw"
    description = "通过本地 OpenClaw 服务执行操作：消息发送、文件读写、命令执行"
    max_retries = 2
    timeout_seconds = 30.0

    # 子动作路由表
    ACTION_ROUTES = {
        "send_message": "/api/messages/send",
        "file_read": "/api/files/read",
        "file_write": "/api/files/write",
        "run_command": "/api/commands/execute",
        "list_files": "/api/files/list",
    }

    def __init__(self, base_url: str = "http://localhost:8080", api_key: str = "", **kwargs: Any):
        headers: dict[str, str] = {}
        if api_key:
            headers["X-API-Key"] = api_key
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=self.timeout_seconds,
        )
        logger.info("OpenClawSkill initialized: base_url=%s", base_url)

    def prep(self, params: dict[str, Any]) -> dict[str, Any]:
        action = params.get("action", "")
        if action not in self.ACTION_ROUTES:
            raise ValueError(
                f"未知动作: '{action}'. 可用动作: {list(self.ACTION_ROUTES.keys())}"
            )
        return {
            "action": action,
            "route": self.ACTION_ROUTES[action],
            "payload": params.get("payload", {}),
        }

    async def exec(self, prep_result: Any) -> Any:
        route = prep_result["route"]
        payload = prep_result["payload"]
        resp = await self._client.post(route, json=payload)
        resp.raise_for_status()
        return resp.json()

    def post(self, prep_result: Any, exec_result: Any) -> SkillResult:
        action = prep_result["action"]
        return SkillResult(
            success=True,
            output=exec_result,
            summary=f"OpenClaw [{action}] 执行成功: {str(exec_result)[:300]}",
        )

    def to_tool_schema(self) -> dict[str, Any]:
        actions = ", ".join(self.ACTION_ROUTES.keys())
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "description": f"要执行的动作: {actions}",
                        },
                        "payload": {
                            "type": "object",
                            "description": "动作参数",
                            "default": {},
                        },
                    },
                    "required": ["action"],
                },
            },
        }
