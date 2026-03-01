"""Agent：组装所有模块，对外提供 run(query) 接口"""

from __future__ import annotations

import logging
from typing import Any

from engine import Engine
from llm import OpenAICompatibleLLM
from planner import Planner
from skills.registry import SkillRegistry
from utils import load_config

logger = logging.getLogger(__name__)


class Agent:
    """AI Worker Agent -- 入口类"""

    def __init__(
        self,
        settings_path: str = "config/settings.yaml",
        skills_dir: str = "config/skills",
    ):
        config = load_config(settings_path)

        # LLM
        llm_config = config.get("llm", {})
        self.llm = OpenAICompatibleLLM(
            base_url=llm_config.get("base_url", "http://localhost:11434/v1"),
            api_key=llm_config.get("api_key", ""),
            model=llm_config.get("model", "gpt-4o"),
        )

        # Skills
        self.skills = SkillRegistry()
        self.skills.load_from_directory(skills_dir, self.llm)

        # Planner & Engine
        self.planner = Planner(self.llm, self.skills)
        agent_config = config.get("agent", {})
        self.engine = Engine(
            llm=self.llm,
            skills=self.skills,
            planner=self.planner,
            max_steps=agent_config.get("max_steps", 15),
            on_step=self._on_step,
        )

    async def run(self, query: str) -> str:
        """执行用户 query，返回最终输出"""
        logger.info("=== Agent started: %s ===", query)
        plan = await self.planner.create_plan(query)
        logger.info("Plan:\n%s", plan.summary())

        plan, history, output = await self.engine.run(plan)

        logger.info("=== Agent finished (%d steps) ===", len(history))
        return output

    @staticmethod
    def _on_step(idx: int, step: Any, thought: Any, result: Any):
        """默认步骤回调：日志输出"""
        status_icon = "✓" if result.success else "✗"
        logger.info(
            "[Step %d] %s %s -> %s",
            idx + 1,
            status_icon,
            step.description,
            result.summary[:100],
        )
