"""Planner：规划生成 + 反思调整 + 信念状态"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from models import LLMResponse, Plan, PlanStep, ReflectResult

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """\
你是一个任务规划器。根据用户目标和可用工具，将任务分解为具体的执行步骤。

要求：
1. 每个步骤要明确、可执行
2. 每个步骤建议使用的工具（skill_hint 字段）
3. 步骤之间有合理的逻辑顺序
4. 返回严格的 JSON 格式

返回格式：
```json
{
  "goal": "用户目标的简短描述",
  "reasoning": "为什么这样规划",
  "steps": [
    {"id": "1", "description": "步骤描述", "skill_hint": "工具名称"},
    {"id": "2", "description": "步骤描述", "skill_hint": "工具名称"}
  ]
}
```
"""

REFLECT_SYSTEM_PROMPT = """\
你是一个任务反思器。根据当前计划的执行情况，决定下一步行动。

你需要返回严格的 JSON 格式，包含：
- decision: 必须是 "continue"（继续下一步）、"replan"（调整计划）、"finish"（任务完成）之一
- reasoning: 做出该决策的理由

如果 decision 是 "replan"，还需要提供 plan_adjustments，即需要追加或修改的步骤列表。

返回格式：
```json
{
  "decision": "continue|replan|finish",
  "reasoning": "理由",
  "plan_adjustments": [
    {"id": "new_1", "description": "新步骤", "skill_hint": "工具名称"}
  ]
}
```
"""


class Planner:
    """规划器：生成计划、反思调整、维护信念状态"""

    def __init__(self, llm: Any, skills: Any):
        self.llm = llm
        self.skills = skills
        self.belief: dict[str, Any] = {}

    async def create_plan(self, query: str) -> Plan:
        """根据用户 query + 可用 Skill 生成执行计划"""
        prompt = (
            f"用户目标: {query}\n\n"
            f"可用工具:\n{self.skills.descriptions_text()}\n\n"
            f"请将目标分解为具体步骤。"
        )

        resp: LLMResponse = await self.llm.chat(
            [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )

        plan = self._parse_plan(resp.content, query)
        logger.info("Plan created: %s (%d steps)", plan.goal, len(plan.steps))
        return plan

    async def reflect(self, plan: Plan, history: list[dict[str, Any]]) -> ReflectResult:
        """基于执行结果反思，决定 continue / replan / finish"""
        latest = history[-1] if history else {}
        latest_summary = ""
        if latest:
            result = latest.get("result")
            if hasattr(result, "summary"):
                latest_summary = result.summary
            elif isinstance(result, dict):
                latest_summary = result.get("summary", str(result))

        prompt = (
            f"原始目标: {plan.goal}\n\n"
            f"当前计划:\n{plan.summary()}\n\n"
            f"最近执行结果:\n{latest_summary}\n\n"
            f"当前信念: {json.dumps(self.belief, ensure_ascii=False)}\n\n"
            f"请决定下一步行动。"
        )

        resp: LLMResponse = await self.llm.chat(
            [
                {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )

        result = self._parse_reflect(resp.content)
        self._update_belief(latest)
        logger.info("Reflect decision: %s - %s", result.decision, result.reasoning)
        return result

    def _parse_plan(self, content: str, fallback_goal: str) -> Plan:
        """从 LLM 响应解析 Plan"""
        data = self._extract_json(content)
        if not data:
            return Plan(
                goal=fallback_goal,
                reasoning="无法解析 LLM 响应，创建默认单步计划",
                steps=[PlanStep(id="1", description=fallback_goal, skill_hint=None)],
            )

        steps = []
        for s in data.get("steps", []):
            steps.append(
                PlanStep(
                    id=s.get("id", str(uuid.uuid4())[:8]),
                    description=s.get("description", ""),
                    skill_hint=s.get("skill_hint"),
                )
            )

        if not steps:
            steps = [PlanStep(id="1", description=fallback_goal)]

        return Plan(
            goal=data.get("goal", fallback_goal),
            reasoning=data.get("reasoning", ""),
            steps=steps,
        )

    def _parse_reflect(self, content: str) -> ReflectResult:
        """从 LLM 响应解析 ReflectResult"""
        data = self._extract_json(content)
        if not data:
            return ReflectResult(decision="continue", reasoning="无法解析响应，默认继续")

        adjustments = None
        if data.get("plan_adjustments"):
            adjustments = [
                PlanStep(
                    id=s.get("id", str(uuid.uuid4())[:8]),
                    description=s.get("description", ""),
                    skill_hint=s.get("skill_hint"),
                )
                for s in data["plan_adjustments"]
            ]

        decision = data.get("decision", "continue")
        if decision not in ("continue", "replan", "finish"):
            decision = "continue"

        return ReflectResult(
            decision=decision,
            reasoning=data.get("reasoning", ""),
            plan_adjustments=adjustments,
        )

    def _update_belief(self, latest_step: dict[str, Any]):
        """根据最近执行结果更新信念状态"""
        step_count = self.belief.get("completed_steps", 0)
        self.belief["completed_steps"] = step_count + 1
        if latest_step:
            result = latest_step.get("result")
            summary = ""
            if hasattr(result, "summary"):
                summary = result.summary
            elif isinstance(result, dict):
                summary = result.get("summary", "")
            self.belief["last_result_summary"] = summary[:200]

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        """从 LLM 文本响应中提取 JSON（兼容 ```json ``` 包裹）"""
        text = text.strip()

        # 尝试提取 ```json ... ``` 块
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()

        # 尝试找到 JSON 对象
        for i, ch in enumerate(text):
            if ch == "{":
                text = text[i:]
                break

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from LLM response: %.200s...", text)
            return None
