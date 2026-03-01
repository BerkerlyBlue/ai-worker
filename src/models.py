"""数据模型：Plan、Skill 结果、思考/反思结构"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    """计划中的单个步骤"""

    id: str
    description: str
    status: str = "pending"  # pending / in_progress / completed / failed
    skill_hint: str | None = None
    result_summary: str | None = None


class Plan(BaseModel):
    """执行计划"""

    goal: str
    reasoning: str
    steps: list[PlanStep]
    revision_count: int = 0

    def next_pending(self) -> PlanStep | None:
        for step in self.steps:
            if step.status == "pending":
                return step
        return None

    def has_pending(self) -> bool:
        return any(s.status == "pending" for s in self.steps)

    def summary(self) -> str:
        lines = [f"目标: {self.goal}"]
        for s in self.steps:
            mark = {"pending": "○", "in_progress": "◉", "completed": "✓", "failed": "✗"}.get(
                s.status, "?"
            )
            lines.append(f"  {mark} [{s.id}] {s.description}")
        return "\n".join(lines)


class ThoughtResult(BaseModel):
    """思考阶段的输出"""

    analysis: str
    chosen_skill: str
    skill_params: dict[str, Any] = Field(default_factory=dict)


class SkillResult(BaseModel):
    """Skill 执行结果"""

    success: bool
    output: Any = None
    summary: str = ""


class ReflectResult(BaseModel):
    """反思阶段的输出"""

    decision: str  # continue / replan / finish
    reasoning: str
    plan_adjustments: list[PlanStep] | None = None


class LLMResponse(BaseModel):
    """LLM 调用返回"""

    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
