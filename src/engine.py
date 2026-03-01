"""Engine：ReAct 循环 -- Think -> Act -> Reflect，直到完成或达到上限"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from models import LLMResponse, Plan, PlanStep, SkillResult, ThoughtResult

logger = logging.getLogger(__name__)

THINK_SYSTEM_PROMPT = """\
你是一个任务执行器。根据当前计划和步骤，选择合适的工具并确定参数。

你需要返回严格的 JSON 格式：
```json
{
  "analysis": "对当前状态的简短分析",
  "chosen_skill": "要使用的工具名称",
  "skill_params": {"param1": "value1"}
}
```

注意：
- chosen_skill 必须是可用工具列表中的一个
- skill_params 必须符合该工具的参数定义
"""

SYNTHESIZE_SYSTEM_PROMPT = """\
你是一个结果整合器。根据任务目标和所有执行结果，生成最终的完整回答。
回答要结构清晰、内容完整、语言流畅。
"""


class Engine:
    """ReAct 执行引擎"""

    def __init__(
        self,
        llm: Any,
        skills: Any,
        planner: Any,
        max_steps: int = 15,
        on_step: Callable[..., Any] | None = None,
    ):
        self.llm = llm
        self.skills = skills
        self.planner = planner
        self.max_steps = max_steps
        self.on_step = on_step

    async def run(
        self, plan: Plan, history: list[dict[str, Any]] | None = None
    ) -> tuple[Plan, list[dict[str, Any]], str]:
        """
        执行 ReAct 循环。

        返回: (最终 plan, 执行历史, 最终输出文本)
        """
        history = history or []

        for step_idx in range(self.max_steps):
            step = plan.next_pending()
            if not step:
                break

            step.status = "in_progress"
            logger.info("[Step %d] %s", step_idx + 1, step.description)

            # === THINK ===
            thought = await self._think(plan, history, step)
            logger.info(
                "  Think: skill=%s, params=%s",
                thought.chosen_skill,
                thought.skill_params,
            )

            # === ACT ===
            try:
                result = await self.skills.execute(thought.chosen_skill, thought.skill_params)
            except KeyError:
                result = SkillResult(
                    success=False,
                    output=None,
                    summary=f"未知 Skill: {thought.chosen_skill}",
                )
            result = self._truncate(result)
            logger.info("  Result: success=%s, summary=%.100s", result.success, result.summary)

            # 更新步骤状态
            step.status = "completed" if result.success else "failed"
            step.result_summary = result.summary
            history.append(
                {
                    "step_id": step.id,
                    "step_desc": step.description,
                    "thought": thought,
                    "result": result,
                }
            )

            # 回调钩子
            if self.on_step:
                self.on_step(step_idx, step, thought, result)

            # === REFLECT ===
            reflect = await self.planner.reflect(plan, history)

            if reflect.decision == "replan" and reflect.plan_adjustments:
                plan = self._merge_adjustments(plan, reflect.plan_adjustments)
                plan.revision_count += 1
                logger.info("  Replan: added %d steps", len(reflect.plan_adjustments))
            elif reflect.decision == "finish":
                logger.info("  Reflect: FINISH")
                break
            else:
                logger.info("  Reflect: CONTINUE")

        final_output = await self._synthesize(plan, history)
        return plan, history, final_output

    async def _think(
        self, plan: Plan, history: list[dict[str, Any]], current_step: PlanStep
    ) -> ThoughtResult:
        """思考阶段：分析当前状态，选择 Skill 和参数"""
        context_msgs = self._build_context(plan, history)

        prompt = (
            f"当前步骤: [{current_step.id}] {current_step.description}\n"
            f"建议工具: {current_step.skill_hint or '无'}\n\n"
            f"可用工具:\n{self.skills.descriptions_text()}\n\n"
            f"可用工具的参数定义:\n{json.dumps(self.skills.tool_schemas(), ensure_ascii=False, indent=2)}\n\n"
            f"请选择工具并确定参数。"
        )

        context_msgs.append({"role": "user", "content": prompt})

        resp: LLMResponse = await self.llm.chat(
            [{"role": "system", "content": THINK_SYSTEM_PROMPT}] + context_msgs,
            temperature=0.3,
        )

        return self._parse_thought(resp.content, current_step)

    async def _synthesize(self, plan: Plan, history: list[dict[str, Any]]) -> str:
        """合成最终输出"""
        results_text = []
        for h in history:
            result = h.get("result")
            summary = ""
            if hasattr(result, "summary"):
                summary = result.summary
            elif isinstance(result, dict):
                summary = result.get("summary", "")
            results_text.append(f"[{h.get('step_id')}] {h.get('step_desc', '')}: {summary}")

        prompt = (
            f"任务目标: {plan.goal}\n\n"
            f"执行结果:\n" + "\n".join(results_text) + "\n\n"
            f"请根据以上结果，生成完整的最终回答。"
        )

        resp: LLMResponse = await self.llm.chat(
            [
                {"role": "system", "content": SYNTHESIZE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
        )
        return resp.content

    def _build_context(self, plan: Plan, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """构建上下文：当前计划 + 最近 3 步详细 + 更早的摘要"""
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": f"当前计划:\n{plan.summary()}"},
        ]

        if len(history) > 3:
            early_summaries = []
            for h in history[:-3]:
                result = h.get("result")
                s = ""
                if hasattr(result, "summary"):
                    s = result.summary
                elif isinstance(result, dict):
                    s = result.get("summary", "")
                early_summaries.append(f"[{h.get('step_id')}] {s[:100]}")
            msgs.append(
                {"role": "system", "content": f"早期步骤摘要:\n" + "\n".join(early_summaries)}
            )

        for h in history[-3:]:
            result = h.get("result")
            summary = ""
            if hasattr(result, "summary"):
                summary = result.summary
            elif isinstance(result, dict):
                summary = result.get("summary", "")
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"[{h.get('step_id')}] {h.get('step_desc', '')}: {summary}",
                }
            )

        return msgs

    def _parse_thought(self, content: str, step: PlanStep) -> ThoughtResult:
        """解析 LLM 思考输出"""
        data = self._extract_json(content)
        if data:
            return ThoughtResult(
                analysis=data.get("analysis", ""),
                chosen_skill=data.get("chosen_skill", step.skill_hint or ""),
                skill_params=data.get("skill_params", {}),
            )
        # 降级：使用步骤提示的 skill
        return ThoughtResult(
            analysis="无法解析 LLM 输出，使用默认 skill",
            chosen_skill=step.skill_hint or "",
            skill_params={},
        )

    @staticmethod
    def _merge_adjustments(plan: Plan, adjustments: list[PlanStep]) -> Plan:
        """将新步骤追加到当前计划未完成部分之后"""
        new_steps = list(plan.steps) + adjustments
        return Plan(
            goal=plan.goal,
            reasoning=plan.reasoning,
            steps=new_steps,
            revision_count=plan.revision_count,
        )

    @staticmethod
    def _truncate(result: SkillResult, max_len: int = 2000) -> SkillResult:
        """上下文保护：截断过大的输出"""
        output_str = str(result.output)
        if len(output_str) > max_len:
            result.output = output_str[:max_len] + "...(截断)"
        return result

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        """从文本中提取 JSON"""
        text = text.strip()
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()

        for i, ch in enumerate(text):
            if ch == "{":
                text = text[i:]
                break

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
