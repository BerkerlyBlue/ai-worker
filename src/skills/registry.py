"""SkillRegistry：扫描 config/skills/ 目录，加载注册所有 Skill"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

from models import SkillResult
from skills.prompt_skill import PromptSkill
from utils import load_yaml

logger = logging.getLogger(__name__)


class SkillRegistry:
    """统一管理 prompt 型和 code 型 Skill"""

    def __init__(self):
        self._skills: dict[str, Any] = {}

    def load_from_directory(self, skills_dir: str, llm: Any):
        """扫描目录下所有 .yaml 文件，按 type 创建对应 Skill 实例"""
        skills_path = Path(skills_dir)
        if not skills_path.is_dir():
            logger.warning("Skills directory not found: %s", skills_dir)
            return

        for yaml_file in sorted(skills_path.glob("*.yaml")):
            try:
                self._load_single(yaml_file, llm)
            except Exception:
                logger.exception("Failed to load skill from %s", yaml_file)

        logger.info("Loaded %d skills: %s", len(self._skills), list(self._skills.keys()))

    def _load_single(self, yaml_file: Path, llm: Any):
        """加载单个 Skill 定义文件"""
        d = load_yaml(yaml_file)
        skill_type = d.get("type", "")
        name = d.get("name", yaml_file.stem)

        if skill_type == "prompt":
            skill = PromptSkill(
                name=name,
                description=d.get("description", ""),
                parameters=d.get("parameters", {}),
                prompt_template=d.get("prompt", ""),
                llm=llm,
            )
        elif skill_type == "code":
            module_path = d["module"]
            class_name = d["class"]
            config = d.get("config", {})

            mod = importlib.import_module(module_path)
            cls = getattr(mod, class_name)
            skill = cls(**config)
        else:
            logger.warning("Unknown skill type '%s' in %s, skipping", skill_type, yaml_file)
            return

        self._skills[skill.name] = skill
        logger.debug("Registered skill: %s (%s)", skill.name, skill_type)

    def get(self, name: str) -> Any:
        if name not in self._skills:
            raise KeyError(f"Skill '{name}' not found. Available: {list(self._skills.keys())}")
        return self._skills[name]

    async def execute(self, name: str, params: dict[str, Any]) -> SkillResult:
        """执行指定 Skill"""
        skill = self.get(name)
        return await skill.run(params)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """所有 Skill 的 JSON Schema 列表（用于 LLM tool_call）"""
        return [s.to_tool_schema() for s in self._skills.values()]

    def descriptions_text(self) -> str:
        """所有 Skill 的文本描述（用于 Planner prompt）"""
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())

    @property
    def skill_names(self) -> list[str]:
        return list(self._skills.keys())
