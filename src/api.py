"""HTTP API：通过接口传入 query 执行任务"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

# 确保 src 在 Python path 中
src_dir = str(Path(__file__).parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from utils import setup_logging

logger = logging.getLogger(__name__)

# 全局 Agent 实例（启动时初始化）
_agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时初始化 Agent"""
    global _agent
    setup_logging("INFO")

    from agent import Agent

    _agent = Agent(
        settings_path=app.state.settings_path,
        skills_dir=app.state.skills_dir,
    )
    logger.info("Agent initialized, skills: %s", _agent.skills.skill_names)
    yield
    # 关闭时清理
    if _agent and hasattr(_agent, "llm"):
        await _agent.llm.close()


app = FastAPI(
    title="AI Worker",
    description="轻量 AI 工具箱 -- ReAct-Plan 循环驱动",
    version="0.1.0",
    lifespan=lifespan,
)

# 默认配置路径，可在启动时覆盖
app.state.settings_path = "config/settings.yaml"
app.state.skills_dir = "config/skills"


# ---- 请求/响应模型 ----


class QueryRequest(BaseModel):
    query: str = Field(description="用户查询/指令")


class QueryResponse(BaseModel):
    success: bool
    output: str = ""
    plan_summary: str = ""
    steps_executed: int = 0
    error: str = ""


class SkillInfo(BaseModel):
    name: str
    type: str
    description: str


# ---- 接口 ----


@app.post("/api/run", response_model=QueryResponse)
async def run_query(req: QueryRequest):
    """执行用户 query，返回最终结果"""
    if not _agent:
        return QueryResponse(success=False, error="Agent 未初始化")

    try:
        plan = await _agent.planner.create_plan(req.query)
        plan, history, output = await _agent.engine.run(plan)

        return QueryResponse(
            success=True,
            output=output,
            plan_summary=plan.summary(),
            steps_executed=len(history),
        )
    except Exception as e:
        logger.exception("Error running query: %s", req.query)
        return QueryResponse(success=False, error=str(e))


@app.get("/api/skills", response_model=list[SkillInfo])
async def list_skills():
    """列出所有已加载的 Skills"""
    if not _agent:
        return []

    result = []
    for s in _agent.skills._skills.values():
        skill_type = "prompt" if hasattr(s, "prompt_template") else "code"
        result.append(SkillInfo(name=s.name, type=skill_type, description=s.description))
    return result


@app.get("/api/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "skills_loaded": len(_agent.skills._skills) if _agent else 0,
    }


def start_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    settings_path: str = "config/settings.yaml",
    skills_dir: str = "config/skills",
):
    """启动 API 服务"""
    import uvicorn

    app.state.settings_path = settings_path
    app.state.skills_dir = skills_dir
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
