"""CLI 入口"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click

# 确保 src 在 Python path 中
src_dir = str(Path(__file__).parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from utils import setup_logging


@click.group()
def cli():
    """AI Worker -- 轻量 AI 工具箱"""
    pass


@cli.command()
@click.argument("query")
@click.option("--settings", default="config/settings.yaml", help="配置文件路径")
@click.option("--skills-dir", default="config/skills", help="Skills 目录路径")
@click.option("--log-level", default="INFO", help="日志级别")
def run(query: str, settings: str, skills_dir: str, log_level: str):
    """执行一个查询任务"""
    setup_logging(log_level)

    from agent import Agent

    agent = Agent(settings_path=settings, skills_dir=skills_dir)
    result = asyncio.run(agent.run(query))

    click.echo("\n" + "=" * 60)
    click.echo("最终输出:")
    click.echo("=" * 60)
    click.echo(result)


@cli.command()
@click.option("--host", default="0.0.0.0", help="监听地址")
@click.option("--port", default=8000, type=int, help="监听端口")
@click.option("--settings", default="config/settings.yaml", help="配置文件路径")
@click.option("--skills-dir", default="config/skills", help="Skills 目录路径")
@click.option("--log-level", default="INFO", help="日志级别")
def serve(host: str, port: int, settings: str, skills_dir: str, log_level: str):
    """启动 HTTP API 服务"""
    setup_logging(log_level)

    from api import start_server

    click.echo(f"Starting AI Worker API on {host}:{port}")
    start_server(host=host, port=port, settings_path=settings, skills_dir=skills_dir)


@cli.command()
@click.option("--skills-dir", default="config/skills", help="Skills 目录路径")
def list_skills(skills_dir: str):
    """列出所有已配置的 Skills"""
    setup_logging("WARNING")

    from skills.registry import SkillRegistry
    from utils import load_yaml

    skills_path = Path(skills_dir)
    if not skills_path.is_dir():
        click.echo(f"Skills 目录不存在: {skills_dir}")
        return

    click.echo("已配置的 Skills:")
    click.echo("-" * 40)
    for yaml_file in sorted(skills_path.glob("*.yaml")):
        d = load_yaml(yaml_file)
        skill_type = d.get("type", "unknown")
        name = d.get("name", yaml_file.stem)
        desc = d.get("description", "")
        type_label = "📝 prompt" if skill_type == "prompt" else "⚙️  code"
        click.echo(f"  {type_label}  {name}: {desc}")


if __name__ == "__main__":
    cli()
