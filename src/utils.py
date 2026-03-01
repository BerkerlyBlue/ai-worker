"""工具函数：配置加载、环境变量替换、日志设置"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> Any:
    """加载 YAML 文件并替换 ${VAR:default} 形式的环境变量引用"""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    resolved = _resolve_env_vars(raw)
    return yaml.safe_load(resolved)


def _resolve_env_vars(text: str) -> str:
    """替换 ${VAR_NAME:default_value} 或 ${VAR_NAME} 为环境变量值"""
    pattern = re.compile(r"\$\{([^}]+)\}")

    def replacer(match: re.Match) -> str:
        expr = match.group(1)
        if ":" in expr:
            var_name, default = expr.split(":", 1)
            return os.environ.get(var_name.strip(), default.strip())
        return os.environ.get(expr.strip(), "")

    return pattern.sub(replacer, text)


def load_config(settings_path: str = "config/settings.yaml") -> dict[str, Any]:
    """加载全局配置"""
    return load_yaml(settings_path) or {}


def setup_logging(level: str = "INFO"):
    """配置日志格式"""
    try:
        from rich.logging import RichHandler

        handler = RichHandler(rich_tracebacks=True, show_path=False)
    except ImportError:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=[handler])
