# AI Worker

轻量 AI 工具箱框架，基于 ReAct-Plan 循环模式。

## 特性

- **ReAct-Plan 循环**: 规划 -> 思考 -> 执行 -> 反思 -> 按需重规划
- **两类 Skill 并存**:
  - **prompt 型**: 纯 YAML 配置，零代码扩展
  - **code 型**: Python 实现，适合调用外部 API
- **配置驱动**: 每个 Skill 一个 YAML 文件，增删即生效
- **LLM 无关**: 支持任何 OpenAI 兼容 API

## 快速开始

```bash
# 安装依赖
pip install -e .

# 配置 LLM
export LLM_BASE_URL="https://your-api/v1"
export LLM_API_KEY="your-key"

# 运行
ai-worker run "我希望了解最近AI前沿知识"
```

## 扩展 Skill

### 添加 prompt 型 Skill

在 `config/skills/` 下新建 YAML 文件：

```yaml
name: my_skill
type: prompt
description: "我的自定义技能"
parameters:
  input_text:
    type: string
    description: "输入文本"
prompt: |
  请处理以下内容：
  {input_text}
```

### 添加 code 型 Skill

1. 在 `src/skills/builtin/` 下编写继承 `BaseCodeSkill` 的 Python 类
2. 在 `config/skills/` 下添加 YAML 声明文件
