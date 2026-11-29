# Robot Skill Lab

基于 Isaac Lab 的机器人技能学习研究项目，面向四足、轮足和人形机器人的移动、平衡与特技。

当前版本 `v0.1.0` 对应 Isaac Lab `v3.0.0`。

## 安装

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在项目根目录执行：

```bash
# 安装项目依赖并创建虚拟环境
uv sync

# 生成编辑器配置，包括 pyrightconfig.json
uv run isaaclab --editor
```

Isaac Lab 使用 `pyproject.toml` 中 `[tool.uv.sources]` 指定的本地源码路径；目录不同时请先调整。

任务运行、训练、回放与评测命令见 [Commands](docs/commands.md)。
