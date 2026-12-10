# Commands

> 项目安装、任务运行、策略训练与评测命令。

项目 `v0.1.0` 对应 Isaac Lab `v3.0.0`，默认使用 Newton 物理后端和 RSL-RL。
以下命令均在项目根目录执行，以 Go2 Rough 任务为例；替换 `--task` 可运行其他已注册任务。

## Installation

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git LFS，并准备 Isaac Lab 源码。
`pyproject.toml` 的 `[tool.uv.sources]` 使用相对于项目根目录的源码路径，默认目录关系为：

```text
Home/
├── IsaacLab/
└── xxx/
    └── robot-skill-lab/
```

目录布局不同时，调整 `[tool.uv.sources]` 中的 Isaac Lab 路径。

```bash
# 下载机器人模型和运动数据
git lfs install
git lfs pull

# 安装依赖并创建 .venv
uv sync

# 生成编辑器配置
uv run isaaclab --editor
```

`uv sync` 会同时以可编辑模式安装本项目，并注册 `isaaclab.tasks` 入口，让 Isaac Lab 自动发现项目任务。

如果服务器已经准备好 Isaac Lab Python 环境，在该环境中安装本项目即可：

```bash
# 激活已有环境后，在项目根目录执行（项目包注册信息更新也需重新安装）
python -m pip install -e . --no-deps

# 确认项目任务已注册
isaaclab list_envs
```

## Environments

查询任务及可用的物理后端预设：

```bash
uv run isaaclab list_envs --show_presets
```

使用零动作或随机动作运行环境：

```bash
uv run isaaclab zero_agent \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 16 \
    --viz newton
uv run isaaclab random_agent \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 16 \
    --viz newton
```

任务实现说明见 [Velocity](tasks/velocity.md) 和 [DeepMimic](tasks/deepmimic.md)。

## Training

训练 Go2 速度跟踪策略：

```bash
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2
```

通过 `--num_envs` 和 `--max_iterations` 设置并行环境数量和训练迭代次数：

```bash
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 5000
```

训练 G1 参考运动跟踪策略：

```bash
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-DeepMimic-G1
```

训练结果保存至 `logs/rsl_rl/<experiment_name>/<时间戳及运行名称>/`，包含 checkpoint、训练配置和日志。

## Play

加载最新 checkpoint，使用 32 个环境回放：

```bash
uv run isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --checkpoint latest \
    --num_envs 32 \
    --viz newton
```

也可通过 `--checkpoint` 指定训练目录或具体的 `model_<迭代数>.pt` 文件：

```bash
uv run isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --checkpoint logs/rsl_rl/unitree_go2_rough/xxx_baseline \
    --num_envs 32 \
    --viz newton
```

用手柄或键盘回放：

```bash
uv run python scripts/play_gamepad.py \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --checkpoint latest
```

- 键盘和手柄都可随时接管：按下控制键或重新拨动摇杆即可切换。左摇杆控制移动，右摇杆控制转向。
- 在 Newton 窗口按住 `I/K` 前进或后退，`J/L` 向左或向右横移，`U/O` 左转或右转。松键后对应速度归零。
- 视角默认跟随机器人。按住鼠标左键拖动可环绕观察，滚轮缩放。
- 右键双击某个部件可切换跟踪目标。
- 点击 `Reset Episode` 手动重置。

## Benchmark

使用 `scripts/benchmark.py` 对多个训练模型进行速度跟踪评测，第一个训练目录作为基准：

在 IDE 中多选训练目录，复制相对路径后，可将多行路径直接粘贴到下面的目录列表中，无需添加行尾反斜杠。

Bash：

```bash
runs=(
    logs/rsl_rl/unitree_go2_rough/xxx_baseline
    logs/rsl_rl/unitree_go2_rough/xxx_model_a
)
uv run python scripts/benchmark.py \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --runs "${runs[@]}"
```

Fish：

```fish
set runs (string split --no-empty \n '
logs/rsl_rl/unitree_go2_rough/xxx_baseline
logs/rsl_rl/unitree_go2_rough/xxx_model_a
')

uv run python scripts/benchmark.py \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --runs $runs
```

结果保存至 `logs/benchmark/<时间戳>/`。测试条件及输出文件见 [Benchmark](lab/benchmark.md)。

## Development

运行现有测试和代码检查：

```bash
uv run pytest
uv run ruff check .
```

安装提交钩子：

```bash
uv run pre-commit install
```

检查暂存区文件：

```bash
uv run pre-commit run
```
