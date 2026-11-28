# 地形编码基准测试

> 在相同地形观测下比较编码方式，区分地形信息本身与编码结构带来的收益。

测试基于 Go2 Rough 速度跟踪任务，包含盲走基线与 MLP、CNN、AME 三种地形编码配置。
感知组使用相同的仿真真值高程图，暂不涉及雷达、相机或在线建图。
AME 的网络结构与参数配置参考 [原论文][ame]，并适配本项目的 Go2 训练任务。

地图覆盖 `1.6 × 1.0 m`，采样间隔为 `0.1 m`，以 yaw 对齐的 `11 × 17 × 1` 单通道相对高度网格输入策略。
高度值为基座高度减去地面高度，再减去 `0.5 m` 偏置，并裁剪到 `[-1, 1]`。
所有组均关闭 CSE、RMA、CTS，critic 使用相同的特权观测。

| 配置 | Actor 的地形输入 | 对比目的 |
| --- | --- | --- |
| Blind | 无 | 无地形感知的基线 |
| MLP | 高度网格展平后输入 MLP | 地形信息本身的收益 |
| CNN | 相同网格经卷积编码 | 局部空间特征的作用 |
| AME | 高度局部特征与 XY、处理后的高度拼接，由本体状态查询 | 状态条件注意力的作用 |

## command

在项目根目录运行。以下命令使用当前默认的 4096 个并行环境、1500 次训练迭代，
随机种子统一为 `42`。各组保持相同的奖励、地形和 PPO 参数，使用 `run_name` 区分运行。
如需调整环境数或训练预算，应对所有对比组使用相同设置。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。
复测时同时记录项目与 Isaac Lab 的 commit、依赖版本及硬件环境。

盲走基线使用 Rough 任务；其余三组使用继承自 Rough 的 Vision 任务。
Vision 默认选择 AME，通过 `agent.actor.input_branches.terrain.type` 切换编码器，
编码器根据 `type` 自动选择观测：MLP、CNN 使用 `height_map`；AME 使用 `terrain`，额外保留 XY。
三种编码器使用相同的相对高度处理，输出维度均为 64。

```bash
# blind
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=vision_blind

# mlp
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Vision-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=vision_mlp \
    agent.actor.input_branches.terrain.type=mlp

# cnn
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Vision-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=vision_cnn \
    agent.actor.input_branches.terrain.type=cnn

# ame
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Vision-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=vision_ame \
    agent.actor.input_branches.terrain.type=ame
```

[ame]: https://arxiv.org/abs/2506.09588 "Attention-Based Map Encoding for Learning Generalized Legged Locomotion"
