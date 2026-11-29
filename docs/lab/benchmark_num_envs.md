# 并行环境数量基准测试

> 在相同网络与 PPO 参数下比较并行环境数量，评估其对学习效果、训练吞吐与计算开销的影响。

测试基于 Go2 Rough 速度跟踪任务，关闭 CSE、RMA、CTS 和地形编码分支。
Actor 使用本体观测历史，critic 使用特权观测；两者均采用默认的 `[512, 256, 128]` 隐藏层配置。
环境数量从 64 开始逐次翻倍至 4096，再以 2048 为步长增加至 `4096 × 3 = 12288`，共 11 组。

| 并行环境数 | 每次迭代采样量 | PPO mini-batch 大小 |
| --- | --- | --- |
| 64 | 1536 | 384 |
| 128 | 3072 | 768 |
| 256 | 6144 | 1536 |
| 512 | 12288 | 3072 |
| 1024 | 24576 | 6144 |
| 2048 | 49152 | 12288 |
| 4096 | 98304 | 24576 |
| 6144 | 147456 | 36864 |
| 8192 | 196608 | 49152 |
| 10240 | 245760 | 61440 |
| 12288 | 294912 | 73728 |

各组固定每环境每次迭代采样 24 步，PPO 使用 4 个 mini-batch。
每次迭代采样量为 `num_envs × 24`，mini-batch 大小为 `num_envs × 24 / 4`。
因此，固定迭代次数时，各组总采样量不同，mini-batch 大小也随环境数量变化。
比较学习曲线时同时查看迭代次数、累计采样量与实际训练耗时，记录训练吞吐、采样耗时、更新耗时及显存峰值。

## command

在项目根目录运行。以下命令统一使用 1500 次训练迭代，随机种子为 `42`。
各组保持相同的观测、网络、奖励、地形和 PPO 参数，仅调整环境数量，使用 `run_name` 区分运行。
按顺序单独运行各组，避免同时训练争用 GPU 资源。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。

```bash
# 64 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 64 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_64

# 128 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 128 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_128

# 256 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 256 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_256

# 512 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 512 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_512

# 1024 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 1024 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_1024

# 2048 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 2048 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_2048

# 4096 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_4096

# 6144 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 6144 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_6144

# 8192 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 8192 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_8192

# 10240 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 10240 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_10240

# 12288 envs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 12288 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.run_name=baseline_envs_12288
```
