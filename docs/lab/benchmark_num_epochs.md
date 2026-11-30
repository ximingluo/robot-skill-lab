# PPO 训练轮次基准测试

> 在相同采样量与网络配置下比较 PPO 训练轮次，评估样本重复利用次数对学习效果与计算开销的影响。

测试基于 Go2 Rough 速度跟踪任务，关闭 CSE、RMA、CTS 和地形编码分支。
Actor 使用本体观测历史，critic 使用特权观测；两者均采用默认的 `[512, 256, 128]` 隐藏层配置。
PPO 的 `num_learning_epochs` 分别设置为 1、2、3、4、5 和 10，共 6 组。

| PPO 训练轮次 | 每次迭代的梯度更新次数 | 1500 次迭代的梯度更新次数 |
| --- | --- | --- |
| 1 | 4 | 6000 |
| 2 | 8 | 12000 |
| 3 | 12 | 18000 |
| 4 | 16 | 24000 |
| 5 | 20 | 30000 |
| 10 | 40 | 60000 |

各组使用 4096 个并行环境，每环境每次迭代采样 24 步，每次迭代共采样 98304 步。
PPO 固定使用 4 个 mini-batch，每个 mini-batch 包含 24576 个样本。
一个训练轮次会遍历一次完整 rollout，因此每次迭代的梯度更新次数为
`num_learning_epochs × num_mini_batches`。

固定 1500 次迭代后，各组的累计采样量均为 147456000 步，但样本重复利用次数与梯度更新次数不同。
比较结果时同时查看学习曲线、最终策略表现、更新耗时、训练总耗时、显存峰值和近似 KL 散度，避免只按迭代次数判断收益。

## command

在项目根目录运行。以下命令统一使用 4096 个并行环境、1500 次训练迭代，随机种子为 `42`。
各组保持相同的观测、网络、奖励、地形和其他 PPO 参数，仅调整 `num_learning_epochs`，使用 `run_name` 区分运行。
按顺序单独运行各组，避免同时训练争用 GPU 资源。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。

```bash
# 1 learning epoch
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=1 \
    agent.run_name=baseline_epochs_1

# 2 learning epochs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=2 \
    agent.run_name=baseline_epochs_2

# 3 learning epochs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=3 \
    agent.run_name=baseline_epochs_3

# 4 learning epochs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=4 \
    agent.run_name=baseline_epochs_4

# 5 learning epochs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=5 \
    agent.run_name=baseline_epochs_5

# 10 learning epochs
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --num_envs 4096 \
    --max_iterations 1500 \
    agent.seed=42 \
    agent.algorithm.num_learning_epochs=10 \
    agent.run_name=baseline_epochs_10
```
