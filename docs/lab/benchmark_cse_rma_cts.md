# 辅助网络基准测试

> 对比辅助网络单独及组合使用的效果，评估其对学习效率、训练稳定性和运动能力的影响。

测试基于 Go2 Rough 速度跟踪任务，包含关闭全部辅助网络的基线，以及 CSE、RMA、CTS 的单独与组合配置。
基线 actor 使用本体观测历史，critic 使用特权观测。

网络结构与参数配置参考 [CSE][cse]、[RMA][rma] 和 [CTS][cts] 原论文，并适配本项目的 Go2 训练任务。
CSE 估计显式状态，RMA 从观测历史预测特权隐变量，CTS 在不同环境中分别使用教师与学生特征。

## command

在项目根目录运行。以下命令使用当前默认的 4096 个并行环境、1500 次训练迭代，
随机种子统一为 `42`。各组保持相同的奖励、地形和 PPO 参数，使用 `run_name` 区分运行。
如需调整环境数或训练预算，应对所有对比组使用相同设置。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。
复测时同时记录项目与 Isaac Lab 的 commit、依赖版本及硬件环境。

CSE、RMA、CTS 默认关闭。每条命令启动独立训练，只需显式开启所需模块。

```bash
# baseline
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline

# cse
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=cse \
    agent.actor.cse.enabled=true

# rma
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=rma \
    agent.actor.rma.enabled=true

# cts
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=cts \
    agent.actor.cts.enabled=true

# cse_rma
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=cse_rma \
    agent.actor.cse.enabled=true \
    agent.actor.rma.enabled=true

# cse_cts
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=cse_cts \
    agent.actor.cse.enabled=true \
    agent.actor.cts.enabled=true

# rma_cts
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=rma_cts \
    agent.actor.rma.enabled=true \
    agent.actor.cts.enabled=true

# cse_rma_cts
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=cse_rma_cts \
    agent.actor.cse.enabled=true \
    agent.actor.rma.enabled=true \
    agent.actor.cts.enabled=true
```

## Benchmark

使用训练目录的相对或绝对路径指定模型，脚本加载各目录中编号最大的 checkpoint。
网络配置取自各自的 `params/agent.yaml`，环境配置统一使用当前注册任务。

```bash
runs=(
    logs/rsl_rl/unitree_go2_rough/xxx_baseline
    logs/rsl_rl/unitree_go2_rough/xxx_cse
    logs/rsl_rl/unitree_go2_rough/xxx_rma
    logs/rsl_rl/unitree_go2_rough/xxx_cts
    logs/rsl_rl/unitree_go2_rough/xxx_cse_rma
    logs/rsl_rl/unitree_go2_rough/xxx_cse_cts
    logs/rsl_rl/unitree_go2_rough/xxx_rma_cts
    logs/rsl_rl/unitree_go2_rough/xxx_cse_rma_cts
)
uv run python scripts/benchmark.py --task RobotSkillLab-Velocity-Rough-UnitreeGo2 --runs "${runs[@]}"
```

- 模型组合：baseline、CSE、RMA、CTS、CSE+RMA、CSE+CTS、RMA+CTS、CSE+RMA+CTS。示例中的 `xxx` 替换为实际训练目录的时间戳。
- 对比方式：各模型在同一个仿真实例中运行，第一个传入目录作为基准；RMA、CTS 使用学生推理路径。

测试条件、数据记录与输出文件见[基准测试说明](benchmark.md)。

[cse]: https://arxiv.org/abs/2202.05481 "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion"
[rma]: https://arxiv.org/abs/2107.04034 "RMA: Rapid Motor Adaptation for Legged Robots"
[cts]: https://arxiv.org/abs/2405.10830 "CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion"
