# 辅助网络基准测试

> 对比辅助网络单独及组合使用的效果，评估其对学习效率、训练稳定性和运动能力的影响。

测试基于 Go2 Rough 速度跟踪任务，比较 PPO 基线、CSE、RMA、CTS 和 CSE + RMA 五组策略。
基线 actor 使用本体观测历史，critic 使用特权观测。

网络结构与参数配置参考 [CSE][cse]、[RMA][rma] 和 [CTS][cts] 原论文，并适配本项目的 Go2 训练任务。
CSE 估计显式状态，RMA 从观测历史预测特权隐变量，CTS 在不同环境中分别使用教师与学生特征。

## Training

在项目根目录运行。以下命令使用当前默认的 4096 个并行环境、1500 次训练迭代，
随机种子统一为 `42`。各组保持相同的奖励、地形和 PPO 参数，使用 `run_name` 区分运行。
如需调整环境数或训练预算，应对所有对比组使用相同设置。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。
复测时同时记录项目与 Isaac Lab 的 commit、依赖版本及硬件环境。

CSE、RMA、CTS 默认关闭。actor 主干默认读 5 帧。主实验中仅 CTS 组显式设为 1 帧，其 student encoder 仍读 5 帧。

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
    agent.actor.history_length=1 \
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
```

## Testing

训练完成后，让五组策略在相同地形上执行相同的速度指令，比较平移和转向跟踪误差、回合完成率。
将 `xxx` 替换为各组训练目录的时间戳，第一项保留 PPO 基线，用于计算相对改善幅度。RMA 和 CTS 均使用 student 策略。

```bash
runs=(
    logs/rsl_rl/unitree_go2_rough/xxx_baseline
    logs/rsl_rl/unitree_go2_rough/xxx_cse
    logs/rsl_rl/unitree_go2_rough/xxx_rma
    logs/rsl_rl/unitree_go2_rough/xxx_cts
    logs/rsl_rl/unitree_go2_rough/xxx_cse_rma
)
uv run python scripts/benchmark.py --task RobotSkillLab-Velocity-Rough-UnitreeGo2 --runs "${runs[@]}"
```

各策略的汇总指标保存在 `logs/benchmark/<时间戳>/data/summary.csv`。完整测试条件见[策略测试说明](benchmark.md)。

## Ablations

### CTS 的 actor 读当前帧还是最近 5 帧？

CTS 原论文中，共享 actor 的输入是当前一帧本体观测和一个 32 维隐向量。student encoder 读取最近 5 帧本体观测，将运动历史编码成这个隐向量。本实验固定 student encoder 为 5 帧，对比 actor 读当前帧和直接读最近 5 帧的效果。[CTS 论文，表 I、§III-B][cts]

> 本次 Go2 Rough 训练中，采用论文的单帧 actor 后，两项指标均有改善。

- 平均地形等级从 5.39 升至 **6.01**，高于 5 帧 PPO 基线的 5.71。
- 平面速度误差从 0.290 降至 **0.240**，低于 5 帧 PPO 基线的 0.290。

一个可能的原因是，5 帧 actor 已经能直接从连续观测中推断运动状态，因而可能较少利用 student 学到的隐向量。改为单帧后，student 路径上只有隐向量能提供前几帧的信息。这次实验测到了跟踪误差和地形等级的变化，尚未验证 actor 对隐向量的依赖程度。

三组均使用 4096 个环境、随机种子 42，训练 1500 轮。下表取 TensorBoard 第 1450–1499 轮的均值。

| 运行名 | actor 帧数 | CTS student 帧数 | 平均地形等级 ↑ | 平面速度误差 ↓ | 平均回合奖励 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_actor5` | 5 | — | 5.71 | 0.290 | 16.34 |
| `cts_actor5_student5` | 5 | 5 | 5.39 | 0.290 | 22.59 |
| `cts_actor1_student5` | 1 | 5 | 6.01 | 0.240 | 25.17 |

在训练服务器上依次运行三组实验：

```bash
isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 1500 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_rough_cts_history \
    agent.run_name=baseline_actor5 \
    agent.seed=42 \
    agent.actor.history_length=5 \
    agent.actor.cts.enabled=false

isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 1500 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_rough_cts_history \
    agent.run_name=cts_actor5_student5 \
    agent.seed=42 \
    agent.actor.history_length=5 \
    agent.actor.cts.enabled=true \
    agent.actor.cts.history_length=5

isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 1500 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_rough_cts_history \
    agent.run_name=cts_actor1_student5 \
    agent.seed=42 \
    agent.actor.history_length=1 \
    agent.actor.cts.enabled=true \
    agent.actor.cts.history_length=5
```

每个归档目录保存最终模型 `model_1499.pt`、TensorBoard 事件和 `params/agent.yaml`。下载后可将三个运行目录传给 `scripts/benchmark.py --runs` 评测。默认克隆只保留归档的 LFS 指针。
在仓库根目录运行以下命令，按需下载本实验并打开 TensorBoard：

```bash
git lfs pull --include="lab/unitree_go2_rough_cts_history/**" --exclude=""
tensorboard --logdir lab/unitree_go2_rough_cts_history
```

[cse]: https://arxiv.org/abs/2202.05481 "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion"
[rma]: https://arxiv.org/abs/2107.04034 "RMA: Rapid Motor Adaptation for Legged Robots"
[cts]: https://arxiv.org/abs/2405.10830 "CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion"
