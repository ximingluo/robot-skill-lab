# 辅助网络基准测试

> 比较不同辅助网络对 Go2 速度跟踪的影响，区分训练表现和最终策略的跟踪能力。

测试基于 Go2 Rough 速度跟踪任务，包含 PPO 基线与 CSE、RMA、CTS、CSE + RMA 四种辅助网络配置。
网络结构与参数配置参考 [CSE][cse]、[RMA][rma] 和 [CTS][cts] 原论文，并适配本项目的 Go2 训练任务。

各组 critic 使用相同的特权观测。推理时，actor 和辅助网络只读取本体观测历史。
隐变量括号中的帧数表示 Student 编码器使用的本体观测历史长度。

| 配置 | Actor 输入 | 对比目的 |
| --- | --- | --- |
| PPO | 本体观测（5 帧） | 盲走基线 |
| CSE | 本体观测（5 帧）+ 估计线速度 | 显式状态估计 |
| RMA | 本体观测（5 帧）+ 隐变量（25 帧） | 两阶段隐变量学习 |
| CTS | 本体观测（1 帧）+ 隐变量（5 帧） | 并行师生训练 |
| CSE + RMA | 本体观测（5 帧）+ 估计线速度 + 隐变量（25 帧） | 显式与隐式估计的组合 |

## command

在项目根目录运行。CSE、RMA、CTS 默认关闭，通过 `agent.run_name` 区分各组实验。
各组使用 4096 个并行环境，随机种子为 `42`。基线、CSE 和 CTS 训练 1500 轮。
RMA 和 CSE + RMA 各比较两种训练预算，前 1000 或 1500 轮用 PPO 训练 Teacher，
随后冻结策略，用 500 轮训练 Student。运行名中的 `_2000` 表示总轮次。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。
复测时同时记录项目与 Isaac Lab 的 commit、依赖版本及硬件环境。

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
    --max_iterations 1500 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=rma \
    agent.actor.rma.enabled=true \
    agent.actor.rma.teacher_iterations=1000

# rma_2000
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=rma_2000 \
    agent.actor.rma.enabled=true \
    agent.actor.rma.teacher_iterations=1500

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
    --max_iterations 1500 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=cse_rma \
    agent.actor.cse.enabled=true \
    agent.actor.rma.enabled=true \
    agent.actor.rma.teacher_iterations=1000

# cse_rma_2000
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --max_iterations 2000 \
    agent.algorithm.class_name=rslab_rl.rsl_rl.algorithms.ppo_rma:RMAPPO \
    agent.seed=42 \
    agent.run_name=cse_rma_2000 \
    agent.actor.cse.enabled=true \
    agent.actor.rma.enabled=true \
    agent.actor.rma.teacher_iterations=1500
```

## Results

下表取各组 TensorBoard 最后 50 轮的均值。1500 轮实验取第 1450–1499 轮，2000 轮实验取第 1950–1999 轮。
RMA 组此时均由 Student 控制。CTS 的训练指标汇总了 75% 的 Teacher 环境和 25% 的 Student 环境。

| 运行名 | 平均地形等级 ↑ | 平面速度误差 ↓ | 转向速度误差 ↓ | 平均回合奖励 ↑ |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 5.88 | 0.274 | 0.249 | 17.45 |
| `cse` | **6.03** | **0.230** | 0.248 | 19.50 |
| `rma` | 5.59 | 0.307 | 0.267 | 15.04 |
| `cts` | 5.95 | 0.250 | **0.187** | **24.15** |
| `cse_rma` | 5.91 | 0.277 | 0.264 | 16.58 |
| `rma_2000` | 5.89 | 0.296 | 0.253 | 16.46 |
| `cse_rma_2000` | 5.92 | 0.234 | 0.244 | 19.34 |

两组 RMA 实验均固定蒸馏 500 轮，对比 Teacher 训练 1000 轮和 1500 轮的结果。

- **纯 RMA** 的平面速度误差从 0.307 降至 0.296，仍高于基线的 0.274。
- **CSE + RMA** 的平面速度误差从 0.277 降至 0.234，接近单独使用 CSE 的 0.230。
- **蒸馏损失**衡量 Student 对 Teacher 隐变量的拟合程度。纯 RMA 的 Teacher 训练 1000 轮时，
  蒸馏结束前的 `Loss/rma` 已接近零，但平面速度误差在 7 组中最大。仅凭这项损失无法判断隐变量是否有助于速度跟踪。

### Logs

在仓库根目录按需拉取 7 组实验日志。每组保留最终模型、TensorBoard 事件、`run.json`、
算法配置 `params/agent.yaml` 和环境配置 `params/env.yaml`。默认克隆只保留 Git LFS 指针。

```bash
git lfs pull --include="lab/unitree_go2_rough_cse_rma_cts/**" --exclude=""
tensorboard --logdir lab/unitree_go2_rough_cse_rma_cts
```

### Benchmark

将 `--runs` 后的示例路径替换为自己的训练目录，第一项放基线，其余按需增减。脚本加载各目录中编号最大的 checkpoint。
RMA 和 CTS 均使用 Student 推理。

```bash
uv run python scripts/benchmark.py \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    --runs \
        logs/rsl_rl/unitree_go2_rough/xxx_baseline \
        logs/rsl_rl/unitree_go2_rough/xxx_cse
```

各策略的汇总指标保存在 `logs/benchmark/<时间戳>/data/summary.csv`。完整测试条件见[策略测试说明](benchmark.md)。
本次评测归档包含[汇总指标][eval-summary]和[逐回合数据][eval-episodes]。

每个模型在 10 列地形、5 个难度等级和 10 组固定指令的全部组合上各跑 1 个回合，共 500 个回合。
每回合最多 10 秒。先对每回合的有效步求平均误差，再对 500 个回合等权平均。完成率表示坚持到时间上限的回合占比。

* 综合排名优先比较平面速度误差，越小越好。若误差相同，完成率较高者优先。若完成率也相同，转向速度误差较小者优先。

| 综合排名 | 运行名 | 平面速度误差 (m/s) ↓ | 转向速度误差 (rad/s) ↓ | 完成率 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 5 | `baseline` | 0.1727 | 0.0822 | 99.2% |
| 1 | `cse` | **0.1381** | 0.0940 | 98.8% |
| 7 | `rma` | 0.2317 | 0.1024 | **99.8%** |
| 3 | `cts` | 0.1705 | 0.1100 | 99.4% |
| 4 | `cse_rma` | 0.1720 | 0.0795 | 99.2% |
| 6 | `rma_2000` | 0.1823 | **0.0776** | 99.6% |
| 2 | `cse_rma_2000` | 0.1562 | 0.0855 | 98.8% |

- **CSE 的平面速度跟踪最好**，误差比基线低 20.1%，但转向误差高于基线。
- **延长 Teacher 训练后，纯 RMA 的两项误差都下降了**。2000 轮模型的转向误差最低，平面速度误差仍高于基线。
  CSE + RMA 的平面速度误差也有所下降，转向误差则从 0.0795 升至 0.0855 rad/s。
- **CTS 的训练优势没有延续到 Student 转向跟踪**。训练时 CTS 的平均回合奖励最高、转向误差最低；
  在固定指令下单独评测 Student 时，转向误差在 7 组中最高。两次测量的环境和指令也有差异，无法单独归因于蒸馏。

以上结果来自随机种子 `42` 的单次训练和评测。各组完成率最多相差 5 个回合，尚未验证跨种子的稳定性。

下图比较全部 500 个回合的平均跟踪误差。百分比表示相对 PPO 基线的改善幅度，正值表示误差降低。

![七组策略的平面速度和转向速度误差对比](../../lab/unitree_go2_rough_cse_rma_cts/2026-12-13_17-47-44_benchmark/plots/comparison.png)

下图选取难度 5、第 0 列地形上的一个回合，比较各策略对 `vx = 0.5 m/s` 前进指令的响应。黑色虚线表示目标速度。

![七组策略在固定前进指令下的纵向、侧向和转向速度响应](../../lab/unitree_go2_rough_cse_rma_cts/2026-12-13_17-47-44_benchmark/plots/response.png)

[eval-summary]: ../../lab/unitree_go2_rough_cse_rma_cts/2026-12-13_17-47-44_benchmark/data/summary.csv
[eval-episodes]: ../../lab/unitree_go2_rough_cse_rma_cts/2026-12-13_17-47-44_benchmark/data/episodes.csv

## Ablations

### CTS Actor History

CTS 原论文中，共享 actor 的输入是当前一帧本体观测和一个 32 维隐向量。student encoder 读取最近 5 帧本体观测，将运动历史编码成这个隐向量。本实验固定 student encoder 为 5 帧，对比 actor 读 1 帧和直接读最近 5 帧的效果。[CTS 论文，表 I、§III-B][cts]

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

#### Logs

这三组实验沿用主实验的归档格式，最终模型均为 `model_1499.pt`。
在仓库根目录运行以下命令，按需下载本实验并打开 TensorBoard：

```bash
git lfs pull --include="lab/unitree_go2_rough_cts_history/**" --exclude=""
tensorboard --logdir lab/unitree_go2_rough_cts_history
```

#### Benchmark

沿用主实验的评测条件，每个模型运行相同的 500 组地形与指令组合。两组 CTS 均使用 Student 推理，
Student 编码器读取最近 5 帧，只有 actor 主干的输入帧数不同。

复测时沿用[主实验的评测命令](#benchmark)，在 `--runs` 后依次传入自己的 `baseline_actor5`、`cts_actor5_student5` 和 `cts_actor1_student5` 训练目录。

| 综合排名 | 运行名 | 平面速度误差 (m/s) ↓ | 转向速度误差 (rad/s) ↓ | 完成率 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 2 | `baseline_actor5` | 0.2158 | **0.0907** | **100.0%** |
| 3 | `cts_actor5_student5` | 0.2255 | 0.0927 | 96.4% |
| 1 | `cts_actor1_student5` | **0.1691** | 0.1071 | 99.2% |

- **单帧 actor 的平面速度跟踪最好**。相较于 5 帧 CTS，平面速度误差降低 25.0%，完成回合数从 482 增至 496。
- **转向跟踪有所下降**。单帧 CTS 的转向误差从 0.0927 升至 0.1071 rad/s，三组中 PPO 基线的转向误差最低。

本次评测归档包含[汇总指标][cts-summary]和[逐回合数据][cts-episodes]。

![三组策略相对 5 帧 PPO 基线的速度跟踪误差](../../lab/unitree_go2_rough_cts_history/2026-12-13_18-47-15_benchmark/plots/comparison.png)

下图对比三组策略在难度 5、第 0 列地形上执行 `vx = 0.5 m/s` 前进指令时的速度响应。

![不同 Actor 历史帧数下的纵向、侧向和转向速度响应](../../lab/unitree_go2_rough_cts_history/2026-12-13_18-47-15_benchmark/plots/response.png)

[cts-summary]: ../../lab/unitree_go2_rough_cts_history/2026-12-13_18-47-15_benchmark/data/summary.csv
[cts-episodes]: ../../lab/unitree_go2_rough_cts_history/2026-12-13_18-47-15_benchmark/data/episodes.csv

[cse]: https://arxiv.org/abs/2202.05481 "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion"
[rma]: https://arxiv.org/abs/2107.04034 "RMA: Rapid Motor Adaptation for Legged Robots"
[cts]: https://arxiv.org/abs/2405.10830 "CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion"
