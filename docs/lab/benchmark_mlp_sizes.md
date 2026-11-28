# MLP 网络规模基准测试

> 在相同观测与训练设置下比较 MLP 的宽度和层间分配，评估网络规模对学习效果与计算开销的影响。

测试基于 Go2 Rough 速度跟踪任务，关闭 CSE、RMA、CTS 和地形编码分支。
Actor 使用本体观测历史，critic 使用特权观测；两者使用相同的隐藏层配置，但参数独立。
六组网络均为三层 MLP，同时调整 actor 和 critic 的隐藏层宽度，不单独区分两者的贡献。

| 隐藏层配置 | 对比目的 |
| --- | --- |
| `[128, 128, 128]` | 小规模等宽网络 |
| `[256, 256, 256]` | 中等规模等宽网络 |
| `[512, 512, 512]` | 大规模等宽网络 |
| `[512, 256, 128]` | 当前默认的逐层收窄结构 |
| `[128, 256, 512]` | 逐层加宽结构，与默认配置比较宽度分配 |
| `[1024, 512, 256]` | 扩大逐层收窄结构的整体规模 |

各组保持 ELU 激活、关闭观测归一化、初始动作标准差为 `1.0`。
Actor 和 critic 的输入、输出维度不同，即使隐藏层相同，参数量也不同。

## command

在项目根目录运行。以下命令使用当前默认的 4096 个并行环境、1500 次训练迭代，
随机种子统一为 `42`。各组保持相同的奖励、地形和 PPO 参数，使用 `run_name` 区分运行。
如需调整环境数或训练预算，应对所有对比组使用相同设置。

日志统一保存在 `logs/rsl_rl/unitree_go2_rough/<时间戳>_<run_name>/`，
每次运行的实际配置记录在 `params/agent.yaml` 和 `params/env.yaml` 中。
复测时同时记录项目与 Isaac Lab 的 commit、依赖版本及硬件环境。

CSE、RMA、CTS 和地形编码分支默认关闭。每条命令启动独立训练，仅覆盖 actor 和 critic 的隐藏层配置。

```bash
# 128_128_128
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_128_128_128 \
    'agent.actor.hidden_dims=[128,128,128]' \
    'agent.critic.hidden_dims=[128,128,128]'

# 256_256_256
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_256_256_256 \
    'agent.actor.hidden_dims=[256,256,256]' \
    'agent.critic.hidden_dims=[256,256,256]'

# 512_512_512
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_512_512_512 \
    'agent.actor.hidden_dims=[512,512,512]' \
    'agent.critic.hidden_dims=[512,512,512]'

# 512_256_128
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_512_256_128 \
    'agent.actor.hidden_dims=[512,256,128]' \
    'agent.critic.hidden_dims=[512,256,128]'

# 128_256_512
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_128_256_512 \
    'agent.actor.hidden_dims=[128,256,512]' \
    'agent.critic.hidden_dims=[128,256,512]'

# 1024_512_256
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2 \
    agent.seed=42 \
    agent.run_name=baseline_1024_512_256 \
    'agent.actor.hidden_dims=[1024,512,256]' \
    'agent.critic.hidden_dims=[1024,512,256]'
```
