# Go2W Velocity Tracking Task

## Source

`src/rslab_tasks/velocity` 基于 Isaac Lab 3.0 的
Manager-based 速度追踪任务复制、适配。
Go2W 的腿轮加速度分离与腿部姿态偏离惩罚借鉴
[robot_lab](https://github.com/fan-ziqi/robot_lab)。

- 目标为平面线速度和偏航角速度；每 10 秒重采样命令。
- 默认通过航向误差生成偏航角速度，2% 环境使用站立命令。

## Rewards

`err` 为对应坐标系的速度误差，`I` 表示条件成立取 1，否则取 0。
`move = I(命令平面速度 > 0.1)`，`q0` 为默认关节位置。

| 奖励函数 | Rough | Flat | 实现 | 说明 |
| --- | --- | --- | --- | --- |
| `track_lin_vel_xy_exp` | 1.5 | 1.5 | `exp(-sum(err^2)/0.25)` | 追踪机身系平面速度 |
| `track_ang_vel_z_exp` | 0.75 | 0.75 | `exp(-err^2/0.25)` | 追踪机身系偏航角速度 |
| `is_alive` | 0.5 | 0.5 | `I(not terminated)` | Go2W Rough / Flat 存活奖励，配置项 `alive` |
| `joint_pos_penalty` | -1 | -1 | `scale * norm(q-q0) * upright` | Go2W 腿部姿态约束 |
| `flat_orientation_l2` | 0.0 | -2.5 | `gx^2 + gy^2` | 保持机身水平 |
| `lin_vel_z_l2` | -2 | -2 | `vz^2` | 抑制机身上下运动 |
| `ang_vel_xy_l2` | -0.05 | -0.05 | `wx^2 + wy^2` | 抑制横滚、俯仰转动 |
| `joint_torques_l2` | -1e-4 | -1e-4 | `sum(torque^2)` | 减少关节力矩 |
| `joint_acc_l2` | -1.25e-7 | -1.25e-7 | `sum(q_acc^2)` | 抑制关节速度突变，仅约束腿部 |
| `joint_acc_wheel_l2` | -2.5e-9 | -2.5e-9 | `sum(wheel_acc^2)` | Go2W 轮子单独约束 |
| `action_rate_l2` | -0.005 | -0.005 | `sum((action-prev_action)^2)` | 平滑相邻动作 |

## Observations

Actor 读取单帧 `policy` 观测，共 53 维，按下方顺序拼接。

```python
# group_obs 中的各项已完成配置的噪声、裁剪等处理。
obs = torch.cat(
    [
        group_obs["base_ang_vel"],       # 机身系角速度
        group_obs["projected_gravity"],  # 机身系重力投影
        group_obs["velocity_commands"],  # 平面线速度与偏航角速度命令
        group_obs["joint_pos"],          # 相对默认位置；Go2W 仅含腿关节
        group_obs["joint_vel"],          # 相对默认速度；Go2W 包含轮速
        group_obs["actions"],            # 上一步动作
    ],
    dim=-1,  # 沿特征维拼接，保留环境批次维
)
```

训练时为 Actor 的角速度、重力投影和关节状态加入均匀噪声。
Actor 和 Critic 的 16 维 `joint_vel`（12 个腿关节和 4 个轮子）均乘以 0.05。
Actor 的关节速度噪声在缩放前为 `[-1.5, 1.5]`，缩放后为 `[-0.075, 0.075]`。
Critic 读取无噪声的 `critic` 组，在上述观测前加入 `base_lin_vel`，Rough 还在末尾加入 `height_scan`。

## Terminations

Rough 和 Flat 在机身倾角超过 90° 时终止回合，保留超时重置。机身接触地形后仍可继续运动。

## Curriculum

Rough 使用 `terrain_levels_vel`，重置时按水平位移调整地形：

- 位移超过地形块长度的一半：升级。
- 未升级且位移不足“命令平面速度 × 回合时长”的一半：降级。
- 其余情况保持等级；这里使用离出生点的位移，并非累计路程。

Flat 关闭地形课程。当前没有速度命令范围课程。

Rough 和 Flat 的 `ang_vel_xy_l2`、`joint_pos_penalty` 权重从 0 开始，每 500 轮与表中目标权重的差距减半。

## Symmetry

- [`compute_symmetric_states`](../../../src/rslab_tasks/velocity/mdp/symmetry/go2w.py) 通过 `x[..., perm] * sign` 实现左右镜像。`perm` 指定源列，`sign` 决定是否取反。
- 观测按环境中各观测项的拼接顺序构建映射，动作按 12 个腿关节位置目标和 4 个轮速目标构建映射。
- 左右关节按名称配对，适配不同仿真后端的关节顺序。
- 首次调用时生成并缓存 `perm` 和 `sign`，后续直接复用。
- 镜像沿特征维进行，一次处理所有历史帧，保持时间顺序。

Rough 和 Flat 默认同时启用数据增强和镜像损失，可在 `agent.algorithm.symmetry_cfg` 中独立配置。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `use_data_augmentation` | `true` | 将镜像样本加入 PPO 训练批次 |
| `use_mirror_loss` | `true` | 鼓励策略在左右对称的观测下输出左右对称的动作 |
| `mirror_loss_coeff` | `1.0` | 控制镜像损失的权重 |

## Rough 辅助网络训练

### CTS

Actor 主干读取当前帧，Student 读取最近 5 帧。训练时 75% 的环境使用 Teacher。
Teacher 将 243 维 `critic` 和 44 维 `cts_obs` 拼接为 287 维输入。仅 Teacher 读取以下三项。

- `feet_contact_forces` 按 FL、FR、RL、RR 排列四个轮子的机身系三轴接触力，乘以 0.01。
- `joint_effort` 包含 16 个关节的实际施加力矩，乘以 0.05。
- `joint_acc` 包含 16 个关节的角加速度，乘以 0.001。

加载使用 243 维 Teacher 的旧模型时，追加 `'agent.actor.cts.privileged_groups=["critic"]'`。

```bash
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-Go2W \
    agent.seed=42 \
    agent.run_name=cts \
    agent.actor.history_length=1 \
    agent.actor.cts.enabled=true
```
