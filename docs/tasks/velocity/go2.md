# Go2 Velocity Tracking Task

## Source

`src/rslab_tasks/velocity` 基于 Isaac Lab 3.0 的
Manager-based 速度追踪任务复制、适配。

- 目标为平面线速度和偏航角速度；每 10 秒重采样命令。
- 默认通过航向误差生成偏航角速度，2% 环境使用站立命令。

## Rewards

`err` 为对应坐标系的速度误差，`I` 表示条件成立取 1，否则取 0。
`move = I(命令平面速度 > 0.1)`，`q0` 为默认关节位置。

| 奖励函数 | Rough | Flat | 实现 | 说明 |
| --- | --- | --- | --- | --- |
| `track_lin_vel_xy_exp` | 1.5 | 1.5 | `exp(-sum(err^2)/0.25)` | 追踪机身系平面速度 |
| `track_ang_vel_z_exp` | 0.75 | 0.75 | `exp(-err^2/0.25)` | 追踪机身系偏航角速度 |
| `feet_air_time` | 0.01 | 0.25 | `move * sum(first_contact*(air_time-0.5))` | 鼓励足部充分腾空 |
| `base_height_l2` | -30 | -30 | `(z-z_target)^2` | 维持目标机身高度 |
| `flat_orientation_l2` | 0.0 | -2.5 | `gx^2 + gy^2` | 保持机身水平 |
| `lin_vel_z_l2` | -2 | -2 | `vz^2` | 抑制机身上下运动 |
| `ang_vel_xy_l2` | -0.05 | -0.05 | `wx^2 + wy^2` | 抑制横滚、俯仰转动 |
| `joint_torques_l2` | -2e-4 | -2e-4 | `sum(torque^2)` | 减少关节力矩 |
| `joint_acc_l2` | -2.5e-7 | -2.5e-7 | `sum(q_acc^2)` | 抑制关节速度突变 |
| `action_rate_l2` | -0.005 | -0.005 | `sum((action-prev_action)^2)` | 平滑相邻动作 |

## Observations

Rough 的 actor 默认读取最近 5 帧 `policy`，critic 读取单帧无噪声的 `critic` 观测。
Flat 的 actor、critic 共用展平的 25 帧 `policy` 观测。

管理器按配置顺序拼接单帧观测。

```python
# group_obs 中的各项已完成配置的噪声、裁剪等处理。
obs = torch.cat(
    [
        group_obs["base_ang_vel"],       # 机身系角速度
        group_obs["projected_gravity"],  # 机身系重力投影
        group_obs["velocity_commands"],  # 平面线速度与偏航角速度命令
        group_obs["joint_pos"],          # 相对默认位置
        group_obs["joint_vel"],          # 相对默认速度
        group_obs["actions"],            # 上一步动作
    ],
    dim=-1,  # 沿特征维拼接，保留环境批次维
)
```

训练时为 `policy` 的角速度、重力和关节状态加入均匀噪声。
Rough 的 critic 还在首尾分别加入机身系线速度和地形高度扫描。

## CTS

Rough 和 Vision 启用 CTS 时，Teacher 默认拼接 235 维 `critic` 和 36 维 `cts_obs`。新增观测仅供 Teacher 使用。

- 四足接触力按 FL、FR、RL、RR 排列，每只脚取机身系三轴分量，乘以 0.01。
- 12 个关节的施加力矩乘以 0.05，角加速度乘以 0.001。

加载使用 235 维 Teacher 的旧模型时，追加 `'agent.actor.cts.privileged_groups=["critic"]'`。

## Curriculum

Rough 使用 `terrain_levels_vel`，重置时按水平位移调整地形：

- 位移超过地形块长度的一半：升级。
- 未升级且位移不足“命令平面速度 × 回合时长”的一半：降级。
- 其余情况保持等级；这里使用离出生点的位移，并非累计路程。

Flat 关闭地形课程。当前没有速度命令范围课程。
