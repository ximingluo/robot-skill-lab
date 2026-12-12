# Go2W Velocity Tracking Task

## Source

`src/rslab/tasks/velocity` 基于 Isaac Lab 3.0 的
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

Actor、critic 共用 `policy` 观测组。管理器按配置顺序拼接。

```python
# group_obs 中的各项已完成配置的噪声、裁剪等处理。
obs = torch.cat(
    [
        group_obs["base_lin_vel"],       # 机身系线速度
        group_obs["base_ang_vel"],       # 机身系角速度
        group_obs["projected_gravity"],  # 机身系重力投影
        group_obs["velocity_commands"],  # 平面线速度与偏航角速度命令
        group_obs["joint_pos"],          # 相对默认位置；Go2W 仅含腿关节
        group_obs["joint_vel"],          # 相对默认速度；Go2W 包含轮速
        group_obs["actions"],            # 上一步动作
        group_obs["height_scan"],        # 地形高度扫描，仅 Rough
    ],
    dim=-1,  # 沿特征维拼接，保留环境批次维
)
```

训练时为速度、重力、关节状态和高度扫描加入均匀噪声。

## Curriculum

Rough 使用 `terrain_levels_vel`，重置时按水平位移调整地形：

- 位移超过地形块长度的一半：升级。
- 未升级且位移不足“命令平面速度 × 回合时长”的一半：降级。
- 其余情况保持等级；这里使用离出生点的位移，并非累计路程。

Flat 关闭地形课程。当前没有速度命令范围课程。

Rough 和 Flat 的 `ang_vel_xy_l2`、`joint_pos_penalty` 权重从 0 开始，每 500 轮与表中目标权重的差距减半。
