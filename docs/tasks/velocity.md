# Velocity Tracking Task

## Source

`src/rslab/tasks/velocity` 基于 Isaac Lab 3.0 的
Manager-based 速度追踪任务复制、适配。
Go2W 的腿轮加速度分离与腿部姿态偏离惩罚借鉴
[robot_lab](https://github.com/fan-ziqi/robot_lab)。

- 目标为平面线速度和偏航角速度；每 10 秒重采样命令，
- 默认通过航向误差生成偏航角速度，2% 环境使用站立命令。

## Rewards

> Isaac Lab 中，同类任务或机器人可以复用一套奖励函数。
> 调参时，先用默认配置跑出基准结果，再固定其他训练条件，每次只调整一个奖励项的权重，比较策略表现。
>
> 如果时间有限，可以从已有的同类任务配置出发，沿用其中的奖励项和权重，只调整与研究目标直接相关的部分。

`err` 为对应坐标系的速度误差，`I` 表示条件成立取 1，否则取 0。
`move = I(命令平面速度 > 0.1)`，`q0` 为默认关节位置。

| 奖励函数 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `is_alive` | 1 | `I(not terminated)` | Go2W Rough / Flat 存活奖励，配置项 `alive` |
| `track_lin_vel_xy_exp` | -- | `exp(-sum(err^2)/0.25)` | 追踪机身系平面速度 |
| `track_ang_vel_z_exp` | -- | `exp(-err^2/0.25)` | 追踪机身系偏航角速度 |
| `track_lin_vel_xy_yaw_frame_exp` | 1 | `exp(-sum(err^2)/0.25)` | 追踪航向系平面速度 |
| `track_ang_vel_z_world_exp` | -- | `exp(-err^2/0.25)` | 追踪世界系偏航角速度 |
| `lin_vel_z_l2` | -- | `vz^2` | 抑制机身上下运动 |
| `ang_vel_xy_l2` | -0.05 | `wx^2 + wy^2` | 抑制横滚、俯仰转动 |
| `joint_torques_l2` | -- | `sum(torque^2)` | 减少关节力矩 |
| `joint_acc_l2` | -- | `sum(q_acc^2)` | 抑制关节速度突变 |
| `joint_acc_wheel_l2` | -2.5e-9 | `sum(wheel_acc^2)` | Go2W 轮子单独约束 |
| `action_rate_l2` | -- | `sum((action-prev_action)^2)` | 平滑相邻动作 |
| `feet_air_time` | -- | `move * sum(first_contact*(air_time-0.5))` | 鼓励足部充分腾空 |
| `feet_air_time_positive_biped` | -- | `move * single * min(t,0.4)` | 鼓励双足交替单脚支撑 |
| `undesired_contacts` | -1 | `sum(I(force>1))` | 惩罚指定肢体触地 |
| `flat_orientation_l2` | -- | `gx^2 + gy^2` | 保持机身水平 |
| `joint_pos_limits` | -- | `sum(max(q_min-q,0)+max(q-q_max,0))` | 避免关节超出软限位 |
| `base_height_l2` | -30 | `(z-z_target)^2` | 维持目标机身高度 |
| `is_terminated` | -200 | `I(terminated)` | 惩罚非超时终止 |
| `feet_slide` | -0.1 | `sum(I(force>1)*norm(foot_vxy))` | 减少触地足端滑动 |
| `joint_pos_penalty` | -1 | `scale * norm(q-q0) * upright` | Go2W 腿部姿态约束 |
| `joint_deviation_l1` | -- | `sum(abs(q-q0))` | 约束关节偏离默认姿态 |
| `feet_air_time_variance` | 0.0 | `move * (var(air)+var(contact))` | 衡量足间步态时长差异 |
| `stand_still_joint_deviation_l1` | 0.0 | `I(speed<0.06)*sum(abs(q-q0))` | 低速命令下保持默认姿态 |

各任务不同权重对比：

| 奖励 | ANYmal-C Rough | ANYmal-C Flat | Go2 Rough | Go2 Flat | Go2W Rough | Go2W Flat | G1 Rough | G1 Flat | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `track_lin_vel_xy_exp` | 1 | 1 | 1.5 | 1.5 | 1.5 | 1.5 | 0.0 | 0.0 | Go2、Go2W 权重更高；G1 使用航向系版本 |
| `track_ang_vel_z_exp` | 0.5 | 0.5 | 0.75 | 0.75 | 0.75 | 0.75 | 0.0 | 0.0 | G1 改用世界系版本 |
| `lin_vel_z_l2` | -2 | -2 | -2 | -2 | -2 | -2 | 0.0 | -0.2 | G1 Rough 关闭，Flat 使用较小惩罚 |
| `joint_torques_l2` | -1e-5 | -2.5e-5 | -2e-4 | -2e-4 | -2e-4 | -2e-4 | -1.5e-7 | -2e-6 | 按机器人调整；部分配置仅约束指定关节 |
| `joint_acc_l2` | -2.5e-7 | -2.5e-7 | -2.5e-7 | -2.5e-7 | -2.5e-7 | -2.5e-7 | -1.25e-7 | -1e-7 | Go2W 仅约束腿部；G1 仅约束髋、膝关节 |
| `joint_acc_wheel_l2` | 0.0 | 0.0 | 0.0 | 0.0 | -2.5e-9 | -2.5e-9 | 0.0 | 0.0 | 仅 Go2W 启用，使用 joint_acc_l2 函数 |
| `action_rate_l2` | -0.01 | -0.01 | -0.005 | -0.005 | -0.005 | -0.005 | -0.005 | -0.005 | Go2、Go2W、G1 的权重绝对值为 ANYmal-C 的一半 |
| `feet_air_time` | 0.125 | 0.5 | 0.01 | 0.25 | 0.0 | 0.0 | 0.0 | 0.0 | Go2、ANYmal-C 在 Flat 增大权重；Go2W 关闭 |
| `flat_orientation_l2` | 0.0 | -5 | 0.0 | -2.5 | 0.0 | -2.5 | -1 | -1 | 四足及轮足仅 Flat 启用；G1 两种地形均启用 |

仅 G1 启用的奖励：

| 奖励 | Rough | Flat | 说明 |
| --- | --- | --- | --- |
| `track_lin_vel_xy_yaw_frame_exp` | 1 | 1 | 追踪航向系平面速度 |
| `track_ang_vel_z_world_exp` | 2 | 1 | 追踪世界系偏航角速度 |
| `feet_air_time_positive_biped` | 0.25 | 0.75 | 鼓励交替单脚支撑 |
| `joint_pos_limits` | -1 | -1 | 约束踝关节软限位 |
| `joint_deviation_l1 (hip/arms/torso)` | -0.1 | -0.1 | 三组分别计算 |
| `joint_deviation_l1 (fingers)` | -0.05 | -0.05 | 约束手指姿态 |
| `is_terminated` | -200 | -200 | 惩罚非超时终止 |
| `feet_slide` | -0.1 | -0.1 | 减少触地足端滑动 |

## Observations

Actor、critic 共用 `policy` 观测组。管理器按配置顺序拼接，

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
