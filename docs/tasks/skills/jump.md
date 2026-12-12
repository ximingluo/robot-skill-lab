# Jump Task

> 在平地上向指定方向跳跃 0.8 m，跟踪 0.6 m 机身世界高度并落在目标附近。

## Source

- `src/rslab/tasks/skills/jump` 使用 Isaac Lab 的 Manager-based 环境。
- `JumpEnv` 维护首次起落地、首次落点、最高高度及成功记录，供奖励、critic 观测和指标使用。

| 任务 ID | 环境配置 | 日志实验名 |
| --- | --- | --- |
| `RobotSkillLab-Jump-UnitreeGo2` | `jump_env_cfg.py` | `unitree_go2_jump` |

## command

在服务器项目根目录、已激活的 Isaac Lab 环境中运行。训练默认开启辅助，play 关闭辅助和策略观测噪声。

```bash
# train
isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Jump-UnitreeGo2 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_jump

# play
isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Jump-UnitreeGo2 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_jump \
    --viz newton \
    --num_envs 32
```

默认 4096 环境、1500 轮；PPO 每轮采集 24 步，网络为 `[512, 256, 128]`。

## Rewards

`I` 表示条件成立取 1，否则取 0；`h` 为机身世界高度，`p_land` 为首次触地时的机身 XY 坐标。

| 奖励配置项 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `alive` | 1 | `I(not terminated)` | 奖励存活 |
| `yaw_rotation_exp` | 0.2 | `exp(-(yaw_rotation-target_yaw)²/0.5²) × I(taken_off and not landed)` | 首次腾空期间跟踪相对起跳航向的累计转角，默认 0 rad |
| `jump_success` | 0.5 | 首次成功 / dt | 达到跳跃成功条件，一回合只奖励一次 |
| `assistance_cost` | -0.5 | `I(上一控制步施加辅助)/dt` | 每次辅助一次性扣 0.5 分 |
| `joint_deviation_l1` | -0.1 | `sum(abs(q_hip-q_default))` | 约束 hip 关节偏离默认姿态 |
| `jump_height_exp` | 1.5 | `exp(-(h-0.6)²/0.25²) × I(taken_off and not landed)` | 首次腾空阶段跟踪高度 |
| `landing_position_exp` | 1.5 | `exp(-sum((p_land-target_xy)²)/0.5²) × I(landed)` | 首次落点准确度，与最高高度独立 |
| `dof_torques_l2` | -1e-5 | `sum(torque²)` | 减少关节力矩 |
| `dof_acc_l2` | -5e-8 | `sum(joint_acc²)` | 抑制关节速度突变 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)²)` | 平滑相邻动作 |
| `dof_pos_limits` | -0.1 | 软限位外的位置偏差之和 | 避免关节超限 |
| `undesired_contacts` | -0.5 | 接触力超过 1 N 的大腿、小腿数量 | 减少非期望接触 |

奖励按 `weight × dt × reward` 累加。落地后持续获得固定落点分数，后续行走、再次跳跃不会提高该分数。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠或高度扫描。

- Actor：`policy` 组，共 50 维，按下方顺序拼接七项观测。
- Critic：`critic` 组，共 56 维，在七项无噪声观测后依次追加 `jump_progress`、`assistance_state`。
- `jump_progress`：[曾腾空、曾落地、最高高度、剩余 XY 位移]，共 5 维，仅供 critic 使用。
- `assistance_state`：[本回合是否施加过辅助]，共 1 维，仅供 critic 使用。

```python
policy_obs = torch.cat(
    [
        group_obs["base_lin_vel"],        # 3: Base-frame linear velocity
        group_obs["base_ang_vel"],        # 3: Base-frame angular velocity
        group_obs["projected_gravity"],   # 3: Projected gravity in the base frame
        group_obs["joint_pos"],           # 12: Joint positions relative to default
        group_obs["joint_vel"],           # 12: Joint velocities relative to default
        group_obs["actions"],             # 12: Previous actions
        group_obs["command"],             # 5: trigger, dx, dy, height, yaw
    ],
    dim=-1,
)
```

| Observation | Actor training noise (uniform) | Critic noise |
| --- | --- | --- |
| `base_lin_vel` | `[-0.1, 0.1]` | None |
| `base_ang_vel` | `[-0.2, 0.2]` | None |
| `projected_gravity` | `[-0.05, 0.05]` | None |
| `joint_pos` | `[-0.01, 0.01]` | None |
| `joint_vel` | `[-1.5, 1.5]` | None |
| `command`, `actions` | None | None |
| `jump_progress` | Not included | None |
| `assistance_state` | Not included | None |

## Actions

`JointPositionActionCfg` 控制全部 12 个关节，`scale=0.5`，使用默认关节位置偏置。

```text
target_joint_pos = default_joint_pos + 0.5 * action
```

## Commands

`JumpCommand` 输出 `[trigger, dx, dy, height]`；触发前为零。

| 参数 | 当前配置 | 说明 |
| --- | --- | --- |
| `trigger_time_range` | `(0.5, 1.0)` s | 每回合独立采样触发时间 |
| `directions` | 前、后、左、右 | 每回合等概率选择方向 |
| `distance` | 0.8 m | 以触发时航向为基准的水平位移 |
| `target_height` | 0.6 m | 机身世界坐标 Z，并非相对起跳高度 |
| `resampling_time_range` | `(100, 100)` s | 正常回合内不再次采样 |

0.5–1 s 触发并锁定世界坐标落点，5 s 超时。命令不指定腾空时长；首次落点保持到回合重置。

## Events

| 时机 | 配置项 | 当前行为 |
| --- | --- | --- |
| `startup` | `physics_material` | 静摩擦 0.8、动摩擦 0.6、恢复系数 0 |
| `reset` | `base_external_force_torque` | 清零外力、外力矩 |
| `reset` | `reset_base` | 恢复默认根状态和环境原点，不额外随机位置、航向和速度 |
| `reset` | `reset_robot_joints` | 默认关节位置乘以 `[0.9, 1.1]`，速度为零 |
| `interval` | `assistance` | 命令触发 0.5 s 后仍未腾空，以 0.2 概率补充起跳速度 |

- 质量和质心随机化已关闭。
- 辅助仅补充向上速度；每回合只抽签一次。

## Terminations

| 配置项 | 条件 |
| --- | --- |
| `time_out` | 回合达到 5 s |
| `base_contact` | base 接触力超过 1 N |

命令激活后四脚均无接触记为曾腾空；之后任意一脚接触记为曾落地，并锁定首次落点。
成功指标要求曾落地、四脚接触、机身直立、落点误差小于 0.2 m、最高高度至少 0.55 m。
高度门槛影响成功统计和首次成功奖励，不影响落点奖励。成功不会提前终止回合。

## Curriculum

- 不设置距离、高度或腾空时长课程。
- 起跳辅助仅在前 500 轮启用，轮数按每轮 24 步换算；play 关闭辅助。
