# Balance Task

> 按指令以前脚或后脚支撑保持平衡，再恢复四脚站立。

## Source

- `src/rslab/tasks/skills/balance` 使用 Isaac Lab 的 Manager-based 环境。
- `BalanceEnv` 计算足端支撑和连续平衡时间，记录本回合是否成功。

| 任务 ID | 环境配置 | 日志实验名 |
| --- | --- | --- |
| `RobotSkillLab-FrontBalance-UnitreeGo2` | `front_balance_env_cfg.py` | `unitree_go2_front_balance` |
| `RobotSkillLab-RearBalance-UnitreeGo2` | `rear_balance_env_cfg.py` | `unitree_go2_rear_balance` |

## command

在服务器项目根目录、已激活的 Isaac Lab 环境中运行。训练默认开启辅助，play 关闭辅助和策略观测噪声。

```bash
# train
isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-FrontBalance-UnitreeGo2 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_front_balance

# play
isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-FrontBalance-UnitreeGo2 \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2_front_balance \
    --viz newton \
    --num_envs 32
```

## Rewards

`g` 为机身系投影重力，`g_target` 为当前命令俯仰对应的目标投影重力。

| 奖励配置项 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `alive` | 1 | `I(not terminated)` | 奖励存活 |
| `track_lin_vel_xy_exp` | 1 | `exp(-sum(v_xy²)/0.5²)` | 航向系水平速度跟踪零，抑制平移 |
| `track_ang_vel_z_exp` | 0.5 | `exp(-omega_z²/0.5²)` | 世界 Z 轴角速度跟踪零，抑制转向 |
| `balance_success` | 0.5 | 首次成功 / dt | 有效平衡连续保持 1 s，一回合只奖励一次 |
| `assistance_cost` | -0.5 | `I(上一控制步施加辅助)/dt` | 每次辅助一次性扣 0.5 分 |
| `track_orientation_exp` | 2.5 | `exp(-sum((g-g_target)²)/0.5²)` | 跟踪当前目标姿态 |
| `track_base_height_exp` | 1.5 | `exp(-(height-target)²/0.25²)` | 四足指令追踪 0.32 m，双足指令追踪 0.5 m |
| `feet_contact` | 已注释 | 完整支撑模式匹配取 1 | 保留实现，当前不参与奖励 |
| `dof_torques_l2` | -1e-5 | `sum(torque²)` | 减少关节力矩 |
| `dof_acc_l2` | -5e-8 | `sum(joint_acc²)` | 抑制关节速度突变 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)²)` | 平滑相邻动作 |
| `joint_deviation_l1` | -0.1 | `sum(abs(q_hip-q_default))` | 约束 hip 关节偏离默认姿态 |
| `dof_pos_limits` | -0.1 | 软限位外的位置偏差之和 | 避免关节超限 |
| `undesired_contacts` | -0.5 | 接触力超过 1 N 的大腿、小腿数量 | 减少非期望接触 |

- 奖励按 `weight × dt × reward` 累加。
- 速度命令全程为零；两项速度奖励全程生效，不约束竖直速度和起身俯仰角速度。
- 高度相对平地环境原点；双足指令期间（含起身）追踪固定目标，不要求实际接触或成功。
- 接触奖励已关闭；成功判定只要求非支撑脚不触地，不要求支撑脚同时触地。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠或高度扫描。

- Actor：`policy` 组，共 49 维，按下方顺序拼接七项观测。
- Critic：`critic` 组，共 53 维，在七项无噪声观测后依次追加 `balance_progress`、`assistance_state`。
- `balance_progress`：[目标俯仰、是否平衡、连续保持时间]，共 3 维，仅供 critic 使用。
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
        group_obs["command"],             # 4: vx, vy, yaw_rate, support_sign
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
| `balance_progress` | Not included | None |
| `assistance_state` | Not included | None |

## Actions

`JointPositionActionCfg` 控制全部 12 个关节，`scale=0.5`，使用默认关节位置偏置。

```text
target_joint_pos = default_joint_pos + 0.5 * action
```

## Commands

`BalanceCommand` 输出 `[vx, vy, yaw_rate, support_sign]`：
- 速度分量始终为零；
- 支撑标志为`+1`（前脚）、`-1`（后脚）或 `0`（触发前及恢复四脚站立）。

| 参数 | 当前配置 | 说明 |
| --- | --- | --- |
| `support_front` | 按任务指定 | 选择前脚或后脚支撑 |
| `pitch` | 70° | 前脚目标为正，后脚目标为负 |
| `trigger_time_range` | `(0.5, 1.0)` s | 每回合随机选择命令触发时间 |
| `release_time` | 7 s | 从回合开始计时，到此刻下发恢复站立指令 |
| `resampling_time_range` | `(100, 100)` s | 正常回合内不再次采样 |

- 0.5–1 s 触发双足指令，7 s 切回四足指令，10 s 超时；姿态和高度目标直接切换，不规定起身、回落轨迹。

## Events

| 时机 | 配置项 | 当前行为 |
| --- | --- | --- |
| `startup` | `physics_material` | 静摩擦 0.8、动摩擦 0.6、恢复系数 0 |
| `reset` | `base_external_force_torque` | 清零外力、外力矩 |
| `reset` | `reset_base` | 恢复默认根状态和环境原点，不额外随机位置、航向和速度 |
| `reset` | `reset_robot_joints` | 默认关节位置乘以 `[0.9, 1.1]`，速度为零 |
| `interval` | `assistance` | 触发 0.5 s 后、恢复指令前，未平衡时以 0.2 概率施加俯仰速度辅助 |

- 质量和质心随机化已关闭。
- 每回合只抽签一次；辅助后 0.5 s 内不累计成功保持时间。
- 辅助将整机质心近似为绕支撑脚转动的质点，按势能差估算所需速度，只补足差额；不使用辅助增益系数。

## Terminations

| 配置项 | 条件 |
| --- | --- |
| `time_out` | 回合达到 10 s |
| `base_contact` | base 接触力超过 1 N |

保持阶段内，非支撑脚均无接触（接触力不超过 1 N），且投影重力平方误差小于 0.1，视为满足平衡条件。
连续保持至少 1 s 记录成功；成功不会提前终止回合；首次成功奖励 0.5 分。

## Curriculum

- 不设置移动、步态或姿态角度课程。
- 俯仰辅助仅在前 500 轮启用，轮数按每轮 24 步换算；play 关闭辅助。
