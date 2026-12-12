# Flip Task

> 在平地上完成一次指定方向的空翻，并以直立姿态落地。

## Source

- `src/rslab_tasks/skills/flip` 使用 Isaac Lab 的 Manager-based 环境。
- `FlipEnv` 维护累计转角、首次起落地和成功历史，供奖励、critic 观测及指标使用。

前空翻、后空翻分别继承侧空翻配置，仅覆盖旋转轴；训练参数共用，日志名称独立:

| 任务 ID | 环境配置 | 机身系旋转轴 XY | 日志实验名 |
| --- | --- | --- | --- |
| `RobotSkillLab-SideFlip-UnitreeGo2` | `sideflip_env_cfg.py` | `(±1, 0)` | `unitree_go2_sideflip` |
| `RobotSkillLab-FrontFlip-UnitreeGo2` | `frontflip_env_cfg.py` | `(0, 1)` | `unitree_go2_frontflip` |
| `RobotSkillLab-BackFlip-UnitreeGo2` | `backflip_env_cfg.py` | `(0, -1)` | `unitree_go2_backflip` |

## command

在项目根目录运行。训练默认开启辅助，默认 play 关闭辅助和策略观测噪声。

```bash
# train
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-SideFlip-UnitreeGo2 \
    agent.seed=42

# play
uv run isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-SideFlip-UnitreeGo2 \
    --viz newton \
    --num_envs 32
```

日志保存在 `logs/rsl_rl/<实验名>/<运行目录>/`。

## Rewards

公式中的符号：

- `I`：条件成立取 1，否则取 0。
- `a`：机身系目标单位旋转轴。
- `w`：机身系角速度。
- `theta`：沿目标轴累计的有符号转角。
- `target`：目标转角，当前为 `6.28 rad`。

| 奖励函数 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `alive` | 1 | `I(not terminated)` | 奖励存活 |
| `rotation_progress` | 2.5 | `(score-prev_score)/(target*dt)` | `score=clip(theta,0,target)-max(theta-target-1.57,0)`，奖励净转角进度 |
| `takeoff_height_exp` | 1.5 | exp(-(height-0.5)^2 / 0.25^2) | 首次腾空时跟踪相对环境原点的 0.5 m 高度，任意脚触地后关闭 |
| `flip_success` | 0.5 | 首次成功 / dt | 转角在目标容差内且四脚同时接触，一回合只奖励一次 |
| `assistance_cost` | -0.5 | `I(上一控制步施加辅助)/dt` | 每次辅助一次性扣 0.5 分 |
| `ang_vel_orthogonal_l2` | -0.1 | `sum((w-dot(w,a)*a)^2)` | 抑制偏离目标轴的转动，沿目标轴转动不受惩罚 |
| `dof_torques_l2` | -1e-5 | `sum(torque^2)` | 减少关节力矩 |
| `dof_acc_l2` | -5e-8 | `sum(((q_vel-prev_q_vel)/dt)^2)` | 抑制关节速度突变 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)^2)` | 平滑相邻动作 |
| `dof_pos_limits` | -0.1 | `sum(max(q_min-q,0)+max(q-q_max,0))` | 避免关节超出软限位 |
| `flat_orientation_l2` | -0.1 | `sum(projected_gravity_xy²) × I(landed)` | 首次落地后约束机身水平 |
| `undesired_contacts` | -0.5 | 非 base、非脚部接触数量 | 接触阈值 1 N |
| `joint_deviation_l1` | -0.1 | `sum(abs(q-q_default))` | 仅 hip 关节 |

- 奖励按 `weight × dt × reward` 累加。
- `rotation_progress` 已除以 `dt`，抵消时间缩放；完整一周净进度在权重 2.5 下贡献约 `+2.5`。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠或高度扫描。

- Actor：`policy` 组，共 48 维，按下方顺序拼接七项观测。
- Critic：`critic` 组，共 52 维，在七项无噪声观测后依次追加 `flip_progress`、`assistance_state`。
- `flip_progress`：[累计转角、曾腾空、曾落地]，共 3 维，仅供 critic 使用。
- `assistance_state`：[待辅助概率或已辅助标志]，共 1 维，仅供 critic 使用。

```python
policy_obs = torch.cat(
    [
        group_obs["base_lin_vel"],        # 3: Base-frame linear velocity
        group_obs["base_ang_vel"],        # 3: Base-frame angular velocity
        group_obs["projected_gravity"],   # 3: Projected gravity in the base frame
        group_obs["flip_command"],        # 3: trigger, axis_x, axis_y
        group_obs["joint_pos"],           # 12: Joint positions relative to default
        group_obs["joint_vel"],           # 12: Joint velocities relative to default
        group_obs["actions"],             # 12: Previous actions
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
| `flip_command`, `actions` | None | None |
| `flip_progress` | Not included | None |
| `assistance_state` | Not included | None |

## Actions

`JointPositionActionCfg` 控制全部 12 个关节，`scale=0.5`，`use_default_offset=True`。

```text
target_joint_pos = default_joint_pos + 0.5 * action
```

## Commands

命令项 `flip` 使用 `FlipCommand`，输出 `[trigger, axis_x, axis_y]`。

| 参数 | 当前配置 | 说明 |
| --- | --- | --- |
| `trigger_time_range` | `(0.0, 0.5)` s | 每回合为各环境独立采样一次触发时间 |
| `axes` | 按任务指定的候选轴列表 | 每回合等概率采样一个方向，等待期间也向策略提供方向 |
| `target_angle` | `2.0 * 3.14` rad | 正向累计目标；旋转方向由轴的符号决定 |
| `resampling_time_range` | `(10.0, 10.0)` s | 长于回合时长，正常回合内不再次采样 |

## Events

| 时机 | 配置项 | 当前行为 |
| --- | --- | --- |
| `startup` | `physics_material` | 机器人静摩擦 0.8、动摩擦 0.6、恢复系数 0；采样范围固定 |
| `reset` | `base_external_force_torque` | 外力、外力矩设置为零 |
| `reset` | `reset_base` | 恢复默认根状态，加环境原点；无额外位置、航向或速度随机化 |
| `reset` | `reset_robot_joints` | 默认关节位置乘以 `[0.9,1.1]` 随机系数，关节速度为零 |
| `interval` | `assist_flip` | 前 500 轮，触发 0.2 s 后若上回合未成功，以 0.2 概率施加一次辅助 |

`add_base_mass`、`base_com` 已关闭。地面材质的静、动摩擦系数均为 1.0。

* 辅助事件设置为 `target_height=0.8 m`，旋转轴和目标角度统一读取命令配置。

| 辅助 | 目标速度 | 生效条件 |
| --- | --- | --- |
| 向上 | `sqrt(2*g*max(剩余高度,0))` | 已触发、尚未完成转角、低于目标高度且向上速度不足 |
| 沿目标轴旋转 | `clip(5*剩余转角,0,8)` rad/s | 已触发、尚未完成转角且沿轴角速度不足 |

辅助直接写入根速度，仅补充不足部分，不主动制动，不控制落地。每回合只抽样一次，未抽中也不会重试。

## Terminations

| 配置项 | 函数 | 条件 |
| --- | --- | --- |
| `time_out` | `time_out` | 回合达到 5 s，标记为超时截断 |
| `base_contact` | `illegal_contact` | `base` 接触力超过 1 N |

* 腾空判定：触发后，所有脚的接触力均不超过 1 N；不检查腾空高度。

- 成功条件：

- 累计转角与目标的误差小于 `0.25 rad`。
- 四只脚的接触力均超过 `1 N`。

满足完成条件不会结束回合；同一回合只发放一次 `flip_success` 奖励。

## Curriculum

- 辅助课程在事件内逐步检查：训练轮数小于 500 时启用，第 500 轮起关闭。
- 命令触发 0.2 s 后，上回合未成功的环境以 0.2 概率获得辅助，下一控制步扣 0.5 分。
