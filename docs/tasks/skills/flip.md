# Flip Task

> 在平地上完成一次指定方向的空翻，并以直立姿态落地。

## Source

- `src/rslab/tasks/skills/flip` 使用 Isaac Lab 的 Manager-based 环境。
- `FlipEnv` 维护触发后的累计转角和腾空标志，供奖励、critic 观测和终止判定使用。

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
- `p`：截断后的转角进度，即 `clip(theta,0,target)`。
- `airborne`：触发后曾满足腾空条件。

| 奖励函数 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `rotation_progress` | 2 | `(p-prev_p)/(target*dt)` | 命令触发后奖励转角进度增量，不要求腾空，倒转会扣回进度 |
| takeoff_height_exp | 0.5 | exp(-(height-0.5)^2 / 0.25^2) | 命令触发后 1 s 内跟踪机身相对环境原点的 0.5 m 高度；窗口外为零 |
| `flip_success` | 0.5 | 首次成功 / dt | 转角在目标容差内且四脚同时接触，一回合只奖励一次 |
| `assistance_cost` | -2 | `I(上一控制步施加辅助)/dt` | 每次辅助一次性扣 2 分 |
| `ang_vel_orthogonal_l2` | -0.02 | `sum((w-dot(w,a)*a)^2)` | 抑制偏离目标轴的转动，沿目标轴转动不受惩罚 |
| `joint_torques_l2` | -1e-5 | `sum(torque^2)` | 减少关节力矩 |
| `joint_acc_l2` | -2.5e-7 | `sum(((q_vel-prev_q_vel)/dt)^2)` | 抑制关节速度突变 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)^2)` | 平滑相邻动作 |
| `joint_pos_limits` | -1 | `sum(max(q_min-q,0)+max(q-q_max,0))` | 避免关节超出软限位 |

- 奖励按 `weight × dt × reward` 累加。
- `rotation_progress` 已除以 `dt`，抵消时间缩放；完整一周净进度在权重 2 下贡献约 `+2`。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠或高度扫描。

- Actor：`policy` 组，共 48 维，按下方顺序拼接七项观测。
- Critic：`critic` 组，共 50 维，在七项无噪声观测后追加 `flip_progress`。
- `flip_progress`：`[累计转角, 曾腾空标志]`，共 2 维，仅供 critic 使用。

```python
policy_obs = torch.cat(
    [
        group_obs["base_lin_vel"],       # 3: Base-frame linear velocity
        group_obs["base_ang_vel"],       # 3: Base-frame angular velocity
        group_obs["projected_gravity"],  # 3: Projected gravity in the base frame
        group_obs["flip_command"],       # 3: trigger, axis_x, axis_y
        group_obs["joint_pos"],          # 12: Joint positions relative to default
        group_obs["joint_vel"],          # 12: Joint velocities relative to default
        group_obs["actions"],            # 12: Previous actions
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
| `interval` | `assist_flip` | 前 500 轮，命令触发 1 s 后仍未腾空，以 0.5 概率施加一次辅助 |

`add_base_mass`、`base_com` 已关闭。地面材质的静、动摩擦系数均为 1.0。

* 辅助事件设置为 `target_height=0.8 m`、`strength=1.0`，旋转轴和目标角度统一读取命令配置。

| 辅助 | 目标速度 | 生效条件 |
| --- | --- | --- |
| 向上 | `sqrt(2*g*max(剩余高度,0))` | 已触发、尚未完成转角、低于目标高度且向上速度不足 |
| 沿目标轴旋转 | `clip(5*剩余转角,0,8)` rad/s | 已触发、尚未完成转角且沿轴角速度不足 |

辅助直接写入根速度，仅补充不足部分，不主动制动，不控制落地。每回合只抽样一次，未抽中也不会重试。

## Terminations

| 配置项 | 函数 | 条件 |
| --- | --- | --- |
| `time_out` | `time_out` | 回合达到 5 s，标记为超时截断 |
| `base_contact` | `illegal_contact` | `base / hip / thigh / calf` 匹配部位的接触力超过 1 N |

* 腾空判定：触发后，所有脚的接触力均不超过 1 N，且基座高于环境原点 0.5 m。

* 完成判定要求同时满足：

- 累计转角与目标的误差小于 `0.25 rad`。
- 四只脚的接触力均超过 `1 N`。

满足完成条件不会结束回合；同一回合只发放一次 `flip_success` 奖励。

## Curriculum

- 辅助课程在事件内逐步检查：训练轮数小于 500 时启用，第 500 轮起关闭。
- 命令实际触发 1 s 后仍未达到腾空条件，以 0.5 概率补充一次速度，并在下一控制步扣 2 分。
