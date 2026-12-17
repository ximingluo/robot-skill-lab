# Climb Task

> 使用 Go2W 从坑底驶向台沿，并使四个轮子支撑在上台面。

> [!IMPORTANT]
> 1. **核对观测和动作缩放**：本任务曾在关节速度观测未乘以 `0.05` 时出现爬坑成功率断崖下降。
> 2. **设置轮关节惯量**：轮关节附加惯量默认为 0，轮子等效惯量过小时，超速后易出现高频振荡，降低学习效率。

## Source

- `src/rslab_tasks/skills/climb` 使用 Isaac Lab 的 Manager-based 环境，参考 M01 `pit_zero_env_cfg.py`。
- `ClimbEnv` 维护上一控制步的四轮进度、回合内最高总进度、成功及辅助记录。
- `ClimbSceneCfg` 继承 `SkillsSceneCfg`（基于 `InteractiveSceneCfg`），统一配置地形和射线传感器。

| 任务 ID | 环境配置 | 日志实验名 |
| --- | --- | --- |
| `RobotSkillLab-Climb-Go2W` | `climb_env_cfg.py` | `go2w_climb` |

## command

在服务器项目根目录、已激活的 Isaac Lab 环境中运行。训练默认开启辅助，play 关闭辅助和策略观测噪声。

```bash
# train
isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Climb-Go2W \
    --experiment_name /root/gpufree-data/logs/rsl_rl/go2w_climb

# play
isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Climb-Go2W \
    --experiment_name /root/gpufree-data/logs/rsl_rl/go2w_climb \
    --viz newton \
    --num_envs 32
```

默认使用 4096 个环境训练 1500 轮。物理步长为 5 ms，每 4 个物理步执行一次策略（50 Hz）。
PPO 每轮采集 24 个控制步，Actor 和 Critic 的隐藏层均为 `[512, 256, 128]`。

## Rewards

`dt` 为控制步长（0.02 s）。单个轮子的进度等于轮底离坑底的高度除以坑深，再乘以台沿接近系数。
两项均限制在 [0, 1]。接近系数在距台沿最后 0.3 m 内从 0 线性升至 1，越过台沿后保持为 1。
`p` 为四轮实时进度之和，范围为 [0, 4]，非坑地形上为 0。

| 奖励配置项 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `alive` | 0.5 | `I(not terminated)` | 奖励存活 |
| `joint_deviation_l1` | -0.1 | `sum(abs(q_hip-q_default))` | 约束 hip 关节偏离默认姿态 |
| `feet_progress` | 5 | `mean(r_front, r_rear)/dt` | 分轴计算，首次成功后停止计分 |
| `climb_success` | 1 | `I(first_success)/dt` | 四轮首次支撑在上台面，一次性奖励 |
| `heading_l2` | -0.1 | `wrap(yaw)² × I(0.2 < p < 3.8)` | 引导机身朝向世界 +X |
| `assistance_cost` | -1 | `I(上一控制步辅助起跳)/dt` | 每次起跳只扣一次 |
| `track_lin_vel_xy_exp` | 1 | `exp(-sum((v_cmd-v_xy)²)/0.5²)` | 跟踪平面速度 |
| `track_ang_vel_z_exp` | 0.5 | `exp(-(w_cmd-w_z)²/0.5²)` | 跟踪转向速度 |
| `lin_vel_z_l2` | -1 | `v_z²` | 惩罚机身坐标系下的竖直速度 |
| `ang_vel_xy_l2` | -0.025 | `ω_x² + ω_y²` | 惩罚机身绕自身 X、Y 轴的角速度 |
| `dof_torques_l2` | -1e-7 | `sum(torque²)` | 仅腿关节 |
| `dof_acc_l2` | -1e-7 | `sum(joint_acc²)` | 仅腿关节 |
| `joint_acc_wheel_l2` | -1.5e-9 | `sum(wheel_acc²)` | 仅轮关节 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)²)` | 平滑腿与轮动作 |
| `dof_pos_limits` | -2 | 软限位外的位置偏差之和 | 仅腿关节 |
| `undesired_contacts` | -1 | 接触力超过 1 N 的非轮子部位数量 | 惩罚非期望接触 |

奖励按 `weight × dt × reward` 累加。进度和一次性奖励除以 `dt` 抵消时间缩放。速度跟踪在全部地形上生效。

- `feet_progress` 分别计算前轴和后轴的左右轮平均进度增量 `Δ`。每轴得分为
  `r = max(Δ, 0) × (1 - abs(p_left - p_right)) + min(Δ, 0)`，左右不同步只折减正向收益，回退全额扣分。
- 首次成功当步仍计入进度。此后直到回合重置，再次掉坑或爬出都不会扣回或重复发放进度奖励。
  `heading_l2` 仍按实时进度判断，掉入下一个坑时可再次生效。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠。高度扫描仅供 critic 使用。

- Actor：`policy` 组，共 53 维，按下方顺序拼接六项观测。
- Critic：`critic` 组，共 250 维，先读取机身系线速度 `base_lin_vel`，再读取下方六项无噪声观测，最后追加 `height_scan`、`climb_progress`。
- `height_scan`：[地形高度扫描，裁剪至 [-2, 2]]，共 187 维，仅供 critic 使用。
- `climb_progress`：[四轮进度、成功、辅助标志、坑深]，共 7 维，仅供 critic 使用。

```python
policy_obs = torch.cat(
    [
        group_obs["base_ang_vel"],        # 3: Base-frame angular velocity
        group_obs["projected_gravity"],   # 3: Projected gravity in the base frame
        group_obs["joint_pos"],           # 12: Joint positions relative to default
        group_obs["joint_vel"],           # 16: Joint velocities relative to default
        group_obs["actions"],             # 16: Previous actions
        group_obs["command"],             # 3: vx, vy, yaw_rate
    ],
    dim=-1,
)
```

| Observation | Actor training noise (uniform) | Critic noise |
| --- | --- | --- |
| `base_lin_vel` | Not included | None |
| `base_ang_vel` | `[-0.2, 0.2]` | None |
| `projected_gravity` | `[-0.05, 0.05]` | None |
| `joint_pos` | `[-0.01, 0.01]` | None |
| `joint_vel` | `[-1.5, 1.5]` | None |
| `command`, `actions` | None | None |
| `height_scan` | Not included | None |
| `climb_progress` | Not included | None |

- `joint_pos` 仅包含腿关节；轮角不参与观测，轮速保留。
- Actor 和 Critic 的 `joint_vel` 均乘以 0.05。表中为缩放前的噪声，Actor 输入中的关节速度噪声范围为 `[-0.075, 0.075]`。
- 高度扫描范围为 1.6 × 1.0 m，分辨率 0.1 m。高度扫描和轮下射线均启用 `global_world_only`，避免命中机器人自身。

## Actions

腿部使用关节位置动作，四个轮子使用关节速度动作，共 16 维。

```text
target_leg_pos = default_leg_pos + 0.25 * action_leg
target_wheel_vel = 10.0 * action_wheel
```

轮子使用速度控制，`stiffness=0`，`damping=0.5`。Climb 任务将轮关节的 `armature` 设为 0.01 kg·m²。

## Commands

`ClimbVelocityCommand` 继承 `UniformVelocityCommand`，输出机身系 `[vx, vy, yaw_rate]`。

| 参数 | 当前配置 | 说明 |
| --- | --- | --- |
| `resampling_time_range` | `(8, 10)` s | 速度命令重采样间隔 |
| `lin_vel_x`, `lin_vel_y` | `(-1, 1)` m/s | 平地和粗糙地形的采样范围 |
| `ang_vel_z` | `(-1, 1)` rad/s | 转向限幅；航向控制生成转向指令 |
| `heading` | `(-3.14, 3.14)` rad | 普通地形目标航向 |
| `heading_control_stiffness` | 0.5 | 航向误差反馈增益 |
| `rel_standing_envs` | 0.05 | 站立命令比例 |
| `min_command_norm` | 0.1 | 小幅命令归零 |

坑地形只采样非负前向速度，横向速度为零，目标航向固定为世界 +X。爬上平台后仍沿用同一套采样规则。

## Events

| 时机 | 配置项 | 当前行为 |
| --- | --- | --- |
| `startup` | `physics_material` | 静摩擦 0.8、动摩擦 0.6、恢复系数 0 |
| `reset` | `base_external_force_torque` | 清零外力、外力矩 |
| `reset` | `reset_base` | 恢复默认根状态和环境原点，XY 各随机偏移 ±0.5 m，不额外随机航向和速度 |
| `reset` | `reset_robot_joints` | 默认关节位置乘以 `[0.9, 1.1]`，速度为零 |
| `interval` | `assistance` | `assist_climb` 每个控制步检查滑落和俯仰修正条件 |

质量和质心随机化已关闭。辅助使用全局计时器，各环境独立判断是否触发。
当坑内机器人尚未成功、四轮总进度峰值达到 0.4 且从峰值回落至少 0.2 时，每回合只抽签一次，未抽中不重试。

1. **起跳**。取机身到默认站立高度、较低后轮到台面所需抬升量的较大值，按弹道估算向上速度。
   水平目标为前方坑沿外 0.3 m。辅助给出的前向速度上限为 3 m/s，保留更快的已有速度和原有横向速度。
2. **俯仰修正**。起跳后，机身达到距默认站立高度还差 0.6 m 的位置 时，开始逐步修正俯仰角速度，上限为 3 rad/s。
   俯仰角达到 -0.05 rad、修正满 0.8 s 或爬坑成功时停止。

前 250 轮抽签概率从 0.2 线性升至 0.4，随后按余弦曲线衰减到第 500 轮的 0。
此后不再触发新起跳，已触发的俯仰修正仍可完成。

## Terminations

| 配置项 | 条件 |
| --- | --- |
| `time_out` | 回合达到 10 s |
| `base_flipped` | 机身系投影重力 Z 分量大于 0.5 |
| `terrain_out_of_bounds` | 接近生成地形总体边界，缓冲距离 3 m |

关闭 `base_contact` 终止，允许正常攀爬中的机身接触。
成功要求四轮位于原始地形块上台面范围内、轮下射线命中上台面、具有向上支撑力且轮心高度足够。
成功奖励只发一次，不提前结束回合。

## Curriculum

地形在 `ClimbSceneCfg.terrain` 中配置，运行时由 `scene.terrain`（`TerrainImporter`）持有。

| 地形参数 | 当前配置 |
| --- | --- |
| 单块尺寸 | 8 × 8 m |
| 行列数量 | 20 × 10 |
| 训练初始采样等级 | 0–5 |
| 平地 / 粗糙 / 坑比例 | 0.125 / 0.125 / 0.75 |
| 粗糙高度范围 | 0.02–0.10 m |
| 坑深范围 | 0.05–1.5 m |
| 坑底宽度 | 4 m |
| 轮半径 | 0.086 m |

使用标准单层 `MeshPitTerrainCfg`，未叠加参考任务自定义的坑底噪声。

- 坑地形成功后升一级，包括辅助成功。失败时仅在未接受辅助且回合结束时平面指令速度模长 ≥ 0.1 m/s 的情况下降一级。
- 其他地形按机身到地块中心的水平距离升降级。距离超过 4 m 时升级，否则若低于平面指令速度模长乘以 5 s 则降级。
- 通过最高等级 19 后，环境从 0–19 级重新随机采样。回放关闭辅助和课程，从 0–19 级随机选取出生等级。
- `Curriculum/terrain_levels` 统计全部环境的平均等级，`Curriculum/pit_terrain_levels` 仅统计坑环境。
  `Metrics/success_rate` 和 `Metrics/unassisted_success_rate` 均以本次重置的坑环境数为分母，后者只计无辅助成功。
