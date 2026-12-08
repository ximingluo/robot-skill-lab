# Climb Task

> 使用 Go2W 从坑底驶向台沿，并使四个轮子支撑在上台面。

## Source

- `src/rslab/tasks/skills/climb` 使用 Isaac Lab 的 Manager-based 环境，参考 M01 `pit_zero_env_cfg.py`。
- `ClimbEnv` 维护上一控制步进度、最佳进度、成功及辅助记录。
- `ClimbSceneCfg` 继承 `SkillsSceneCfg`（基于 `InteractiveSceneCfg`），统一配置地形和射线传感器。

| 任务 ID | 环境配置 | 日志实验名 |
| --- | --- | --- |
| `RobotSkillLab-Climb-UnitreeGo2W` | `climb_env_cfg.py` | `unitree_go2w_climb` |

## command

在服务器项目根目录、已激活的 Isaac Lab 环境中运行。训练默认开启辅助，play 关闭辅助和策略观测噪声。

```bash
# train
isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Climb-UnitreeGo2W \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2w_climb

# play
isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Climb-UnitreeGo2W \
    --experiment_name /root/gpufree-data/logs/rsl_rl/unitree_go2w_climb \
    --viz newton \
    --num_envs 32
```

默认 4096 环境、1500 轮；PPO 每轮采集 24 步，网络为 `[512, 256, 128]`。

## Rewards

`dt` 为控制步长；轮子进度为归一化抬升高度乘以台沿接近系数；`p` 为四轮平均进度。

| 奖励配置项 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `alive` | 1 | `I(not terminated)` | 奖励存活 |
| `joint_deviation_l1` | -0.1 | `sum(abs(q_hip-q_default))` | 约束 hip 关节偏离默认姿态 |
| `feet_progress` | 5 | `(p-prev_p)/dt` | 奖励净进度，退回扣分；成功后冻结 |
| `climb_success` | 0.5 | `I(first_success)/dt` | 四轮首次支撑在上台面，一次性奖励 |
| `heading_l2` | -0.1 | `wrap(yaw)² × I(pit)` | 坑地形上保持世界 +X 朝向 |
| `assistance_cost` | -0.5 | `I(上一控制步施加辅助)/dt` | 一次性辅助扣分 |
| `track_lin_vel_xy_exp` | 1 | `exp(-sum((v_cmd-v_xy)²)/0.5²)` | 跟踪平面速度 |
| `track_ang_vel_z_exp` | 0.5 | `exp(-(w_cmd-w_z)²/0.5²)` | 跟踪转向速度 |
| `dof_torques_l2` | -1e-7 | `sum(torque²)` | 仅腿关节 |
| `dof_acc_l2` | -1e-7 | `sum(joint_acc²)` | 仅腿关节 |
| `joint_acc_wheel_l2` | -1.5e-9 | `sum(wheel_acc²)` | 仅轮关节 |
| `action_rate_l2` | -0.01 | `sum((action-prev_action)²)` | 平滑腿与轮动作 |
| `dof_pos_limits` | -2 | 软限位外的位置偏差之和 | 仅腿关节 |
| `undesired_contacts` | -1 | 接触力超过 1 N 的非轮子部位数量 | 惩罚非期望接触 |

奖励按 `weight × dt × reward` 累加；进度和一次性奖励除以 `dt` 抵消时间缩放。
- 不使用左右轮同步缩放和超高惩罚。
- 速度跟踪在全部地形上生效。

## Observations

两组均使用单帧观测，按配置顺序拼接，没有历史堆叠。高度扫描仅供 critic 使用。

- Actor：`policy` 组，共 56 维，按下方顺序拼接七项观测。
- Critic：`critic` 组，共 250 维，在七项无噪声观测后依次追加 `height_scan`、`climb_progress`。
- `height_scan`：[地形高度扫描，裁剪至 [-2, 2]]，共 187 维，仅供 critic 使用。
- `climb_progress`：[四轮进度、成功、辅助标志、坑深]，共 7 维，仅供 critic 使用。

```python
policy_obs = torch.cat(
    [
        group_obs["base_lin_vel"],        # 3: Base-frame linear velocity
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
| `base_lin_vel` | `[-0.1, 0.1]` | None |
| `base_ang_vel` | `[-0.2, 0.2]` | None |
| `projected_gravity` | `[-0.05, 0.05]` | None |
| `joint_pos` | `[-0.01, 0.01]` | None |
| `joint_vel` | `[-1.5, 1.5]` | None |
| `command`, `actions` | None | None |
| `height_scan` | Not included | None |
| `climb_progress` | Not included | None |

- `joint_pos` 仅包含腿关节；轮角不参与观测，轮速保留。
- 高度扫描范围为 1.6 × 1.0 m，分辨率 0.1 m。

## Actions

腿部使用关节位置动作，四个轮子使用关节速度动作，共 16 维。

```text
target_leg_pos = default_leg_pos + 0.25 * action_leg
target_wheel_vel = 10.0 * action_wheel
```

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

坑地形只采样非负前向速度，横向速度为零，目标航向固定世界 +X。

## Events

| 时机 | 配置项 | 当前行为 |
| --- | --- | --- |
| `startup` | `physics_material` | 静摩擦 0.8、动摩擦 0.6、恢复系数 0 |
| `reset` | `base_external_force_torque` | 清零外力、外力矩 |
| `reset` | `reset_base` | 恢复默认根状态和环境原点，XY 各随机偏移 ±0.5 m，不额外随机航向和速度 |
| `reset` | `reset_robot_joints` | 默认关节位置乘以 `[0.9, 1.1]`，速度为零 |
| `interval` | `assistance` | `assist_climb` 筛选滑落环境，抽签后一次性修正根速度 |

- 质量和质心随机化已关闭。
- 辅助对象：坑地形、尚未成功、本回合未抽签的环境。
- 滑落条件：最高总轮进度至少 0.4，当前下降至少 0.2。
- 每回合只抽签一次，未抽中不重试。

- 辅助目标：台沿前方 0.3 m、台面上的默认机身高度，保持当前 Y 位置。
- 水平速度：位置误差反馈，限幅 ±3 m/s。
- 向上速度：按剩余高度作弹道估计。
- 俯仰速度：姿态误差反馈，限幅 ±3 rad/s。
- 一次性设置速度，不持续恢复，也不只补充速度不足部分。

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
| 初始最高等级 | 5 |
| 平地 / 粗糙 / 坑比例 | 0.125 / 0.125 / 0.75 |
| 粗糙高度范围 | 0.02–0.10 m |
| 坑深范围 | 0.05–1.5 m |
| 坑底宽度 | 4 m |
| 轮半径 | 0.086 m |

使用标准单层 `MeshPitTerrainCfg`，未叠加参考任务自定义的坑底噪声。

- 坑地形：无辅助成功升阶；无辅助且有移动命令但失败则降阶；辅助回合不改变等级。
- 其他地形：按位移与目标速度调整等级。
- 辅助概率在前 500 轮从 0.2 升到 0.4，再余弦下降至 0；按每轮 24 步换算。
- Play 关闭辅助和地形课程。日志记录成功率、无辅助成功率及地形等级。
