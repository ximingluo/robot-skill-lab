# Benchmark

> 在相同地形、指令和物理条件下比较模型的速度跟踪表现。

使用 `scripts/benchmark.py` 加载多个训练模型，在同一个仿真实例中并行评测。
第一个传入目录作为基准，输出速度跟踪误差、响应曲线及逐步数据。

## command

在项目根目录执行。以下以 Go2 Rough 任务为例，将示例目录替换为实际训练目录；Bash 和 Fish 示例均可逐行粘贴路径，无需行尾反斜杠。

使用训练目录的相对或绝对路径指定模型，脚本加载各目录中编号最大的 checkpoint。
网络配置取自各自的 `params/agent.yaml`，环境配置统一使用当前注册任务。

Bash：

```bash
runs=(
    logs/rsl_rl/unitree_go2_rough/xxx_baseline
    logs/rsl_rl/unitree_go2_rough/xxx_model_a
    logs/rsl_rl/unitree_go2_rough/xxx_model_b
)
uv run python scripts/benchmark.py --task RobotSkillLab-Velocity-Rough-UnitreeGo2 --runs "${runs[@]}"
```

Fish：

```fish
set runs (string split --no-empty \n '
logs/rsl_rl/unitree_go2_rough/xxx_baseline
logs/rsl_rl/unitree_go2_rough/xxx_model_a
logs/rsl_rl/unitree_go2_rough/xxx_model_b
')

uv run python scripts/benchmark.py --task RobotSkillLab-Velocity-Rough-UnitreeGo2 --runs $runs
```

## Evaluation

- 对比方式：各模型在同一个仿真实例中运行，第一个传入目录作为基准，各模型使用推理模式。
- 统一条件：相同地形、初始姿态与标称物理参数，关闭观测噪声和外力推扰。
- 动作延迟：默认 1 个物理步，通过 `--action_delay_steps` 配置。
- 地形：上台阶、下台阶、随机方块、随机粗糙地面各 2 列，上坡、下坡各 1 列，共 10 列。
- 难度：每列覆盖 `1/3/5/7/9` 五个等级，共 `10 × 5 = 50` 个地形测试位置，通过 `--terrain_levels` 调整。
- 命令：五类各两个方向，共 10 组固定指令；未列出的速度分量均为 `0`：
  - 纵向跟踪：`vx=±0.5 m/s`。
  - 侧向跟踪：`vy=±0.25 m/s`。
  - 转向跟踪：`yaw rate=±0.5 rad/s`。
  - 前进并转向：固定 `vx=0.5 m/s`，`yaw rate=±0.25 rad/s`。
  - 高速纵向跟踪：`vx=±1.0 m/s`。
- 环境数量：地形列 × 难度 × 指令组数，每模型 `10 × 5 × 10 = 500` 个环境；总环境数 = 每模型环境数 × 传入的模型数量。
- 回合时长：每个环境全程保持一组指令，默认上限 10 秒，通过 `--episode_length_s` 调整。
- 数据记录：
  - 逐步数据：每个控制步开始时的目标速度与实际速度。
  - 水平速度误差。
  - 转向速度误差。
  - 完成率。
  - 存活时间。
  - 累计奖励。
- 图表：
  - 条形图：汇总全部地形与指令的速度误差。
  - 折线图：展示难度 5、第 0 列地形、`vx=0.5 m/s` 指令下的目标与实际速度。

## Results

结果保存至 `logs/benchmark/<时间戳>/`：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 测试条件与 checkpoint 路径 |
| `data/episodes.csv` | 各模型、各测试项的回合统计 |
| `data/summary.csv` | 各模型的平均跟踪误差、完成率、存活时间和累计奖励 |
| `data/trajectories.npz` | 逐步目标速度、实际速度、有效步掩码、终止时间与测试项索引 |
| `plots/comparison.png` | 水平及转向速度误差横向条形图，标注相对基准的改善百分比 |
| `plots/response.png` | 固定响应测试的目标及实际 `vx/vy/yaw rate` 曲线 |
