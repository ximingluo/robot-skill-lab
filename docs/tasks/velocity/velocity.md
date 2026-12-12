# Velocity Tracking Task

## Tasks

- [ANYmal-C](anymal_c.md)
- [Go2](go2.md)
- [Go2W](go2w.md)
- [G1](g1.md)

## Source

`src/rslab/tasks/velocity` 基于 Isaac Lab 3.0 的
Manager-based 速度追踪任务复制、适配。

- 目标为平面线速度和偏航角速度；每 10 秒重采样命令。
- 默认通过航向误差生成偏航角速度，2% 环境使用站立命令。

## Rewards

> Isaac Lab 中，同类任务或机器人可以复用一套奖励函数。
> 调参时，先用默认配置跑出基准结果，再固定其他训练条件，每次只调整一个奖励项的权重，比较策略表现。
>
> 如果时间有限，可以从已有的同类任务配置出发，沿用其中的奖励项和权重，只调整与研究目标直接相关的部分。

以下两项奖励默认关闭。`I` 表示条件成立取 1，否则取 0。
`move = I(命令平面速度 > 0.1)`，`q0` 为默认关节位置。

| 奖励函数 | 权重 | 实现 | 说明 |
| --- | --- | --- | --- |
| `feet_air_time_variance` | 0.0 | `move * (var(air)+var(contact))` | 衡量足间步态时长差异 |
| `stand_still_joint_deviation_l1` | 0.0 | `I(speed<0.06)*sum(abs(q-q0))` | 低速命令下保持默认姿态 |
