# SuperMimic Motion Tracking Task

## Source

SuperMimic 使用物理环境采集运动数据，监督学习更新动力学模型，再通过可微模型展开优化控制策略。
本仓库的实现从本地 SuperMimic 复制、适配。
物理环境使用 Isaac Lab 的 `ManagerBasedRLEnv`。

运动加载、运动命令、正向运动学及 G1 资产参考 [mjlab_research][mjlab-research]。
来源、许可证及适配说明见 [NOTICE][notice] 和 [G1 资产说明][g1-asset]。

> 本文介绍代码结构、模块职责、数据处理流程及训练入口。

## Structure

> 实现分为物理环境采样与世界模型学习两部分。
> Isaac Lab 提供实际机器人状态，SuperMimic 通过可微动力学预测状态并更新策略。

```text
src/rslab_mimic/supermimic/
├── models/
│   ├── networks.py             # 动力学网络、多目标策略网络
│   ├── representations.py      # 状态编码、预测积分和损失计算
│   ├── gencoord.py             # 广义坐标状态布局与转换
│   ├── maxcoord.py             # 最大坐标状态布局与转换
│   └── task_spec.py            # 运动跟踪、速度控制的目标接口
├── storage/
│   └── replay_buffer.py        # 物理轨迹存储与连续窗口采样
├── learners/
│   ├── learner_utils.py        # 优化器更新与 CUDA graph 捕获
│   ├── wm_learner.py           # 世界模型监督学习
│   └── policy_learner.py       # BPTT 与 actor-critic 策略学习
├── runners/
│   ├── supermimic_runner.py    # 采样、学习、日志和模型保存
│   ├── supermimic_player.py    # 策略加载、目标输入和回放历史
│   ├── reset_sampling.py       # 基于回报的运动起始帧采样
│   ├── runner_utils.py         # 训练与导出共用的动作参数提取
│   └── exporter.py             # 策略 ONNX 与部署元数据导出
├── envs/
│   └── world_model_env.py      # 可微动力学展开环境
├── mdp/
│   ├── commands.py             # 参考运动更新、重置与跟踪指标
│   ├── observations.py         # 状态、传感器和目标观测
│   ├── rewards.py              # 物理环境与世界模型共用的跟踪奖励
│   ├── terminations.py         # 跟踪失败、运动结束与超时判断
│   └── events.py               # 摩擦、质心偏移和编码器偏置随机化
└── utils/
    ├── motion_loader.py        # 运动加载、关节重排与参考状态查询
    ├── math.py                 # 可微旋转编码和张量运算
    ├── logger.py               # 回合统计、训练指标与日志输出
    ├── wandb_artifacts.py      # W&B 数据下载与模型上传
    └── kinematics/
        ├── forward_kinematics.py    # 从 USD 提取骨架并计算可微 FK
        └── inverse_kinematics.py    # 从身体旋转和角速度恢复关节状态
```

具体任务配置与 Gym 注册位于 `src/rslab_tasks/tracking/supermimic/`。

## Reference data

训练使用以下数据：

| 数据 | 内容 | 来源 |
| --- | --- | --- |
| 实际状态 | 根部、关节和身体的当前姿态与速度 | Isaac Lab 机器人状态 |
| 参考状态 | 当前及未来运动帧的目标姿态与速度 | `MotionLoader` 与参考 FK |
| 预测状态 | 动力学网络预测并积分得到的下一步状态 | `Dynamics` 与状态表示 |
| 随机化参数 | 摩擦、质心偏移和编码器偏置 | 原生随机化事件，随物理轨迹保存 |

### Motion format

输入采用上游 root/joint NPZ 格式，支持单个文件、文件列表、glob 和上游 packed motion 目录。

- 每条运动至少包含两帧。
- 各片段帧率须一致，且等于控制频率，默认 50 Hz。
- 加载器不执行重采样。
- DeepMimic `.pkl` 运动文件不能直接用于此接口。

下表为 G1 的 NPZ 字段，`T` 表示帧数：

| 字段 | 形状 | 内容 |
| --- | --- | --- |
| `root_pos_w` | `(T, 3)` | 根部 link 的世界位置，单位 m |
| `root_quat_w` | `(T, 4)` | 输入顺序为 `wxyz`，加载时转换为 `xyzw` |
| `root_lin_vel_w`、`root_ang_vel_w` | `(T, 3)` | 根部 link 的世界线速度与角速度，单位 m/s、rad/s |
| `joint_pos`、`joint_vel` | `(T, 29)` | 关节位置与速度，单位 rad、rad/s |
| `joint_names` | 29 个名称 | 用于重排到 Isaac Lab articulation 的关节顺序 |
| `fps` | 标量 | 运动帧率 |

运行时四元数统一使用 `xyzw`，根部与身体速度使用 link 速度。

## Training loop

一次训练迭代由 `SuperMimicRunner` 调度：

```text
Environment observations and reference targets
  → step()                          执行策略，采集并保存物理环境轨迹
  → replay_buffer.sample()          采样连续轨迹窗口
  → world_model_learner.update()    监督更新动力学模型
  → sample_start()                  采样策略展开的起始状态与历史
  → policy_learner.update()         通过可微展开更新策略，按配置更新 critic
  → logger.log()                    按日志周期输出训练指标
  → save()                          按保存周期输出模型与配置
```

两种策略学习方式共用世界模型：

| 学习器 | 处理内容 |
| --- | --- |
| `BpttPolicyLearner` | 沿可微动力学展开回传梯度，优化累计奖励 |
| `ActorCriticPolicyLearner` | 在 BPTT 基础上增加 critic bootstrap，并使用 GAE 目标训练 critic |

### Environment step

物理环境通过 Isaac Lab 管理器处理动作、奖励、终止、重置和观测。

- 控制周期：物理步长为 `0.005 s`、`decimation=4`，一次控制步为 `0.02 s`。
- 动作含义：通过配置的缩放和偏移转换为关节位置目标。
- 动作缩放：物理执行和模型预测各自只应用一次。

`WorldModelEnv.step()` 按以下顺序推进：

```text
Policy actions
  → dynamics()                            预测动力学变化并积分状态
  → joint_state()                         恢复关节位置与速度
  → _compute_term_prob()                  对照当前参考帧计算终止概率
  → compute_wm_reward_from_reference()    恢复身体状态并计算跟踪奖励
  → _compute_commands()                   推进参考运动帧并更新目标窗口
  → _synth_sensor()                       构造当前传感观测
  → get_observations()                    组装下一步策略与 critic 观测
```

- 状态与奖励：`joint_state()` 和 `compute_wm_reward_from_reference()` 由 `self.representation` 提供。
- 历史缓存：在 `_synth_sensor()` 前更新。
- 返回值：`step()` 返回观测、奖励和终止概率。

物理环境与世界模型共用 `mdp/rewards.py` 中的 `tracking_reward()`。
两者均先对照本步参考帧计算奖励和终止，再推进参考运动，保持目标时序一致。

### Observations

| 输入 | 使用者 | 内容 |
| --- | --- | --- |
| `history` | actor | 当前及历史机器人传感状态，默认采用 proprio 输入 |
| `goal_motion`、`goal_velocity` | 对应目标编码器 | 运动跟踪目标或速度控制目标 |
| `rep_state` | dynamics、critic | GenCoord 或 MaxCoord 编码后的状态 |
| `domain_params` | dynamics、critic | 归一化的随机化参数 |

物理环境的 `actor` 观测组按以下顺序拼接。`group_obs` 表示各 observation term 的计算结果：

```python
actor_obs = torch.cat(
    [
        group_obs["projected_gravity"],  # 机身系重力投影
        group_obs["base_ang_vel"],       # 机身系角速度
        group_obs["joint_pos"],          # 相对默认关节位置，包含编码器偏置
        group_obs["joint_vel"],          # 相对默认关节速度
        group_obs["actions"],            # 上一步动作
    ],
    dim=-1,  # 沿特征维拼接，保留环境批次维
)
```

- 观测组噪声：`actor` 组关闭 observation manager 的噪声处理。
- proprio 噪声：由 SuperMimic 在构建策略输入时添加。
- 物理采样历史：由 runner 维护。
- 预测展开历史：由 `WorldModelEnv` 维护。

`WorldModelEnv` 按以下方式组装历史和 critic 观测：

```python
history = self._latest_sensor.unsqueeze(1)  # 当前传感观测，增加时间维
if self.history_length > 1:
    history = torch.cat(
        [self._past_sensors, history],  # 历史帧在前，当前帧在后
        dim=1,  # 沿时间维拼接，形状为 (num_envs, history_length, obs_dim)
    )

critic_obs = torch.cat(
    [
        self.rep_state,       # GenCoord 或 MaxCoord 状态表示
        self._wm_goal_obs,    # 世界模型使用的运动参考目标
        self.domain_params,   # 归一化的随机化参数
    ],
    dim=-1,
)
obs = {"history": history, "critic": critic_obs}
obs.update({f"goal_{name}": goal for name, goal in self._task_goal_obs.items()})
```

这些字段按以下顺序传入 actor：

1. `build_actor_obs_td()` 将字段封装为 `TensorDict`。
2. 各任务编码器将对应的 `goal_*` 编码为目标潜变量。
3. actor 对 `history` 归一化，再展平时间维与特征维。
4. 目标潜变量与展平后的历史拼接，送入 decoder。

`domain_params` 的排列为 `[foot_friction, torso_com_offset_xyz, encoder_bias...]`。

- 参数记录：随机化事件保存实际应用的参数。
- 参数输入：dynamics 和 critic 读取 `domain_params`。
- actor 输入：读取带编码器偏置的传感观测，不直接读取 `domain_params`。
- 后端：材料随机化使用 Isaac Lab Newton 接口。

## Utils

`utils` 提供运动加载、可微运动学、数学运算及日志辅助功能。
状态表示专用的布局与转换位于 `models/gencoord.py` 和 `models/maxcoord.py`。

### motion_loader.py

`MotionLoader` 将运动文件转换为设备上的参考张量，并提供按帧查询的身体状态。

| 接口 | 处理内容 |
| --- | --- |
| `resolve_motion_file()` | 解析文件、文件列表和 glob 路径 |
| `load_clip()` | 读取 NPZ 中的根部、关节、名称和帧率字段 |
| `MotionLoader` | 合并片段、重排关节、转换四元数顺序并记录片段边界 |
| `body_state()` | 查询指定帧的根部和关节数据，通过 FK 返回身体姿态与速度 |

### forward_kinematics.py

`ForwardKinematics` 分两个阶段处理：

- 初始化：从运行中的 USD articulation 提取关节拓扑、局部锚点与旋转轴。
- 运行时：根据根部姿态、根部速度和关节状态，批量计算跟踪身体的世界姿态与速度。

骨架提取使用原生 USD 数据，张量计算保留上游的可微 FK 实现。

### inverse_kinematics.py

`AnalyticIK` 将跟踪身体的旋转和角速度还原为关节位置与速度，供最大坐标表示使用。

- 拓扑准备：复用 FK 提取的关节拓扑，将身体之间的关节链转换为解析求解所需的数据。
- 解的选择：使用关节限位和默认姿态选择解。
- 奇异位置处理：使用阻尼处理梯度及不可辨识的角速度分量。

### math.py

| 类别 | 主要接口 | 用途 |
| --- | --- | --- |
| 旋转表示转换 | `matrix_to_quat()`、`rot6d_to_matrix()`、`quat_to_rot6d()` | 旋转矩阵、四元数和 6D 旋转编码之间转换 |
| 旋转误差 | `rotation_error_magnitude()` | 计算两个旋转矩阵之间的角度误差 |
| 旋转积分 | `rodrigues_precompute()`、`rodrigues_apply()`、`rodrigues_rotate()`、`quat_integrate()` | 计算轴角旋转并积分角速度 |
| 张量乘法 | `small_matmul()` | 使用逐元素计算完成小矩阵乘法，避免 TF32 舍入 |

这些函数用于可微展开，部分实现针对梯度稳定性和 `torch.compile` 的静态形状要求保留了专门处理。

### Logging and artifacts

- `logger.py`：汇总回合奖励、回合长度、学习损失和训练耗时，输出训练日志。
- `wandb_artifacts.py`：处理显式请求的 artifact 下载和模型上传。
- 默认保留控制台输出，并在模型目录 `logs/mimic/supermimic/<experiment_name>/<timestamp>/` 写入 TensorBoard 事件。
  使用 `uv run tensorboard --logdir logs/mimic/supermimic` 查看曲线，横轴为训练迭代数。
- 使用 `--logger console` 仅输出控制台日志，或使用 `--logger wandb` 切换到 W&B。

## Train and play

安装可选依赖后启动训练：

```bash
uv sync --extra supermimic

uv run --extra supermimic python scripts/supermimic/train.py \
    --task RobotSkillLab-SuperMimic-GenCoord-G1 \
    --motion_file /absolute/path/to/motion.npz
```

| 任务 ID | 状态表示 |
| --- | --- |
| `RobotSkillLab-SuperMimic-GenCoord-G1` | 广义坐标，使用根部与关节状态 |
| `RobotSkillLab-SuperMimic-MaxCoord-G1` | 最大坐标，使用跟踪身体状态 |

网页回放使用模型目录中的任务 ID 和策略配置，通过任务注册加载环境并调用原生 `play_mode()`：

```bash
uv run --extra supermimic python scripts/supermimic/play.py \
    --checkpoint /absolute/path/to/checkpoint_directory \
    --num_envs 1 \
    --steps 100000 \
    --viz viser \
    env.sim.physics.solver_cfg.iterations=20
```

## Datasets

原始下载保存在 `dataset/`，转换结果保存在 `database/`，子目录沿用数据集名称：

```text
src/rslab/assets/data/g1/
├── dataset/                         # 原始数据
│   ├── lafan_run1_subject5/
│   │   └── run1_subject5.csv
│   └── bones_seed/
│       ├── g1.tar.gz
│       ├── metadata/
│       └── LICENSE.md
└── database/
    ├── lafan_run1_subject5/          # SuperMimic packed motions
    └── bones_seed/                  # SuperMimic packed motions
```

数据管理：

- LaFAN 单动作：原始数据和转换结果均使用 Git LFS，规则位于 `.gitattributes` 末尾。
- BONES-SEED：通过 `.gitignore` 排除 `dataset/bones_seed/` 和 `database/bones_seed/`。
- 新增大型数据集：按数据集名称分别忽略原始目录和转换目录，共两条规则。
- 缓存和临时文件：不提交下载缓存及转换过程中的临时目录。

转换脚本：

- 入口：`scripts/supermimic/convert_motions.py`。
- 实现：复用 mjlab_research 的转换流程，使用 PyTorch 和 Isaac Lab 数学函数。
- 运行方式：离线处理数据，无需启动仿真。

### Download

[LaFAN1 G1 数据集](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
提供重定向后的机器人轨迹。下载单条跑步动作：

```bash
uvx --from huggingface-hub hf download lvhaidong/LAFAN1_Retargeting_Dataset \
    g1/run1_subject5.csv \
    --repo-type dataset \
    --local-dir src/rslab/assets/data/g1/dataset/lafan_run1_subject5
```

HF CLI 会保留 `g1/` 子目录；转换脚本递归读取输入目录中的 CSV，也支持此前直接下载在目录根部的文件。

[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 需要先在数据集网页接受访问条款，
再使用同一 HF 账号登录。只下载 G1 轨迹、元数据和许可证：

```bash
uvx --from huggingface-hub hf auth login

uvx --from huggingface-hub hf download bones-studio/seed \
    --repo-type dataset \
    --revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 \
    --include 'g1.tar.gz' 'metadata/*' 'LICENSE.md' \
    --local-dir src/rslab/assets/data/g1/dataset/bones_seed
```

该版本的 `g1.tar.gz` 为 23,499,973,647 字节，SHA256 为
`52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a`。
原始数据沿用各自发布方的许可证，不采用本项目代码许可证。

### Data preprocessing

| 数据集 | 输入帧率 | 根部位置 | 根部旋转 | 关节角度 |
| --- | --- | --- | --- | --- |
| LaFAN G1 | 30 Hz | 米 | `xyzw` 四元数 | 弧度，SDK 关节顺序 |
| BONES-SEED G1 | 120 Hz | 厘米 | 外禀 XYZ 欧拉角，角度制 | 角度制，通过 `<joint>_dof` 列名读取 |

BONES 的字段约定见 [NVIDIA G1 CSV preparation](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/seed_g1_csv_preparation.rst)。

转换逻辑参考 mjlab_research 的 `csv_to_npz.py` 和 `pack_motions.py`，来源版本见本文末尾。
保留其重采样和速度计算流程，适配 BONES 输入、Isaac Lab 数学函数及流式打包；不依赖 mjlab、渲染器或 W&B。
转换统一输出 50 Hz、米、弧度和 `wxyz` 四元数：

- 沿用上游 float32 时间网格、线性插值和 SLERP，内部四元数适配为 Isaac Lab 的 `xyzw`。
- SLERP 使用 TorchScript 编译逐帧循环，保留标量点积、分支和运算顺序，避免批量归约改变近重合四元数的判断。
- 线速度和关节速度使用 `torch.gradient`；角速度使用跨两帧的 SO(3) 中心差分，首尾复制相邻差分结果，保持上游约定。
- 差分逐条动作计算，不跨越动作边界；NPY 中仍保存加载器要求的 `wxyz` 四元数。
- LaFAN 保留全部片段。BONES-SEED 在原始 120 Hz 数据上完成全库筛选，再按原顺序将保留的动作转换为 50 Hz。
- 使用 ISA-L 单个后台线程解压 BONES 压缩包，按顺序流式读取，不需要先解压到磁盘，也不生成逐动作 NPZ。
- 临时数据写入输出目录的父目录，完成后才发布 packed 目录。输出路径应为尚不存在的目录。

```bash
uv run --extra supermimic python scripts/supermimic/convert_motions.py \
    --dataset lafan \
    --input src/rslab/assets/data/g1/dataset/lafan_run1_subject5 \
    --output src/rslab/assets/data/g1/database/lafan_run1_subject5

uv run --extra supermimic python scripts/supermimic/convert_motions.py \
    --dataset bones_seed \
    --input src/rslab/assets/data/g1/dataset/bones_seed/g1.tar.gz \
    --output src/rslab/assets/data/g1/database/bones_seed
```

### Flat-ground filtering

过滤参考 [SuperMimic 附录 E](https://arxiv.org/pdf/2610.28480#page=15)。动作名称匹配完整单词，
并用 `content_props` 补充识别箱子、墙壁、椅子、楼梯等支撑物。过滤需要原始压缩包旁的
`metadata/seed_metadata_v004.csv`，也可通过 `--metadata` 指定路径。

MuJoCo 使用本地 G1 模型逐帧做正向运动学。满足任一条件就剔除整段动作。

- 最低 link 原点连续 0.6 秒高于地面 0.20 m。
- 最低 link 原点低于 −0.12 m，或超过 80% 的帧低于 −0.08 m。
- 直立静止时，双脚碰撞胶囊的最低点连续 0.5 秒高于地面 0.02 m。

论文未列出完整关键词及直立、静止阈值。本项目采用骨盆朝上轴与世界竖直轴点积大于 0.9、
骨盆高度大于 0.65 m、根部线速度模长小于 0.15 m/s。剔除原因按动作写入 `rejected.json`，
汇总见 `manifest.json`。

筛选期间顺序缓存通过检查的原始姿态。筛选结束后读取缓存，重采样并计算运动速度，完成后删除缓存。

### Packed motions

可用 `--max_motions 100` 将处理范围限制为前 100 条原始动作，输出到新目录，先验证加载和训练。
默认使用 4 个转换进程，可通过 `--num_workers` 调整，设为 `1` 时使用单进程。压缩包顺序读取，结果按原顺序写入，
最多保留进程数两倍的待处理任务，避免将整个数据集加载到内存。
输出格式直接对应 `MotionLoader` 的 packed 目录分支：

```text
bones_seed/
├── root_pos_w.npy
├── root_quat_w.npy
├── root_lin_vel_w.npy
├── root_ang_vel_w.npy
├── joint_pos.npy
├── joint_vel.npy
├── motion_ends.npy          # 每条动作的独占结束帧索引
├── motion_names.json
├── rejected.json             # BONES-SEED 片段剔除原因
├── joint_names.json
├── fps.npy
└── manifest.json            # 来源路径、转换参数、帧数和输出校验和
```

### train

训练时把目录直接传给 `--motion_file`：

```bash
uv run --extra supermimic python scripts/supermimic/train.py \
    --task RobotSkillLab-SuperMimic-GenCoord-G1 \
    --motion_file src/rslab/assets/data/g1/database/lafan_run1_subject5 \
    --num_envs 2048 \
    --max_iterations 100000 \
    env.sim.physics.solver_cfg.iterations=20 \
    agent.actor_obs=rep_state
```

训练 BONES-SEED 时，将 `--motion_file` 换成 `src/rslab/assets/data/g1/database/bones_seed`。当前 `MotionLoader` 会把全部状态加载到训练设备，
packed 格式减少小文件和转换内存开销，但不会降低训练时参考轨迹的显存占用；
先结合 `manifest.json` 中的总帧数确认设备容量。

## References

| 来源 | 引入版本 |
| --- | --- |
| SuperMimic | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` |
| [mjlab_research][mjlab-research] | `379c55e88b1dec73f93943e524a879b2ebbf45c5` |

[mjlab-research]: https://github.com/HybridRobotics/mjlab_research "mjlab research implementations"
[notice]: ../../src/rslab_mimic/supermimic/NOTICE
[g1-asset]: ../../src/rslab/assets/robots/g1/README.md
