# DeepMimic Motion Tracking Task

## Source

[DeepMimic][deepmimic-paper] 使用参考运动定义模仿目标，在物理仿真中训练控制策略。
本仓库的实现从 [MimicKit][mimickit] 复制、适配，环境继承 Isaac Lab 的 `DirectRLEnv`。
原论文代码见 [DeepMimic repository][deepmimic-code]。

> 本文介绍代码结构、模块职责及数据处理流程。

## Structure

> 实现分为强化学习任务与参考运动处理两部分。
> Isaac Lab 提供实际机器人状态，参考运动系统计算目标状态。

```text
src/rslab_mimic/deepmimic/
├── deepmimic_env_cfg.py        # 场景和任务配置
├── deepmimic_env.py            # 训练环境，连接仿真状态与参考状态
└── utils/
    ├── char_utils.py           # 身体观测、坐标系变换
    ├── torch_util.py           # 四元数、旋转编码、采样运算
    └── anim/
        ├── motion.py           # 单条运动数据与文件读写
        ├── motion_lib.py       # 多条运动的加载、采样和按时间查询
        ├── usd_char_model.py   # 从 USD 读取参考骨架
        └── kin_char_model.py   # 骨架数据、关节表示转换和正向运动学
```

具体任务配置与 Gym 注册位于 `src/rslab/tasks/tracking/deepmimic/config/g1/`。

## Reference data

环境使用三类数据：

| 数据 | 内容 | 来源 |
| --- | --- | --- |
| 实际状态 | 机器人当前的根部、关节和身体状态 | `self.robot.data`，由仿真器提供 |
| 参考状态 | 当前运动时刻的目标姿态与速度 | 运动库查询和参考 FK |
| 策略动作 | 电机的关节位置目标 | 策略输出，经环境裁剪后执行 |

## Environment step

一次控制步由 `DirectRLEnv` 调度，任务函数依次处理：

```text
策略动作
  → _pre_physics_step()    裁剪位置目标
  → _apply_action()        写入电机位置目标，每个物理子步执行
  → _get_dones()           更新参考状态，然后判断终止与超时
  → _get_rewards()         对照参考缓存计算跟踪奖励，可选记录日志
  → _reset_idx()           对需要重置的环境执行重置
  → _get_observations()    返回下一次策略输入
```

默认物理步长为 `1/120 s`、`decimation=4`，一次控制步推进四个物理步。
动作是按运动自由度顺序排列的绝对关节位置目标，不是相对默认姿态的增量。
电机类型、刚度和阻尼由具体机器人配置决定。

### Reference update

每个并行环境独立维护运动编号 `_motion_ids` 和时间偏移 `_motion_time_offsets`：

```python
motion_time = episode_length_buf * step_dt + motion_time_offset
```

`_update_ref_motion()` 查询当前运动帧，计算参考身体 FK，更新 `_ref_*` 缓存。
奖励、终止和日志读取同一时刻的缓存，避免各自重新查询和计算。

| 缓存 | 含义 |
| --- | --- |
| `_ref_root_pos`、`_ref_root_rot` | 参考根部位置和旋转 |
| `_ref_root_vel`、`_ref_root_ang_vel` | 参考根部线速度和角速度 |
| `_ref_joint_rot` | 各非根部关节的局部旋转，包含固定连接 |
| `_ref_dof_pos`、`_ref_dof_vel` | 实际可控制自由度的位置和速度 |
| `_ref_body_pos`、`_ref_body_rot` | FK 得到的各身体位置和旋转，包含根部 |

`joint_rot` 用于运动插值、旋转误差和 FK；`dof_pos` 用于电机控制与关节状态写入。
固定连接占用骨架关节索引，不占控制自由度。

### Observations

`_compute_obs()` 按配置拼接以下三类特征，生成 `policy` 观测张量：

| 部分 | 处理位置 | 内容 |
| --- | --- | --- |
| `char_obs` | `char_utils.compute_char_obs()` | 根部高度、旋转、速度、关节旋转和速度、关键身体相对位置 |
| `phase_obs` | `_compute_phase_obs()` | 当前播放进度，以及可选的正弦/余弦编码 |
| `tar_obs` | `_fetch_tar_obs_data()`、`_compute_tar_obs()` | 查询未来时刻、计算 FK，再编码参考根部与身体姿态 |

以下示例省略各项特征的计算，保留 `_compute_obs()` 的拼接顺序和配置条件：

```python
# char_obs、phase_obs 和 tar_obs 已完成各自的坐标变换与特征编码。
obs_parts = [char_obs]  # 当前身体状态
if self.cfg.enable_phase_obs:
    obs_parts.append(phase_obs)  # 当前运动相位
if self.cfg.enable_tar_obs:
    obs_parts.append(tar_obs.flatten(start_dim=1))  # 展平未来参考帧及其特征

obs = torch.cat(obs_parts, dim=-1)  # 沿特征维拼接，保留环境批次维
observations = {"policy": obs}  # _get_observations() 返回的观测组
```

默认观测包含当前身体状态与运动相位，启用 `enable_tar_obs` 后，追加未来参考姿态。

`char_utils.py` 提供两类坐标变换：朝向坐标变换消除 yaw，保留俯仰和侧倾，用于观测与奖励；
`convert_to_local_root_body_pos()` 消除完整根部旋转，用于局部模式下的姿态终止判断。

## Utils

`utils` 包含运动数据、骨架运动学和张量运算三类辅助功能。
`anim` 管理参考运动及骨架；`char_utils.py` 构造身体观测和坐标表达；
`torch_util.py` 提供底层数学运算。四元数统一采用 `xyzw` 顺序。

### motion.py

表示单条运动及其文件格式。

| 接口 | 处理内容 |
| --- | --- |
| `LoopMode` | 定义末帧保持 `CLAMP` 与循环播放 `WRAP` |
| `Motion` | 保存循环模式、帧率和运动帧数组 |
| `load_motion()`、`Motion.save()` | 读取和写入 `.pkl` 运动文件 |
| `get_length()` | 根据帧数和帧率计算运动时长 |

该文件负责原始运动数据读写，时间采样与插值由 `MotionLib` 实现。

### motion_lib.py

管理运动集合，并将离散运动帧转换为按时间查询的参考状态。

| 功能 | 主要接口 | 处理内容 |
| --- | --- | --- |
| 数据集加载 | `_fetch_motion_files()`、`_load_motion_pkl()` | 解析运动路径和权重，加载并合并帧数据；分布式运行时按进程划分运动集合 |
| 帧数据转换 | `extract_pose_data()`、`_extract_frame_data()` | 分离根部位置、根部旋转和关节自由度，转换为计算所需的张量与四元数 |
| 数据预处理 | `_process_data()` | 建立各运动的帧索引、时长、速度及循环位移，归一化采样权重 |
| 运动与时间采样 | `sample_motions()`、`sample_time()` | 按权重选择运动，在运动时间范围内采样 |
| 相位计算 | `calc_motion_phase()` | 将时间转换为运动进度，按循环模式执行截断或取模 |
| 帧定位与插值 | `_calc_frame_blend()`、`calc_motion_frame()` | 定位相邻帧，计算插值比例，返回参考姿态和速度 |
| 循环位移 | `_calc_loop_offset()` | 根据已播放轮数累计根部水平位移 |
| 自由度转换 | `joint_rot_to_dof()` | 调用骨架模型，将关节旋转还原为自由度向量 |
| 数据查询 | `get_motion_*()`、`get_num_motions()`、`get_total_length()`、`get_num_joints()` | 查询文件、时长、权重、帧维度和集合规模 |

### usd_char_model.py

`USDCharModel` 负责将 USD 刚体和关节描述转换为 `KinCharModel` 的骨架数据。

| 处理 | 主要接口 | 内容 |
| --- | --- | --- |
| 身体与关节提取 | `_extract_body_names()`、`_extract_joint_prims()` | 遍历 USD，获取刚体名称和关节对象 |
| 根部识别 | `load()` | 根据关节父子关系确定根部，建立身体索引 |
| 关节解析 | `_parse_joint()`、`_parse_hinge_joint()`、`_parse_fixed_joint()` | 创建关节类型和旋转轴，处理关节坐标系变换 |
| 锚点读取 | `load()` | 读取父子两侧的局部位置和旋转，构建骨架局部变换 |
| 骨架排序 | `_compute_body_order()` | 深度优先遍历骨架树，重排身体数据并更新父节点索引 |

解析结果包含身体名称、父节点索引、锚点变换及关节对象，随后传入 `KinCharModel.init()`。

### kin_char_model.py

`KinCharModel` 保存骨架结构，并执行关节表示转换和正向运动学。

| 功能 | 主要接口或数据 | 处理内容 |
| --- | --- | --- |
| 关节描述 | `JointType`、`Joint` | 定义根部、旋转关节和固定连接，保存名称、类型、轴与自由度数量 |
| 骨架索引 | `_build_dof_indices()`、`_build_name_body_map()`、`_build_body_children_map()` | 建立关节到自由度、名称到身体、父节点到子节点的映射 |
| 旋转关节数据 | `_build_dof_rot_tensors()` | 缓存旋转关节索引、自由度索引、归一化关节轴和单位四元数 |
| 关节表示转换 | `dof_to_rot()`、`rot_to_dof()` | 在关节角与局部四元数之间转换，固定连接使用单位旋转 |
| 关节速度 | `compute_dof_vel()`、`compute_frame_dof_vel()` | 从相邻姿态的旋转差计算自由度速度 |
| FK 预计算 | `_build_fk_tensors()` | 构建固定旋转的线性变换矩阵、祖先索引和位置计算系数 |
| 批量 FK | `forward_kinematics()` | 沿骨架累计旋转，根据父子锚点计算各身体位置 |
| 查询与操作 | `get_*()`、`set_joint_dof()` | 查询骨架信息，读取和写入自由度向量中的指定关节分量 |
| 文件接口 | `load()`、`save()` | 声明由具体文件格式模型实现的读写接口 |

FK 预计算部分的矩阵分别承担以下作用：

- `_fk_input_mat`：应用固定局部旋转，并整理根部与关节旋转的排列。
- `_fk_jump_ancestors`：按祖先层级累计旋转，计算身体的全局旋转。
- `_fk_quat_mul_mat`：表示四元数乘法的双线性系数。
- `_fk_pos_mat`、`_fk_pos_offset`：根据全局旋转及两侧锚点计算身体位置。

这些数据由骨架结构确定，在初始化时构建，运行时由批量张量运算复用。

### char_utils.py

构造身体观测，并转换根部与身体状态的坐标表达。

| 接口 | 处理内容 |
| --- | --- |
| `compute_char_obs()` | 拼接根部高度、旋转编码、线速度、角速度、关节旋转、关节速度和关键身体相对位置 |
| `convert_to_local_body_pos()` | 将身体位置向量转换到根部朝向坐标系，仅消除 yaw |
| `convert_to_local_root_body_pos()` | 将身体位置向量转换到完整根部坐标系，消除根部全部旋转 |
| `convert_to_local()` | 将根部旋转、线速度、角速度和关键身体位置统一转换到朝向坐标系 |

位置变换接口只执行旋转。相对根部的位置由调用处减去根部位置后传入。

### torch_util.py

提供与环境生命周期无关的张量数学运算。

| 类别 | 主要接口 | 用途 |
| --- | --- | --- |
| 归一化 | `normalize()`、`normalize_angle()`、`quat_unit()`、`quat_pos()`、`quat_normalize()` | 向量归一化、角度规整及四元数单位化与符号统一 |
| 四元数运算 | `quat_conjugate()`、`quat_mul()`、`quat_rotate()` | 旋转求逆、复合旋转和向量旋转 |
| 旋转表示转换 | `axis_angle_to_quat()`、`exp_map_to_axis_angle()`、`exp_map_to_quat()`、`quat_to_exp_map()`、`euler_xyz_to_quat()` | 在轴角、指数映射、欧拉角和四元数之间转换 |
| 旋转误差 | `quat_diff()`、`quat_diff_angle()`、`quat_twist_angle()` | 计算旋转差、误差角度及指定轴的扭转角 |
| 旋转插值 | `slerp()` | 按时间比例插值参考旋转 |
| 旋转观测编码 | `quat_to_tan_norm()` | 将旋转后的 X、Z 基向量拼接为 6D 特征 |
| 朝向处理 | `calc_heading()`、`heading_to_quat()`、`calc_heading_quat_inv()` | 提取 yaw，构造朝向旋转及其逆旋转 |
| 分类采样 | `sample_categorical()` | 通过累计权重和随机数采样运动编号 |

## References

| 来源 | 引入版本 |
| --- | --- |
| [MimicKit][mimickit] | `a2c41528c2a34b638611f6c618e4a59f0e151179` |

[deepmimic-paper]: https://xbpeng.github.io/projects/DeepMimic/index.html "DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills"
[deepmimic-code]: https://github.com/xbpeng/DeepMimic "DeepMimic original implementation"
[mimickit]: https://github.com/xbpeng/MimicKit "MimicKit motion imitation framework"
[env]: ../../src/rslab_mimic/deepmimic/deepmimic_env.py
[cfg]: ../../src/rslab_mimic/deepmimic/deepmimic_env_cfg.py
