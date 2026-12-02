# Microduck 强化学习训练详解：从零训练一个会走路的双足机器人

本文以仓库里的主任务 `Mjlab-Velocity-Flat-MicroDuck`（按速度指令行走 + 头部姿态指令）为主线，讲清楚这套代码如何从一个随机初始化的神经网络开始，训练出能在真机上自主移动的策略，以及过程中用到的每一种策略和机制。文中所有数值都直接取自代码，并标注了出处文件，方便对照阅读。

主要参考文件：

| 文件 | 内容 |
|---|---|
| `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py` | 行走任务的完整配置（奖励、观测、命令、域随机化、课程、PPO 超参） |
| `src/mjlab_microduck/tasks/mdp.py` | 所有自定义的奖励、事件、观测、命令、课程函数，以及几个运行时补丁 |
| `src/mjlab_microduck/robot/microduck_constants.py` | 机器人模型、HOME 站姿、BAM 执行器配置 |
| `src/mjlab_microduck/actuator/friction_dr_bam.py` | BAM 舵机模型 + 摩擦随机化 + 齿隙编码器 |
| `src/mjlab_microduck/tasks/symmetry.py` | 61 维观测布局与左右镜像表 |
| `src/mjlab_microduck/tasks/backlash.py` | 齿隙（backlash）变体 |
| `src/mjlab_microduck/export.py` | 导出 ONNX（把观测归一化器烘焙进模型） |
| mjlab 1.3.0 `tasks/velocity/velocity_env_cfg.py` | 上游基础模板，本仓库在其上修改 |
| `AGENTS.md` | 项目沉淀下来的奖励设计和 sim2real 经验 |

---

## 1. 总览

### 1.1 机器人

Microduck 是一个约 800 g、约 25 cm 高的双足机器人，由 14 个 Dynamixel XL330 舵机驱动。关节顺序固定（动作和观测都按这个顺序）：

| 索引 | 关节 | 索引 | 关节 |
|---|---|---|---|
| 0 | left_hip_yaw | 7 | head_yaw |
| 1 | left_hip_roll | 8 | head_roll |
| 2 | left_hip_pitch | 9 | right_hip_yaw |
| 3 | left_knee | 10 | right_hip_roll |
| 4 | left_ankle | 11 | right_hip_pitch |
| 5 | neck_pitch | 12 | right_knee |
| 6 | head_pitch | 13 | right_ankle |

0–4 是左腿，5–8 是脖子和头，9–13 是右腿。头部组件约 280 g，占整机质量约 38%，这一点会反复影响奖励设计。

### 1.2 整体流程

```
 Onshape CAD ──onshape-to-robot──▶ MJCF 模型 (robot_walk.xml 等)
                                         │
                                         ▼
     BAM 舵机模型 (电压控制律 + 反电动势 + 摩擦)  ◀── 真机舵机测量标定
                                         │
                                         ▼
 mjlab ManagerBasedRlEnv（MuJoCo Warp，GPU 上并行 4096 个环境）
   ├─ 动作：14 个关节目标角度（相对 HOME）
   ├─ 观测：actor 61 维 / critic 额外特权信息
   ├─ 命令：速度 twist(3) + 头部姿态(4) + 身体姿态(6)
   ├─ 奖励：速度跟踪 + 姿态 + 步态 + 平滑性 …
   ├─ 域随机化 + 观测噪声 + 延迟
   └─ 课程学习：按训练步数逐步加难度
                                         │
                                         ▼
           PPO（rsl_rl）  actor/critic MLP 512-256-128
                                         │
                                         ▼
      checkpoint (.pt) ──export.py──▶ ONNX（内含观测归一化） [1,61] → [1,14]
                                         │
                                         ▼
     scripts/infer_policy.py CPU 仿真预演 ──▶ 真机运行时 50 Hz 推理、多策略热切换
```

### 1.3 技术栈

- **mjlab 1.3.0**：基于 MuJoCo Warp 的 GPU 并行强化学习框架，采用 Isaac Lab 风格的"管理器"架构（观测、奖励、事件、命令、终止、课程各有一个管理器）。
- **rsl_rl**：PPO 实现。
- **BAM（Better Actuator Models，Rhoban）**：XL330 舵机的物理模型，见第 3 节。
- **wandb**：训练日志（项目 `mjlab_microduck`）。
- **ONNX Runtime**：部署推理。

---

## 2. 第一步：建立机器人仿真模型

### 2.1 MJCF 模型

模型位于 `src/mjlab_microduck/robot/microduck/`，由 Onshape CAD 通过 `onshape-to-robot` 导出，每个模型对应一个 `config_mjcf_*.json`。不同任务使用不同的碰撞体集合：

| 模型 | 用途 | 说明 |
|---|---|---|
| `robot_walk.xml` | 行走任务 | 只保留脚底碰撞，躯干和头部不参与地面碰撞，摔倒"代价低"，仿真也更快 |
| `robot_groundcontact.xml` | 起身、坐站、捡物、踢球、翻滚等 | 精选了会接触地面的部件 |
| `robot_groundcontact_rollers.xml` | 轮滑类任务 | 脚下带被动轮 |
| `robot_allcollisions.xml` | 全碰撞 | 每个零件都有碰撞体 |
| `robot_*_backlash.xml` | 齿隙变体 | 由 `add_backlash.py` 生成 |

所有不受驱动的关节（被动轮、齿隙铰链、下巴连杆）一律以 `passive_` 开头命名。代码里选择舵机关节统一使用正则 `^(?!passive_).*`，这样动作维度始终是 14。

### 2.2 HOME 站姿

`microduck_constants.py` 中的 `HOME_FRAME` 定义默认站姿（STAND2）：

- hip_roll ±0.0873 rad（约 5° 内收，让脚底平贴地面）
- hip_pitch ±0.4579 rad，ankle ±0.4530 rad，knee 约 0
- neck_pitch 和 head_pitch 各 0.3491 rad（20°）

注释记录了一次调整：躯干比旧 HOME 前移约 5 mm，使质心正好落在踝关节轴上方。旧 HOME 质心偏后约 5 mm，导致机器人向后偏，起身策略学会了把头往前低垂当配重。

HOME 有两个作用：它是每个回合的初始关节角，也是动作的零点（动作 = 相对 HOME 的偏移）。

### 2.3 碰撞与摩擦

`FULL_COLLISION` 把两只脚底的接触维度设为 3（带切向摩擦），优先级 1，摩擦系数 1.0；其余碰撞体接触维度为 1。`soft_joint_pos_limit_factor=0.9` 表示把关节限位的 90% 当作软限位，用于 `dof_pos_limits` 惩罚。

---

## 3. 第二步：舵机建模（BAM）

README 的判断是：对这么小的舵机驱动 800 g 的机器人，sim2real 差距的大部分来自执行器。所以这里没有用理想 PD 控制器，而是用 BAM 的 M6 模型把 XL330 模拟到电压控制律这一层：

- 舵机固件的位置环（`kp_fw=200`，与真机固件参数一致）根据位置误差算出 PWM，也就是输出电压；
- 电机电压 → 电流 → 力矩，包含反电动势；
- 摩擦包括库仑摩擦、Stribeck 效应、随负载变化的摩擦。

`microduck_constants.py` 中的配置：

```python
_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330", model="m6",
    target_names_expr=(r"^(?!passive_).*",),   # 只驱动舵机关节
    kp_fw=200.0,
    vin_range=(6.5, 8.2),        # 每个环境的电池电压随机
    vin_drop_gain_range=(0.0, 0.2),  # 负载压降：V_drop = gain * Σ|tau|
    vin_min=6.0,                 # 压降后的电压下限
    delay_min_lag=3, delay_max_lag=6,  # 指令延迟
)
```

也就是说，执行器本身就带了几种域随机化：电池电压、负载压降、指令延迟。

`friction_dr_bam.py` 中的 `FrictionDRBamActuator` 继承 BAM 执行器，增加了每个环境独立的 `friction_scale`，乘在 BAM 与速度无关的摩擦预算（库仑 + Stribeck + 负载摩擦）上。原因是 BAM 接管摩擦计算后，MuJoCo 自带的 `dof_frictionloss` 被清零，直接随机化它不会有任何效果。

使用 BAM 的环境必须注册一个启动事件 `expand_bam_friction_fields`。它本身什么都不做，只是通过装饰器 `@requires_model_fields("dof_frictionloss", "dof_damping")` 告诉 mjlab 为每个并行环境单独展开这两个模型字段，因为 BAM 每一步都要按环境写入它们。

---

## 4. 第三步：定义 MDP（马尔可夫决策过程）

### 4.1 时间尺度

来自 mjlab 基础模板：

- 物理步长 `timestep = 0.005 s`（200 Hz）
- `decimation = 4`，即每 4 个物理步做一次决策，策略频率 **50 Hz**（每步 20 ms）
- 回合长度 `episode_length_s = 20 s`，即 1000 个决策步
- 每个环境每轮迭代采样 `num_steps_per_env = 24` 步

所以课程里写的 `500 * 24` 指的是第 500 次迭代（计数器是环境步数 = 迭代数 × 24）。

### 4.2 动作空间

`JointPositionActionCfg`，`scale = 1.0`，`use_default_offset = True`：

```
关节目标角 = HOME 角度 + 1.0 × 策略输出
```

14 维，单位是弧度。这个目标角送给 BAM 舵机模型，由它模拟固件的位置环。训练中没有对动作做任何低通滤波（AGENTS.md 明确要求保持"未滤波"，否则训练和部署不一致会破坏迁移）。

### 4.3 观测空间：61 维 actor 观测

整个策略家族（行走、起身、坐站、翻滚……）共享同一个 61 维观测布局，这样真机运行时可以随时在不同策略之间热切换。布局见 `symmetry.py`：

| 区间 | 内容 | 维度 | 噪声 | 延迟 / 其他处理 |
|---|---|---|---|---|
| [0:3] | 机体角速度 base_ang_vel | 3 | ±0.03 | 0–1 步随机延迟；IMU 安装误差旋转 |
| [3:6] | 重力在机体系的投影 projected_gravity | 3 | ±0.01 | 0–1 步随机延迟；IMU 安装误差旋转 |
| [6:20] | 关节位置（相对 HOME） | 14 | ±0.001 | 加每个环境固定的编码器偏置 |
| [20:34] | 关节速度 | 14 | ±0.25 | 固定延迟 1 步（模拟固件滑动平均） |
| [34:48] | 上一步动作 | 14 | — | — |
| [48:51] | 速度命令 (vx, vy, ωz) | 3 | — | — |
| [51:55] | 头部姿态命令 (neck_pitch, head_pitch, head_yaw, head_roll) | 4 | — | — |
| [55:61] | 身体姿态命令 (x, y, z, roll, pitch, yaw) | 6 | — | — |

前 48 维是本体感知，后 13 维是命令。几点说明：

- **去掉了机体线速度**。真机上没有可靠的线速度传感器，所以 actor 看不到它（`del cfg.observations["actor"].terms["base_lin_vel"]`）。
- **去掉了地形高度扫描**。真机上没有对应传感器，actor 和 critic 都删掉。
- **重力投影代替加速度计**（`USE_PROJECTED_GRAVITY = True`），它只反映姿态，不受线加速度干扰。真机端由 IMU 姿态解算得到。
- **不用的命令槽位也保留**。行走任务并不真正追踪身体姿态，但仍保留这 6 维并以很小的范围采样，这样输入神经元从一开始就有非零输入，不会变成"死权重"，后续任务可以直接用。

### 4.4 Critic 观测：非对称 Actor-Critic

Critic（价值网络）只在训练时使用，部署时不需要，所以可以看到真实机器人看不到的"特权信息"：

- actor 的全部观测，但**不加噪声**（`enable_corruption=False`）、**不加编码器偏置**、**不加 IMU 安装误差**；
- 机体线速度 `base_lin_vel`；
- 脚离地高度 `foot_height`、腾空时间 `foot_air_time`、是否接触 `foot_contact`、接触力 `foot_contact_forces`。

这种做法叫非对称 Actor-Critic：critic 估值更准，优势函数方差更小，actor 的学习信号更干净；而 actor 只依赖真机能拿到的信息。

critic 中几个来自传感器的项换成了 `_safe` 版本（`foot_contact_forces_safe` 等），把 NaN/Inf 替换成 0。原因是 MuJoCo 在接触退化时，传感器可能先于机器人状态出现非有限值，单个 NaN 就会让 rsl_rl 的 `check_nan` 终止整个训练（2026-08-21 发生过一次）。

### 4.5 命令

**速度命令 `twist`**（`VelocityCommandCommandOnly`，`mdp.py`）：

- 范围固定：vx ∈ [−0.4, 0.4] m/s，vy ∈ [−0.3, 0.3] m/s，ωz ∈ [−1.0, 1.0] rad/s；
- 每 3–8 s 重新采样（基础模板默认）；
- 不用朝向（heading）控制模式，直接给角速度；
- **原地转向桶**：15% 的重采样被强制设为 vx = vy = 0、|ωz| ∈ [0.4, 1.0]。独立均匀采样时"线速度≈0 且角速度较大"只占约 2%，原地转身几乎没被训练过，真机转向又慢又不稳；
- **站立环境比例** `rel_standing_envs`：这部分环境的命令被置为全零，比例由课程从 2% 逐渐升到 25%。

注释里记录了一个教训：早期曾用课程把命令范围扩展到 lin ±0.4 / ang ±2.0，结果难度超出机器人能力，iter 1000 之后奖励和回合长度都下降。改为固定的适中范围后，转向才学得出来。

**头部姿态命令 `head_pose`**（`UniformPoseCommand`）：4 维，相对 HOME 的关节角偏移，每 2–5 s 重采样。初始范围很小（约 ±0.05 rad），由课程逐步扩大到每个关节的机械极限（留约 10% 余量）：neck/head pitch ±1.10 rad，head_yaw ±1.40 rad，head_roll ±0.31 rad。

**身体姿态命令 `body_pose`**：6 维，范围固定很小（±5 mm，±0.05 rad），奖励权重为 0，只为保持观测槽位活着。

### 4.6 重置

每个回合开始时（基础模板 + 本仓库修改）：

- 根位置在 x、y 上随机 ±0.5 m，高度 0.12–0.13 m，偏航角随机；
- 关节置为 HOME，速度为 0；
- `reset_action_history`：清空用于动作变化率等惩罚的历史缓存，避免上一个回合的动作串到新回合；
- 重新采样各种"每回合"的域随机化（第 7 节）。

### 4.7 终止条件

| 终止项 | 条件 | 类型 |
|---|---|---|
| `time_out` | 回合满 20 s | 超时（不算失败，价值会自举） |
| `fell_over` | 躯干倾斜超过 70° | 失败 |
| `out_of_terrain_bounds` | 走出地形边界 | 超时 |
| `nan_state` | 关节/根状态/脚接触力出现 NaN 或 Inf | 失败 |

`nan_state`（`robot_state_is_nan`）检查关节位置速度、根位置姿态速度，以及脚接触传感器的力。一旦物理发散就立即重置，防止 NaN 进入观测缓冲区并污染网络权重。

---

## 5. 奖励函数

奖励是这套代码里最花心思的部分。行走任务的最终奖励表如下（权重来自 `microduck_velocity_env_cfg.py`，未改动的沿用 mjlab 基础模板）：

| 奖励项 | 权重 | 公式 / 含义 | 类别 |
|---|---|---|---|
| `track_linear_velocity` | +2.0 | exp(−(‖v_xy − cmd_xy‖² + v_z²)/0.1) | 任务 |
| `track_angular_velocity` | +2.0 | exp(−((ω_z − cmd_ωz)² + ‖ω_xy‖²)/0.5) | 任务 |
| `head_pose_tracking` | +2.0 | 4 个头颈关节 exp(−(err/0.5)²) 的平均 | 任务 |
| `upright` | +2.0 | exp(−‖g_xy‖²/0.05)，躯干保持竖直 | 姿态 |
| `pose` | +1.0 | 腿部关节相对 HOME 的高斯，站立/行走用不同容差 | 姿态 |
| `air_time` | +3.0 | 每只脚腾空时间在 [0.125, 0.300] s 内时 +1 | 步态 |
| `head_pose_bias` | 0 → +3.0 | −mean(\|1 s EMA 的头部误差\|)，自身返回负值 | 姿态 |
| `body_pose_tracking` | 0 | 仅保留基础设施 | — |
| `foot_clearance` | −2.0 | Σ \|脚高 − 0.02\| × 脚水平速度 | 步态 |
| `foot_swing_height` | −0.25 | 落地时 (峰值高度/0.02 − 1)² | 步态 |
| `foot_slip` | −0.1 | 着地脚的水平速度平方 | 步态 |
| `body_ang_vel` | −0.05 | 躯干 roll/pitch 角速度平方 | 正则 |
| `angular_momentum` | −0.02 | 全身角动量平方 | 正则 |
| `dof_pos_limits` | −1.0 | 关节超出软限位 | 安全 |
| `self_collisions` | −1.0 | 腿与躯干自碰撞次数 | 安全 |
| `action_rate_l2` | −0.1 → −1.0 | ‖a_t − a_{t−1}‖² | 平滑 |

上游的 `soft_landing` 被删除。除 `pose`、`upright` 外，步态相关项都只在命令总量 > 0.01 时生效（`command_threshold = 0.01`），站立时不要求抬脚。

下面逐项解释设计意图。

### 5.1 任务奖励：跟踪速度命令

两项都是高斯形式：误差为 0 时得满分 1，误差越大分数越接近 0。线速度项还顺带惩罚竖直方向速度，角速度项顺带惩罚 roll/pitch 方向的角速度。线速度的 std² 从上游默认的 0.25 收紧到 0.1，因为这个机器人最大速度只有 0.4 m/s，太宽的容差在小误差处几乎没有梯度。

### 5.2 头部姿态跟踪

`head_pose_tracking` 对 4 个关节分别算高斯再取平均。用平均而不是先求平方和，是为了某一个关节误差很大时其他关节仍然有梯度。std = 0.5 rad 很宽：即使命令达到 ±1 rad、策略完全不跟，每个关节也有 exp(−4) ≈ 0.018 的奖励，梯度不会在课程扩大范围后消失。

`pose` 奖励只作用于腿部关节（正则排除了 neck 和 head）。如果头部关节也在 `pose` 里，它会把头拉回 HOME，而 `head_pose_tracking` 把头拉向命令，两者冲突时策略会学成"忽略头部命令"。

### 5.3 头部下垂问题与 EMA 偏置惩罚

这是一个典型的调参教训，代码注释写得很详细：

1. 行走时头部平均向下垂约 15°。
2. 第一反应是收紧 `head_pose_tracking` 的 std（试过 fine_std = 0.1）。结果到 iter 300 时策略完全不走了：腾空奖励从 1.01 降到 0.02，抬脚高度从 15 mm 降到 2 mm。
3. 原因：头占全身 38% 质量，走路时头必然晃动。瞬时的紧容差每步罚 0.77，相当于 `air_time` 奖励的 76%，而且无论怎么走都躲不掉。站着不动得分更高，策略就站着不动。
4. 解决办法：区分"躲得掉"和"躲不掉"的误差。晃动躲不掉，但平均下垂（直流偏置）躲得掉，策略可以把脖子目标角调高一点抵消重力。于是新增 `head_pose_bias_penalty`：对误差做 1 s 时间常数的指数滑动平均（EMA），惩罚 EMA 的绝对值。晃动在平均中相互抵消，只有系统性偏置被收费。用 L1 而不是高斯，是为了在大偏置时梯度仍然恒定。

这项惩罚的权重从 iter 600 才开始打开（见第 6 节），在步态形成之前，姿态精度只会分散注意力。

### 5.4 站姿奖励 `pose`

`variable_posture` 根据命令大小选择容差：命令总量 < 0.01 时用 `std_standing`（更紧，hip_pitch/knee 0.15），否则用 `std_walking`（更松，hip_pitch/knee 0.4，hip_yaw 0.3，ankle 0.25）。hip_roll 在两种情况下都是 0.05，用来保持 5° 内收、防止腿外撇。

### 5.5 竖直奖励 `upright`

权重从默认 1.0 提高到 2.0，std² 从 0.1 收紧到 0.05。注释记录的测量：旧设置下策略带着 2–4° 的前倾行走，被推时约 2/3 的摔倒是向前摔。旧设置下 4° 前倾每步只罚约 0.05，几乎免费；新设置罚约 0.19，足以让躯干在稳态步行时保持水平，推搡恢复时的短暂倾斜仍然负担得起。

### 5.6 步态奖励

- `air_time`（+3.0）：每只脚的当前腾空时间落在 [0.125, 0.3] s 时奖励 1。这直接鼓励"抬脚迈步"，并把步频限制在合理区间。它是让机器人从"拖着脚滑"变成"迈步走"的主要驱动力。
- `foot_clearance`（−2.0）：脚在移动时，高度偏离 2 cm 越多罚得越多（乘以脚速，所以只在挥腿时生效）。目标从 1 cm 提到 2 cm，用来惩罚拖地。
- `foot_swing_height`（−0.25）：落地瞬间检查这一步的峰值高度是否接近 2 cm。
- `foot_slip`（−0.1）：着地脚滑动。权重故意很弱，试过 −1.0，对这个靠脚掌转动来转向的机器人限制太大。

目标抬脚高度只有 2 cm，因为这个机器人的腿很短，实际能抬起 1–2 cm。

### 5.7 正则化与平滑性

- `action_rate_l2`：相邻两步动作差的平方，抑制抖动。从 −0.1 开始，由课程逐步加到 −1.0。
- `body_ang_vel`、`angular_momentum`：轻微抑制躯干晃动和全身旋转。权重很低，AGENTS.md 把它们归为"动作阻断型"正则，太大会阻止必要的动态动作。
- `dof_pos_limits`、`self_collisions`：安全约束。

### 5.8 奖励设计原则（来自 AGENTS.md）

这些规则都是在调试中踩坑得出的：

1. **符号约定**：mjlab 自带的代价函数返回 ≥ 0，配负权重；microduck 自己写的 `*_penalty`、`*_l1` 函数返回 ≤ 0，配正权重。给自取负的惩罚再配负权重，会变成奖励违规行为，策略会刷这个分。检查方法：wandb 中每个惩罚项的 `Episode_Reward/<name>` 必须 ≤ 0。
2. **RL 只优化奖励的字面意思**：任何没约束的自由度都会被钻空子，所以动作的定义要写成硬性的状态门控，而不是靠小惩罚去引导。
3. **不设"头奖"**：到达某个状态后每步都给奖励，会鼓励用任意暴力动作提前到达。
4. **不在坏状态上发正奖励**：否则策略会停在最便宜的坏状态刷分。要奖励"进步量"（基于势函数的塑形）。
5. **平滑项晚点加**：任何在技能探索期就生效的"尝试税"，都会让"什么都不做"成为最优解。
6. **跨环境复制正则权重时比较奖励总量，而不是权重本身**：PPO 看的是相对优势。
7. **高斯 std 取"仍然在乎的误差"量级**；收紧之前先判断误差是策略能消除的还是行为本身固有的。

---

## 6. 课程学习

课程函数在每次重置时被调用，读取全局计数器 `common_step_counter`（= 迭代数 × 24），按阶梯切换参数。阶梯是离散跳变，不是插值。行走任务的课程：

| 课程项 | 控制对象 | 进度（迭代数 → 值） |
|---|---|---|
| `action_rate_weight` | `action_rate_l2` 权重 | 0: −0.1 → 500: −0.2 → 750: −0.4 → 1000: −0.6 → 1250: −0.8 → 1500: −1.0 |
| `standing_envs` | 站立环境比例 | 0: 2% → 500: 5% → 750: 10% → 1000: 15% → 1500: 20% → 2000: 25% |
| `head_pose_range` | 头部命令范围（占最终范围的比例） | 0: 5% → 500: 15% → 1000: 35% → 1500: 65% → 2000: 100% |
| `head_pose_bias_weight` | 头部偏置惩罚权重 | 0–600: 0 → 600: 1.0 → 1000: 2.0 → 1500: 3.0 |
| `com_range` | 躯干质心随机化幅度 | 0: ±3 mm → 500: ±5 mm → 1000: ±10 mm → 1500: ±15 mm |
| `head_com_range` | 头部质心随机化幅度 | 0: ±3 mm → 500: ±5 mm → 1000: ±10 mm |
| `body_pose_range` | 身体命令范围 | 固定很小 |
| `terrain_levels` | 地形难度（仅 Rough） | mjlab 默认：走得好就升级，走不好就降级 |

上游的速度命令课程 `command_vel` 被删除（见 4.5 节）。

设计思路是：**先让机器人学会走，再逐步加难度和约束**。

- 平滑惩罚开始时很轻，步态形成后再收紧；
- 站立比例开始时很低，先把行走学出来，再教"零命令时站稳"；
- 头部命令先在小范围内学，逐步扩大；
- 质心偏移先小后大。注释提到曾经把躯干质心随机化加到 ±30 mm，超出了脚的支撑面（脚跟只在踝关节后方 20 mm），质心可能整个落在支撑面之外，导致策略学出又宽又快的过度反应步态，向后平衡也学不会。策略质量随范围增大而变差，最后上限定为 ±15 mm。

AGENTS.md 给出的判断方法：如果 wandb 中某个指标恰好在课程阶段切换时下跌，说明节奏太快，应该拉长阶段或推迟引入。

---

## 7. 域随机化（Domain Randomization）与 Sim2Real

仿真永远不会和真机完全一致。域随机化的思路是：让每个并行环境的物理参数都略有不同，策略必须在一整族"可能的机器人"上都能工作，真机只是这一族中的一个。

### 7.1 物理参数随机化

| 随机化项 | 范围 | 频率 | 实现 |
|---|---|---|---|
| 躯干质心偏移 | ±3 → ±15 mm（课程） | 每回合 | `dr.body_ipos`，add |
| 头部各刚体质心偏移 | ±3 → ±10 mm（课程） | 每回合 | `dr.body_ipos`，add |
| 躯干质量与惯量 | ×0.95–1.05（同比例） | 启动时固定 | `dr.pseudo_inertia` |
| 关节摩擦（BAM 摩擦预算） | ×0.9–1.1 | 每回合 | `randomize_bam_friction` |
| 转子惯量（armature） | ×0.9–1.1 | 每回合 | `dr.joint_armature` |
| 脚底摩擦系数 | 0.7–1.3 | 启动时固定 | `dr.geom_friction` |
| 电池电压 | 6.5–8.2 V | 每环境 | BAM 执行器 |
| 负载压降增益 | 0–0.2 | 每环境 | BAM 执行器 |
| 舵机指令延迟 | 3–6 个延迟单位 | 每环境 | BAM 执行器 |
| 外力推搡 | 每 3–6 s 给 x/y 方向 ±0.3 m/s 速度突变 | 间隔 | `push_by_setting_velocity` |

几个细节：

- **随机化不能累积**。早期自定义的质心随机化每次在上一次的结果上再加偏移，几个月里所有长时间训练都在悄悄变差。mjlab 1.3.0 的 `dr.*` 在 `add`/`scale` 模式下每次都从编译时的默认值开始，天然不累积；自定义函数必须先恢复再施加（比如 `randomize_bam_friction` 先 `reset_friction_scale` 再设新值）。
- **质量和惯量同比例缩放**，保持物理一致，避免出现不合法的惯量张量。
- **推搡幅度从 ±0.5 降到 ±0.3 m/s**。±0.5 比最大行走速度 0.4 还大，每 3–6 s 来一次，会让策略学成一直紧张兮兮的"摔倒恢复"步态。
- 有几个随机化是关闭的：PD 增益（BAM 下由固件 kp 和电压决定）、关节阻尼（BAM 下 MuJoCo 阻尼被清零，随机化无效）、初始姿态倾斜。

### 7.2 传感器层面的随机化

| 机制 | 参数 | 作用对象 |
|---|---|---|
| IMU 安装误差 | 每个环境一个固定的随机轴旋转，最大 6° | actor 的角速度和重力投影 |
| 编码器偏置 | 每个关节固定偏移 ±0.015 rad（约 ±0.86°） | actor 的关节位置 |
| 观测噪声 | 见 4.3 节表格，均匀分布 | actor |
| IMU 延迟 | 0–1 步（0–20 ms），每 64 步重新抽 | actor 的角速度和重力投影 |
| 关节速度延迟 | 固定 1 步 | actor 的关节速度 |

这些只加在 actor 上，critic 始终看到真值。

需要注意：IMU 误差是零均值随机轴，它训练的是对"误差大小"的容忍度，**不能**补偿真机上系统性的安装偏差。真机板子约 5° 的固定俯仰偏差是在运行时做校准的。

关节速度固定延迟 1 步，是因为 Dynamixel 固件对位置采样做滑动平均来算速度，策略读到的速度大约是一个控制周期之前的值。这也防止策略依赖瞬时速度反馈。

### 7.3 齿隙（Backlash）变体

每个主任务都有一个 `-Backlash-` 版本，比如 `Mjlab-Velocity-Flat-Backlash-MicroDuck`。它在每个舵机关节后串联一个不受驱动的 `passive_<joint>_backlash` 铰链，活动范围 ±1°（总共 2° 间隙），模拟齿轮间隙。

关键细节在于编码器位置：真实舵机的磁编码器装在齿隙的**输出侧**。所以：

- `BacklashEncoderBamActuator`：固件位置环用 `qpos[舵机] + qpos[齿隙]` 作为反馈。电机在间隙里空转时，测得的位置不变，PD 误差也不变；
- 关节观测也换成 `joint_pos_rel_backlash`，读的是同一个"编码器视角"；
- 头部跟踪奖励也测量输出侧角度。如果奖励只看舵机侧，头在间隙里下垂不会被罚，而策略为了补偿把舵机往上偏，反而会被罚；
- 齿隙关节本来就会一直顶在 ±1° 限位上，所以从 `dof_pos_limits` 惩罚中排除。

观测和动作维度不变，导出和运行时不需要任何修改。

### 7.4 粗糙地形（Rough 变体）

`MICRODUCK_ROUGH_TERRAINS_CFG` 是为这个小机器人专门缩小的地形：

| 子地形 | 比例 | 参数 |
|---|---|---|
| 平地 | 25% | — |
| 金字塔台阶 | 25% | 台阶高 0–1.5 cm（上游默认 10 cm） |
| 随机网格 | 30% | 格宽 0.45 m，高度 0–1 cm |
| 金字塔斜坡 | 20% | 坡度 0.03–0.10（约 1.7°–5.7°） |

同时做了几处数值稳定性处理：把地形接触调软（solref 0.02 → 0.04），最大接触数 35 → 200，求解器迭代 10 → 30。原因是盒子拼接的地形边缘容易让接触求解发散出 NaN。倒金字塔台阶被去掉，因为它会把出生点设在坑底以下，机器人会掉穿地面。

---

## 8. 学习算法：PPO

### 8.1 网络结构

`MicroduckRlCfg`（`microduck_velocity_env_cfg.py` 末尾）：

| 组件 | 配置 |
|---|---|
| Actor | MLP 512 → 256 → 128，ELU 激活，输出 14 维高斯分布均值 |
| 动作分布 | 高斯，初始标准差 1.0，所有维度共享一个标量 std（`std_type="scalar"`） |
| Critic | MLP 512 → 256 → 128，ELU，输出标量价值 |
| 观测归一化 | actor 和 critic 都开启（经验均值/方差，训练中持续更新） |

### 8.2 PPO 超参数

| 参数 | 值 | 含义 |
|---|---|---|
| `num_steps_per_env` | 24 | 每轮迭代每个环境采样 24 步 |
| 环境数 | 4096（推荐） | 每轮 4096 × 24 = 98 304 个样本 |
| `num_learning_epochs` | 5 | 每批数据训练 5 遍 |
| `num_mini_batches` | 4 | 每遍分 4 个 mini-batch（每个约 24 576 样本） |
| `learning_rate` | 1e-3，`schedule="adaptive"` | 根据 KL 散度自适应调整学习率 |
| `desired_kl` | 0.01 | KL 目标值 |
| `clip_param` | 0.2 | PPO 裁剪范围 |
| `gamma` | 0.99 | 折扣因子（约 100 步 = 2 s 的有效视野） |
| `lam` | 0.95 | GAE λ |
| `entropy_coef` | 0.01 | 熵奖励，维持探索 |
| `value_loss_coef` | 1.0，裁剪价值损失 | — |
| `max_grad_norm` | 1.0 | 梯度裁剪 |
| `save_interval` | 250 | 每 250 次迭代保存 checkpoint |
| `max_iterations` | 50 000 | 上限，实际按需停止 |

### 8.3 一次迭代做了什么

1. **采样（Rollout）**：4096 个环境在 GPU 上并行，每个跑 24 步。每一步：actor 根据带噪声的观测输出动作分布并采样；BAM 执行器把目标角转成力矩，物理推进 4 个子步；计算各项奖励并加权求和；检查终止，对结束的环境重置并重新随机化。
2. **计算优势**：critic 用特权观测估值，用 GAE(γ=0.99, λ=0.95) 计算每个样本的优势和回报。超时终止的回合会对最后状态的价值做自举，不当作失败。
3. **更新**：5 个 epoch × 4 个 mini-batch，最小化 PPO 裁剪目标 + 价值损失 − 熵奖励；根据 KL 散度调整学习率。
4. **课程**：每次重置时根据当前步数更新课程参数。
5. **记录**：把每个奖励项的回合累计值、终止原因、课程状态写入 wandb。

### 8.4 对称性（可选，默认关闭）

`symmetry.py` 定义了 61 维观测和 14 维动作的左右镜像：左右腿互换，偏航/横滚相关的量取反（角速度的 roll 和 yaw、重力的 y 分量、vy、ωz、head_yaw、head_roll 等）。打开 `ENABLE_SYMMETRY` 后，PPO 会加一个镜像损失（系数 0.5），要求"镜像状态下的动作 = 原动作的镜像"，促使步态左右对称。行走任务默认关闭，不对称的任务（如右脚踢球）绝不能开。

### 8.5 训练稳定性补丁

`mdp.py` 在导入时给上游库打了几个补丁：

| 补丁 | 作用 |
|---|---|
| Patch 1 | `RewardManager.compute` 把 NaN 奖励换成 0。mjlab 在重置前计算奖励，物理发散那一步的奖励可能是 NaN，会一路传到优势、损失、梯度，最终让 std 变成 NaN 或负数而崩溃 |
| Patch 2 | `PPO.compute_returns` 把 NaN/Inf 优势和回报换成 0。课程突然调高某项权重时，价值函数严重偏差，所有 TD 误差同向偏移，优势标准差极小，归一化后数值爆炸 |
| Patch 4 | ONNX 导出时过滤 `passive_*` 关节，保持 14 维元数据 |
| Patch 5 | 设置 `MICRODUCK_WARM_START=1` 时，加载 checkpoint 后把步数计数器和迭代数归零，见第 10 节 |

---

## 9. 从零开始的训练过程

把上面所有机制放到时间线上，一次从零开始的行走训练大致如下（迭代数对应课程表；行为描述是根据奖励结构的推断，具体以 wandb 曲线为准）：

**阶段 0：随机网络（iter 0）**
网络随机初始化，动作标准差 1.0 rad，探索噪声很大。机器人从 HOME 站姿出生，几乎立刻因为乱动而摔倒（倾斜 > 70° 终止）。此时最主要的信号是：活得越久，`upright`、`pose`、速度跟踪等正奖励累积越多。

**阶段 1：学会站住（前几十到几百次迭代）**
策略发现维持接近 HOME 的姿态可以拿到 `upright`（+2）和 `pose`（+1），回合长度开始上升。动作 std 逐渐减小。

**阶段 2：学会迈步（约 iter 0–500）**
98% 的环境收到非零速度命令。要拿到速度跟踪奖励（各 +2），必须移动；`air_time`（+3）专门奖励 0.125–0.3 s 的腾空，推着策略交替抬脚；`foot_clearance` 和 `foot_swing_height` 要求抬到约 2 cm。此时动作平滑惩罚只有 −0.1，扰动也最小（质心 ±3 mm，头部命令 ±5%），给步态探索留出空间。

**阶段 3：步态成形与精细化（约 iter 500–1500）**
课程开始收紧：平滑惩罚逐步升到 −1.0，步态变得不那么抖；站立环境比例升到 20%，策略学会零命令时双脚站稳不乱踏；头部命令范围扩大到 65%；iter 600 起头部偏置惩罚生效，纠正行走时的头部下垂；质心随机化加到 ±10–15 mm。

**阶段 4：鲁棒化（约 iter 1500–2000+）**
所有课程到达终值：头部命令全范围，站立比例 25%，所有域随机化满幅。训练继续进行，策略在各种参数组合下巩固。

**预算**：README 写的是 4096 个环境下约 1–2 小时得到可用步态；AGENTS.md 建议步态类任务训练 4000–6000 次迭代。当前部署的行走策略来自 wandb run `441tzs6d` 的第 3750 次迭代。

### 9.1 看训练日志要注意什么

来自 AGENTS.md：

- 平均奖励上升，**同时**回合长度符合任务预期；
- 每个惩罚项 ≤ 0（否则是符号错误）；
- 主任务项（速度跟踪、`air_time`）确实在增长。总奖励可能只靠正则项上涨，而机器人根本没在走；
- `Episode_Reward/<term>` 记录的是加权后的值，权重为 0 的项永远读数为 0；
- 不同 checkpoint 的行为差别可能很大（比如直走时向左或向右偏），训练指标看不出来，挑 checkpoint 前要跑评测。

---

## 10. 从仿真到真机

### 10.1 冒烟测试

正式训练前先跑 64 个环境、5 次迭代，可以以很低成本发现大约 95% 的配置错误：

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
```

### 10.2 训练与回放

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096
uv run play  Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <entity/project/run_id>
```

没有 GPU 可以加 `--hf-jobs` 提交到 Hugging Face Jobs。

### 10.3 导出 ONNX

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <...> --checkpoint 3750
```

导出图是 `actor(normalizer(obs))`，观测归一化器被烘焙进 ONNX。这一步不能手动转换 checkpoint：在仿真里 `play` 时框架会自动套用归一化器，所以手动转换漏掉归一化器在仿真中看不出来，但到了真机上策略看到的就是未归一化的观测。导出时还会写入来源元数据（task_id、checkpoint 迭代数、checkpoint 的 sha256、导出时的 git commit）。

### 10.4 部署预演

```bash
uv run scripts/infer_policy.py --walking output.onnx
```

在 CPU 版 MuJoCo 中用键盘驱动导出的策略，舵机仍用训练时同一个 BAM M6 模型。可以用 `--vin`、`--vin-drop-gain`、`--kp-fw` 把随机化参数固定到某个值测试，`--save-csv`、`--record` 用于和真机数据对比。多个策略可以同时加载并热切换（walk / stand / sitstand / roulade）。

### 10.5 发布与真机运行

```bash
uv run publish --onnx output.onnx --repo <user>/microduck-my-walk --kind perpetual --slot walk
# 真机上
sudo robotctl policy load walk <user>/microduck-my-walk
```

`publish` 会检查 ONNX 输入输出是否为 `[1,61] → [1,14]`，用合理输入试跑并拒绝 NaN 或常数输出，然后上传到 Hugging Face Hub。真机运行时（`pollen-robotics/microduck` 仓库）以 50 Hz 读取 IMU 和舵机、拼出 61 维观测、跑 ONNX、把 14 个目标角写给舵机。

---

## 11. 进阶：在行走之上构建更多技能

行走配置同时也是其他任务的共享基础（机器人、域随机化、观测、命令）。其他任务大多在它之上修改：

| 任务 | 说明 |
|---|---|
| VelStand | 行走 + 摔倒保护 + 爬起来，一个策略 |
| StandUp | 从趴、仰、坐的姿态站起来 |
| SitStand | 按命令在坐和站之间切换 |
| GroundPick | 蹲下用嘴尖碰地，再站回去 |
| BallKick | 踢球（actor 看不到球） |
| Roulade | 前滚翻后用脚着地 |
| Rollers / Swizzle / RollerCrouch / RollerSlope / RollerStandUp / Spin | 轮滑系列 |

其中用到几个值得一提的机制。

### 11.1 热启动（Warm start）和续训（Resume）的区别

mjlab 的 checkpoint 会保存步数计数器。直接把一个任务的 checkpoint 加载到另一个任务，所有基于步数的课程会在第一次迭代就跳到最终阶段。设置 `MICRODUCK_WARM_START=1` 后，Patch 5 会在加载后把计数器和迭代数归零，保留权重、归一化器和优化器状态，新任务的课程从头开始。

### 11.2 策略蒸馏 + PPO（`distill.py`，VelStand 用）

VelStand 训练时发现：从行走策略热启动后，策略摔倒后永远站不起来。行走策略的动作噪声很低（std ≈ 0.2），躺在地上随机乱动不可能偶然产生"起身一半"，基于进度的起身奖励永远拿不到，也就没有梯度。而现成的起身专家策略在同样的 61 维观测下能 100% 站起来。

解决方案是 DAgger 风格的行为克隆：每次 PPO 更新后，在学生自己采集的观测上：

- 倾斜 > 35° 的帧：让学生动作回归到起身专家（`alpha_stand`）的动作；
- 倾斜较小的帧：让学生动作回归到原来的行走策略（`alpha_walking`，作为"锚"），防止行为克隆把已经学会的行走改坏。第三次实验就发生过这个问题：第一次行为克隆后行走就崩了，摔倒次数 2 → 72；
- 中间区间只由 PPO 负责，奖励塑造的部分（保护性着地、冲击惩罚、起身的最后一段）也由 PPO 负责。

细节见 `docs/velstand_policy.md`。

### 11.3 其他技巧

- **反向课程出生点**：从动作中途甚至快完成的状态开始回合，解决"只学会开头、学不会最后一段"的问题。
- **显式零命令采样**（`zero_command_prob`）：均匀采样几乎不会产生全零命令，而全零恰恰是部署时的空闲状态。
- **斜坡化目标**：对按命令切换的动作，跟踪一个以恒定速率变化的内部目标，提前到达不加分，于是"慢"就是最优解。

---

## 12. 关键机制速查

| 类别 | 机制 | 解决的问题 |
|---|---|---|
| 仿真 | MuJoCo Warp GPU 并行 4096 环境 | 采样速度 |
| 执行器 | BAM 电压控制模型 + 电压/压降/延迟/摩擦随机化 | 小舵机的 sim2real 差距 |
| 执行器 | 齿隙铰链 + 输出侧编码器 | 齿轮间隙 |
| MDP | 61 维共享观测、保留空槽位 | 多策略热切换、避免死权重 |
| MDP | 非对称 Actor-Critic | actor 只用真机可得信息，critic 用特权信息 |
| MDP | 动作 = HOME + 偏移，未滤波 | 训练与部署一致 |
| 命令 | 固定适中速度范围 + 15% 原地转向 + 站立比例课程 | 转向和静止站立都能学到 |
| 奖励 | 高斯跟踪 + 步态项 + 正则 | 学会按命令行走 |
| 奖励 | 头部 EMA 偏置惩罚 | 只罚可消除的误差 |
| 课程 | 平滑性、站立比例、头部范围、质心范围逐步加码 | 先学会再加约束 |
| 鲁棒性 | 质量/惯量/质心/摩擦/转子惯量/推搡随机化 | 适应真机参数偏差 |
| 鲁棒性 | IMU 安装误差、编码器偏置、噪声、延迟 | 适应传感器误差 |
| 稳定性 | NaN 终止、NaN 奖励/优势清零、critic `_safe` 观测 | 物理发散不拖垮训练 |
| 部署 | 归一化器烘焙进 ONNX、发布前形状与冒烟检查 | 防止部署时观测不一致 |
| 迁移 | 热启动、策略蒸馏 + 行走锚 | 在已有技能上叠加新技能 |

---

## 13. 常用命令

```bash
uv run list-envs                                                   # 列出所有任务
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # 冒烟测试
uv run train <TASK_ID> --env.scene.num-envs 4096                   # 正式训练
uv run train <TASK_ID> --env.scene.num-envs 4096 \
    --agent.load-checkpoint model_2999.pt --agent.resume True      # 续训
MICRODUCK_WARM_START=1 uv run train <新任务> ... --agent.resume True  # 跨任务热启动
uv run play <TASK_ID> --wandb-run-path <entity/project/run_id>     # 回放
uv run scripts/export.py <TASK_ID> --wandb-run-path <...>          # 导出 ONNX
uv run scripts/infer_policy.py --walking output.onnx               # CPU 预演
uv run --with pytest pytest tests/                                 # 配置不变量测试（CPU）
```
