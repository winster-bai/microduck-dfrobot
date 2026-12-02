# microduck-dfrobot

针对 **飞特 HD1910 舵机** 版 Microduck 鸭子机器人的强化学习训练与部署工程。

本仓库 fork 自 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck)（官方用 Dynamixel XL330），
在其基础上适配了飞特 HD1910 硬件，并打通了一条**自己训练新动作 → 导出 ONNX → 命令行直接部署到真机**的完整流程（无需官方 Studio、无部署白名单限制）。

- 基于 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）+ PPO（rsl_rl），50 Hz 训练，导出 ONNX 部署。
- 机器人：约 800 g、约 25 cm 的双足机器人，14 个舵机。
- 训练需要 NVIDIA CUDA GPU（或用 `--hf-jobs` 提交 Hugging Face Jobs）。

## 文档导航

| 文档 | 用途 |
|---|---|
| **[新手复现指南_训练并部署一个新动作.md](新手复现指南_训练并部署一个新动作.md)** | 手把手：从零训练一个新动作并部署到真机（**先读这个**） |
| [training_from_scratch_zh.md](training_from_scratch_zh.md) | 训练原理详解（奖励设计、域随机化、sim2real，每个数值标注代码出处） |
| [AGENTS.md](AGENTS.md) | 项目沉淀的奖励设计与 sim2real 经验（英文 playbook） |
| [README.upstream.md](README.upstream.md) | 上游官方 README |

## 快速开始

```bash
# 1. 装 uv 并同步依赖（ARM 机器首次先 export UV_HTTP_TIMEOUT=600）
uv sync

# 2. 列出所有任务
uv run list-envs

# 3. 冒烟测试（必做，几分钱排掉 95% 配置错误）
uv run train Mjlab-Sway-Flat-MicroDuck-HD1910 --env.scene.num-envs 64 --agent.max_iterations 5

# 4. 正式训练（4096 环境；无 GPU 加 --hf-jobs）
uv run train Mjlab-Sway-Flat-MicroDuck-HD1910 --env.scene.num-envs 4096

# 5. 回放看视频
uv run play Mjlab-Sway-Flat-MicroDuck-HD1910 --checkpoint-file logs/sway/<时间戳>_sway/model_XXXX.pt

# 6. 导出 ONNX（归一化器已烘焙进模型，接口 obs[1,61]→act[1,14]）
uv run scripts/export.py Mjlab-Sway-Flat-MicroDuck-HD1910 --checkpoint-file ...
```

部署到真机（纯命令行，走自建无白名单 robotd）：脚本和**编译好的 robotd** 都在 [`deploy/`](deploy/)。
1. 一次性把自建 robotd 移植到鸭子：`cd deploy && ./install_robotd.sh`（无需自己编译，仓库自带二进制）。
2. 把 `.onnx` 传到鸭子，`./run.sh load <onnx>` 装进 walk 槽，`./run.sh fwd`（走路）或 `./run.sh sway 4 16`（周期动作）驱动。

完整三段式流程（本地训练调试 → 移植 robotd → 运行 ONNX）见
[新手复现指南](新手复现指南_训练并部署一个新动作.md) 第 8 节，部署细节见 [`deploy/README.md`](deploy/README.md)。

## 工程结构

```
src/mjlab_microduck/
├── tasks/
│   ├── mdp.py                      # 所有自定义奖励/事件/观测/命令/课程函数
│   ├── microduck_velocity_env_cfg.py   # 行走主配方，也是其他任务的共享基座
│   ├── microduck_sway_env_cfg.py       # 左右摇摆（新动作范例，复现指南主线）
│   ├── microduck_*_env_cfg.py          # 其他任务（squat/bow/standup/sitstand/...）
│   └── __init__.py                 # 任务注册
├── robot/microduck_constants.py    # 机器人配置、HOME 站姿、BAM 执行器
├── actuator/friction_dr_bam.py     # BAM 舵机模型 + 摩擦随机化 + 齿隙编码器
├── export.py                       # ONNX 导出（烘焙归一化器）
└── publish/                        # 发布到 Hugging Face Hub
scripts/                            # 导出/推理/sim2real 对比工具
tests/                              # CPU 配置不变量 + 奖励回归测试（uv run --with pytest pytest tests/）
```

## 关键不变量（改代码别踩）

- **观测固定 61 维**：48 本体感知 + 13 命令块 `[twist(3), head_pose(4), body_pose(6)]`，策略家族共享以便热切换。不用的命令槽零填充，不要删。
- **动作 14 维 = HOME + 策略输出**，训练中不做低通滤波（保持训练/部署一致）。
- **执行器是 BAM**（电压控制 XL330/HD1910 模型），关节摩擦随机化要乘 `friction_scale`。
- **ONNX 必须用 `scripts/export.py` 导出**（归一化器烘焙进模型），不要手动转 checkpoint。
- 被动关节一律 `passive_*`，选关节用正则 `^(?!passive_).*`，别硬编码索引。

详见 [新手复现指南](新手复现指南_训练并部署一个新动作.md) 与 [AGENTS.md](AGENTS.md)。

## 许可

见 [LICENSE](LICENSE)。本仓库基于 pollen-robotics/microduck 的开源协议衍生。
