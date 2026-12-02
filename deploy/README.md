# deploy/ — robotd 移植 + 真机命令行部署

两部分：
1. **移植自建 robotd 到鸭子**（一次性）：仓库自带编译好的无白名单 robotd，一键装到机器人，无需你自己编译。
2. **部署运行 ONNX**：把训练好的模型装进 robotd 并驱动运动。全程命令行，不需要 Studio、不需要打包 zip。

## 文件
- `robotd/robotd` — **编译好的自建 robotd**（aarch64，无白名单，飞特 HD1910 驱动 + busStatus），`robotd/robotd.sha256` 是校验值
- `install_robotd.sh` — 一键把上面的 robotd 移植到鸭子（本地运行）
- `lib_rpc.py` — robotd JSON-RPC 客户端（被 move.py/sway.py 调用）
- `move.py` — 走路/移动：init → enable → 发 twist 速度命令 → 收回
- `sway.py` — 相位驱动周期动作（如摇摆）：装模型 → init → enable → 发相位 twist → 收回
- `run.sh` — 真机上一键入口，包装 load/move/sway/reset/relax

## 第一步：移植 robotd（一次性，在本地电脑运行）
```bash
sudo apt install sshpass          # 若没有
cd deploy
./install_robotd.sh               # 默认连 192.168.10.125 / radxa / dfrobot2026
# 或指定: ./install_robotd.sh <机器人IP> <ssh用户> <ssh密码>
```
脚本会：上传 robotd → 备份鸭子原版为 `robotd.bak`（仅首次，保护原版）→ 安装 → 重启 → 校验 sha 和服务状态。
看到 `✅ 移植成功` 即可。回滚原版的命令脚本末尾会提示。

> 为什么要移植：鸭子原装的 robotd 有**部署白名单**，只认官方模型。自建版去掉白名单，才能装你自己训练的 ONNX。

## 前提（部署运行前）
- 机器人 robotd 是**自建版**（上面移植过即是）。核对：
  ```bash
  sha256sum /opt/robot/feetech-ft5-r5/robotd   # 应等于 deploy/robotd/robotd.sha256
  ```
- 机器人**放地上/垫稳、人守电源**，异常随时 `./run.sh relax` 或断电。

## 部署一个模型（完整流程）
```bash
# 1) 训练机：把脚本和模型拷到机器人
scp -r deploy radxa@<机器人IP>:/tmp/deploy
scp 你的.onnx radxa@<机器人IP>:/tmp/x.onnx

# 2) 机器人上：模型放持久目录（/tmp 重启会清空）
ssh radxa@<机器人IP>
sudo cp /tmp/x.onnx /opt/robot/feetech-ft5-r5/custom-models/
cd /tmp/deploy

# 3) 装载 + 运行
./run.sh load /opt/robot/feetech-ft5-r5/custom-models/x.onnx   # 装进 walk 槽
#   走路类模型：
./run.sh fwd                      # 前进
./run.sh move 0.15 0 0.5 6        # 自定义 vx vy vyaw t
#   相位驱动周期动作（如 sway 摇摆）：
./run.sh sway 4 16                # 周期4s，摇16s

# 4) 收工
./run.sh reset     # walk 槽恢复官方走路模型
./run.sh relax     # 卸力
```

## 说明
- 走路/站立模型装 **walk 槽**，由 twist 速度命令驱动。
- sway 这种**相位驱动的周期动作**也装 walk 槽（它的 twist 相位模长=1，robotd 判为 walk），
  但要持续发 `[cos(2πφ), sin(2πφ), 0]` 相位信号——这就是 `sway.py` 做的事。
- 速度上限 v≤0.3 m/s、w≤1.5 rad/s（和官方一致，防摔）。
