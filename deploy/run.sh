#!/bin/bash
# 真机部署测试一键入口。把 deploy/ 整个拷到机器人上，cd 进去运行。
# 用法:
#   ./run.sh load <onnx路径>              把模型装进 walk 槽
#   ./run.sh fwd                          前进 0.2m/s 5秒
#   ./run.sh back                         后退
#   ./run.sh turn                         原地左转 1.0rad/s 4秒
#   ./run.sh strafe                       左横移 4秒
#   ./run.sh move <vx> <vy> <vyaw> <t>    自定义移动
#   ./run.sh sway [周期s] [持续s] [onnx]  相位驱动摇摆（默认 4 16）
#   ./run.sh reset                        walk 槽恢复官方走路模型
#   ./run.sh relax                        卸力急停
cd "$(dirname "$0")"
case "$1" in
  load)   shift; sudo robotctl policy load walk "$1" ;;
  fwd)    sudo python3 move.py 0.2 0 0 5 ;;
  back)   sudo python3 move.py -0.2 0 0 5 ;;
  turn)   sudo python3 move.py 0 0 1.0 4 ;;
  strafe) sudo python3 move.py 0 0.2 0 4 ;;
  move)   shift; sudo python3 move.py "$@" ;;
  sway)   shift; sudo python3 sway.py "$@" ;;
  reset)  sudo robotctl policy reset walk ;;
  relax)  sudo robotctl robot relax --yes ;;
  *) echo "用法: ./run.sh {load <onnx>|fwd|back|turn|strafe|move <vx vy vyaw t>|sway [周期 持续 onnx]|reset|relax}" ;;
esac
