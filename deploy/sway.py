#!/usr/bin/env python3
"""sway（相位驱动周期动作）测试：装模型到 walk 槽 → init → enable → 发相位 twist → 收回。
在真机上运行（robotd 必须是自建版）。
用法: sudo python3 sway.py <周期秒> <持续秒> [模型路径]
  例: sudo python3 sway.py 4 16      # 4秒一个摇摆周期，共摇16秒
原理: sway 从 obs 的 twist 槽读 [cos(2πφ),sin(2πφ),0]，φ 按周期递增，据此左右摇摆。
      twist 模长=1 会被 robotd 判为 walk，所以模型装 walk 槽。
机器人放地上/垫稳/守电源。
"""
import socket, time, math, sys
from lib_rpc import call, notify, SOCK

PERIOD = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
T = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
MODEL = sys.argv[3] if len(sys.argv) > 3 else "/opt/robot/feetech-ft5-r5/custom-models/sway.onnx"

print(f"[sway] 周期 {PERIOD}s，持续 {T}s，模型 {MODEL}")
print("① 装模型到 walk 槽..."); r = call("robot.loadPolicy", {"slot": "walk", "path": MODEL})
if r is None:
    print("加载失败，退出"); sys.exit(1)
print("② init 站立..."); call("robot.init"); time.sleep(3)
print("③ enable 交给策略..."); call("robot.enable", {"on": True, "toggle": False}); time.sleep(0.5)

print(f"④ 发相位信号摇摆 {T}s...")
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(3); s.connect(SOCK)
t0 = time.monotonic()
while time.monotonic() - t0 < T:
    ph = ((time.monotonic() - t0) / PERIOD) % 1.0
    notify(s, "robot.move", {"vx": math.cos(2*math.pi*ph), "vy": math.sin(2*math.pi*ph), "vyaw": 0.0})
    time.sleep(0.02)
notify(s, "robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}); s.close()
print("⑤ 收回 enable..."); call("robot.enable", {"on": False, "toggle": False})
print("完成。装回官方走路: sudo robotctl policy reset walk ；卸力: sudo robotctl robot relax --yes")
