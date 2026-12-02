#!/usr/bin/env python3
"""移动测试：init 站立 → enable → 以给定 vx/vy/vyaw 持续发 t 秒 → 收回。
在真机上运行（robotd 必须是自建版）。
用法: sudo python3 move.py <vx> <vy> <vyaw> <t秒>
  vx 前进 m/s(正前)、vy 左移 m/s(正左)、vyaw 左转 rad/s(正左)
  例: sudo python3 move.py 0.2 0 0 5      # 前进0.2m/s，5秒
      sudo python3 move.py 0 0 1.0 4      # 原地左转，4秒
安全上限: v≤0.3, w≤1.5（和官方一致，防摔）。机器人务必放地上/守电源。
"""
import socket, time, sys
from lib_rpc import call, notify, SOCK

vx = max(-0.3, min(0.3, float(sys.argv[1]) if len(sys.argv) > 1 else 0.2))
vy = max(-0.3, min(0.3, float(sys.argv[2]) if len(sys.argv) > 2 else 0.0))
vyaw = max(-1.5, min(1.5, float(sys.argv[3]) if len(sys.argv) > 3 else 0.0))
T = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0

print(f"[move] vx={vx} vy={vy} vyaw={vyaw} 持续 {T}s")
print("① init 站立..."); call("robot.init"); time.sleep(3)
print("② enable 交给走路策略..."); call("robot.enable", {"on": True, "toggle": False}); time.sleep(0.5)

print(f"③ 发送移动命令 {T}s（50Hz）...")
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(3); s.connect(SOCK)
t0 = time.monotonic()
while time.monotonic() - t0 < T:
    notify(s, "robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw})
    time.sleep(0.02)
notify(s, "robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}); s.close()
print("④ 收回 enable..."); call("robot.enable", {"on": False, "toggle": False})
print("完成。如需卸力: sudo robotctl robot relax --yes")
