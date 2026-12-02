#!/usr/bin/env python3
"""MicroDuck 自建前端的代理服务。

浏览器 ←HTTP→ 本服务 ←unix socket/NDJSON→ robotd

只用标准库。提供：
  GET  /                 → index.html
  GET  /app.js
  POST /api/call         → {"method","params"}，白名单内的 robotd 方法，转发返回结果
  POST /api/sway         → {"action":"start"|"stop","period":秒}，后台以 50Hz 持续发相位 twist
  POST /api/upload       → multipart，上传 onnx 到 custom-models（需写权限；见说明）

sway 驱动：GroundPickPhaseCommand 的相位信号 twist=[cos(2πφ),sin(2πφ),0]，
φ 以 period 秒递增。用独立连接，不占 /api/call 的查询连接。

用法：python3 server.py [--robotd unix:/run/robotd.sock] [--port 8090]
"""
import argparse
import asyncio
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rpc import Conn, RpcError, Timeout, Unreachable

HERE = Path(__file__).resolve().parent
# 用户上传模型的持久目录（radxa 用户可写）
UPLOAD_DIR = Path.home() / "custom-models"

ALLOWED = {
    "robot.health",
    "robot.policies",
    "robot.mode",
    "robot.model",
    "robot.safeToRestart",
    "robot.init",
    "robot.enable",
    "robot.relax",
    "robot.stop",
    "robot.move",
    "robot.pose",
    "robot.head",
    "robot.loadPolicy",
    "robot.reloadPolicies",
}


class RobotdBridge:
    """后台 asyncio 事件循环 + 两条到 robotd 的连接：
    - _conn：HTTP 请求转发（串行）
    - _move_conn：sway 驱动专用（持续发 move，不阻塞查询）
    """

    def __init__(self, addr):
        self.addr = addr
        self._loop = asyncio.new_event_loop()
        self._conn = None
        self._move_conn = None
        self._sway_task = None
        self._drive_mode = None
        self._twist = (0.0, 0.0, 0.0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._conn = Conn(self.addr, name="webui")
        self._move_conn = Conn(self.addr, name="webui-move")
        self._loop.run_forever()

    def call(self, method, params, timeout=3.0):
        fut = asyncio.run_coroutine_threadsafe(
            self._conn.call(method, params, timeout), self._loop
        )
        return fut.result(timeout + 1.0)

    # ── 后台驱动循环 ────────────────────────────────────────────
    # mode="twist"：持续发固定 twist（手柄），set_twist 实时更新
    # mode="phase"：发相位 twist=[cos,sin,0]（sway 等周期动作）
    async def _drive_loop(self, mode, period):
        t0 = time.monotonic()
        try:
            while True:
                if mode == "phase":
                    ph = ((time.monotonic() - t0) / period) % 1.0
                    vx, vy, vyaw = math.cos(2 * math.pi * ph), math.sin(2 * math.pi * ph), 0.0
                else:
                    vx, vy, vyaw = self._twist
                try:
                    await self._move_conn.call(
                        "robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw}, timeout=1.0
                    )
                except (RpcError, Timeout, Unreachable):
                    pass
                await asyncio.sleep(0.02)  # 50Hz
        except asyncio.CancelledError:
            try:
                await self._move_conn.call(
                    "robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}, timeout=1.0
                )
            except Exception:
                pass
            raise

    def drive_start(self, mode, period=4.0):
        async def _start():
            if self._sway_task and not self._sway_task.done():
                self._sway_task.cancel()
            self._drive_mode = mode
            self._sway_task = self._loop.create_task(self._drive_loop(mode, period))
        asyncio.run_coroutine_threadsafe(_start(), self._loop).result(2.0)

    def drive_stop(self):
        async def _stop():
            if self._sway_task and not self._sway_task.done():
                self._sway_task.cancel()
                self._sway_task = None
            self._drive_mode = None
        asyncio.run_coroutine_threadsafe(_stop(), self._loop).result(2.0)

    def set_twist(self, vx, vy, vyaw):
        self._twist = (vx, vy, vyaw)

    def drive_status(self):
        return {"running": bool(self._sway_task and not self._sway_task.done()), "mode": self._drive_mode}


BRIDGE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_file(HERE / "index.html", "text/html; charset=utf-8")
        elif self.path == "/app.js":
            self._send_file(HERE / "app.js", "application/javascript; charset=utf-8")
        elif self.path == "/style.css":
            self._send_file(HERE / "style.css", "text/css; charset=utf-8")
        elif self.path == "/api/models":
            self._handle_models()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/call":
            self._handle_call()
        elif self.path == "/api/drive":
            self._handle_drive()
        elif self.path == "/api/upload":
            self._handle_upload()
        else:
            self.send_error(404)

    def _handle_models(self):
        """列出用户上传的自定义模型（UPLOAD_DIR 里的 .onnx）。"""
        files = sorted(UPLOAD_DIR.glob("*.onnx")) if UPLOAD_DIR.exists() else []
        self._send_json(200, {"ok": True, "result": [
            {"name": f.stem, "path": str(f)} for f in files
        ]})

    def _handle_upload(self):
        """上传 onnx：query ?name=xxx，body 为文件原始字节。存到 UPLOAD_DIR。"""
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(self.path).query)
        # 实际 path 已被路由吃掉 query，这里从 header 取名字
        name = self.headers.get("X-Model-Name", "model").strip() or "model"
        name = "".join(c for c in name if c.isalnum() or c in "-_") or "model"
        try:
            data = self._read_body()
            if not data:
                self._send_json(400, {"ok": False, "error": "empty file"})
                return
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            dest = UPLOAD_DIR / f"{name}.onnx"
            dest.write_bytes(data)
            self._send_json(200, {"ok": True, "result": {"name": name, "path": str(dest)}})
        except Exception as e:  # noqa: BLE001
            self._send_json(200, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def _handle_call(self):
        try:
            payload = json.loads(self._read_body() or b"{}")
            method = payload.get("method")
            params = payload.get("params") or {}
        except (ValueError, TypeError):
            self._send_json(400, {"ok": False, "error": "bad request body"})
            return
        if method not in ALLOWED:
            self._send_json(403, {"ok": False, "error": f"method not allowed: {method}"})
            return
        try:
            result = BRIDGE.call(method, params)
            self._send_json(200, {"ok": True, "result": result})
        except RpcError as e:
            self._send_json(200, {"ok": False, "error": e.message, "code": e.code})
        except Timeout as e:
            self._send_json(200, {"ok": False, "error": f"timeout: {e}"})
        except Unreachable as e:
            self._send_json(200, {"ok": False, "error": f"unreachable: {e}"})
        except Exception as e:  # noqa: BLE001
            self._send_json(200, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def _handle_drive(self):
        """驱动控制：
          {"action":"twist"}            启动手柄模式（固定 twist，由 set 更新）
          {"action":"phase","period":4} 启动相位模式（sway）
          {"action":"set","vx","vy","vyaw"} 手柄模式下更新 twist 值（高频调用）
          {"action":"stop"}             停止驱动，twist 归零
          {"action":"status"}           查询
        """
        try:
            p = json.loads(self._read_body() or b"{}")
            action = p.get("action")
        except (ValueError, TypeError):
            self._send_json(400, {"ok": False, "error": "bad request body"})
            return
        try:
            if action == "twist":
                BRIDGE.set_twist(0.0, 0.0, 0.0)
                BRIDGE.drive_start("twist")
                self._send_json(200, {"ok": True, "result": BRIDGE.drive_status()})
            elif action == "phase":
                period = float(p.get("period", 4.0))
                if not 1.0 <= period <= 20.0:
                    period = 4.0
                BRIDGE.drive_start("phase", period)
                self._send_json(200, {"ok": True, "result": BRIDGE.drive_status()})
            elif action == "set":
                # 物理上限保护（与 replica V_CEIL/W_CEIL 一致）：线速 ±0.6 m/s、角速 ±3.0 rad/s
                vx = max(-0.6, min(0.6, float(p.get("vx", 0.0))))
                vy = max(-0.6, min(0.6, float(p.get("vy", 0.0))))
                vyaw = max(-3.0, min(3.0, float(p.get("vyaw", 0.0))))
                BRIDGE.set_twist(vx, vy, vyaw)
                self._send_json(200, {"ok": True, "result": {"vx": vx, "vy": vy, "vyaw": vyaw}})
            elif action == "stop":
                BRIDGE.drive_stop()
                self._send_json(200, {"ok": True, "result": BRIDGE.drive_status()})
            elif action == "status":
                self._send_json(200, {"ok": True, "result": BRIDGE.drive_status()})
            else:
                self._send_json(400, {"ok": False, "error": "unknown action"})
        except Exception as e:  # noqa: BLE001
            self._send_json(200, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def main():
    global BRIDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--robotd", default="unix:/run/robotd.sock")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()

    BRIDGE = RobotdBridge(args.robotd)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"webui on http://{args.host}:{args.port}  → robotd {args.robotd}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
