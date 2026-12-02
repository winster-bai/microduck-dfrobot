#!/usr/bin/env python3
"""robotd 的 JSON-RPC 小工具，被部署脚本调用。
协议：JSON-RPC 2.0 over unix socket /run/robotd.sock，一行一个对象（NDJSON）。
"""
import socket, json, time

SOCK = "/run/robotd.sock"


def call(method, params=None, timeout=3.0):
    """发一个请求并等回包。"""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(SOCK)
    s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                           "params": params or {}}) + "\n").encode())
    buf = b""
    while b"\n" not in buf:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    r = json.loads(buf)
    if "error" in r:
        print(f"  [robotd err] {method}: {r['error']}")
        return None
    return r.get("result")


def notify(sock, method, params):
    """在已连接的 socket 上发通知（无 id），用于高频 move 命令。"""
    sock.sendall((json.dumps({"jsonrpc": "2.0", "method": method,
                              "params": params}) + "\n").encode())
