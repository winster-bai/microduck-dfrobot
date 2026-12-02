"""robotd 的 JSON-RPC 客户端（NDJSON over unix/tcp socket）。

精简自 replica Studio 的 studio/rpc.py：保留串行连接、超时重连、迟到包过滤，
去掉日志钩子等 Studio 专有部分。只依赖标准库 asyncio。

线上格式：JSON-RPC 2.0，一行一个对象（NDJSON）。
    → {"jsonrpc":"2.0","id":1,"method":"robot.health","params":{}}
    ← {"jsonrpc":"2.0","id":1,"result":{...}}
没有 id 的是通知（robot.subscribe 的状态帧就是通知流）。
robotd 每条连接一次只处理一个请求：读一行、答一行。
"""
import asyncio
import itertools
import json
import os

LINE_LIMIT = 1 << 20  # 状态帧可能较大，上限放到 1 MiB


class RpcError(Exception):
    """对方回了 error。code 见 robotd 的 error_code（-32601 未知方法、-32602 参数错、1 忙）。"""

    def __init__(self, method, code, message, data=None):
        super().__init__(f"{method}: {message} (code {code})")
        self.method, self.code, self.message, self.data = method, code, message, data


class Unreachable(Exception):
    """连不上：socket 不在、拒绝连接、连接被对方关掉。"""


class Timeout(Exception):
    """连上了，但没按时回话。"""


def parse_addr(addr):
    if addr.startswith("unix:"):
        return ("unix", addr[5:])
    if addr.startswith("tcp:"):
        host, _, port = addr[4:].rpartition(":")
        return ("tcp", host or "127.0.0.1", int(port))
    raise ValueError(f"地址要写成 unix:/路径 或 tcp:主机:端口，现在是 {addr!r}")


async def open_conn(addr):
    kind, *rest = parse_addr(addr)
    try:
        if kind == "unix":
            path = rest[0]
            if not hasattr(asyncio, "open_unix_connection"):
                raise Unreachable("这台机器的 Python 不支持 unix socket")
            if not os.path.exists(path):
                raise Unreachable(f"{path} 不在（robotd 没在跑）")
            return await asyncio.open_unix_connection(path, limit=LINE_LIMIT)
        host, port = rest
        return await asyncio.open_connection(host, port, limit=LINE_LIMIT)
    except Unreachable:
        raise
    except (ConnectionRefusedError, FileNotFoundError) as e:
        raise Unreachable(f"连不上 {addr}：拒绝连接") from e
    except OSError as e:
        raise Unreachable(f"连不上 {addr}：{type(e).__name__}: {e}") from e


def encode(rid, method, params):
    return (
        json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


async def read_message(reader, timeout):
    try:
        raw = await asyncio.wait_for(reader.readline(), timeout)
    except asyncio.TimeoutError:
        raise
    except (ValueError, asyncio.LimitOverrunError) as e:
        raise Unreachable(f"一行超过 {LINE_LIMIT} 字节") from e
    except (ConnectionError, OSError, asyncio.IncompleteReadError) as e:
        raise Unreachable(f"连接断了：{type(e).__name__}: {e}") from e
    if not raw:
        raise Unreachable("对方关了连接")
    try:
        msg = json.loads(raw)
    except ValueError:
        return None
    return msg if isinstance(msg, dict) else None


class Conn:
    """一条串行连接。call() 排队执行；超时、断线都会关掉连接，下次 call() 自动重连。"""

    def __init__(self, addr, name="rpc"):
        self.addr, self.name = addr, name
        self._r = self._w = None
        self._lock = asyncio.Lock()
        self._ids = itertools.count(1)
        self.connected = False
        self.reconnects = 0

    async def call(self, method, params=None, timeout=3.0):
        async with self._lock:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            if self._w is None:
                try:
                    await asyncio.wait_for(self._connect(), timeout)
                except asyncio.TimeoutError:
                    self._close()
                    raise Timeout(f"{method}: {timeout:g}s 没连上") from None
            rid = next(self._ids)
            try:
                self._w.write(encode(rid, method, params))
                await self._w.drain()
                while True:
                    left = deadline - loop.time()
                    if left <= 0:
                        raise asyncio.TimeoutError
                    msg = await read_message(self._r, left)
                    if msg is None:
                        continue
                    if msg.get("id") == rid:
                        break
                    # 通知或迟到的回包：丢掉
            except asyncio.TimeoutError:
                self._close()
                raise Timeout(f"{method}: {timeout:g}s 没回话") from None
            except Unreachable:
                self._close()
                raise
            except (ConnectionError, OSError) as e:
                self._close()
                raise Unreachable(f"连接断了：{type(e).__name__}: {e}") from e
            except asyncio.CancelledError:
                self._close()
                raise
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
            raise RpcError(method, err.get("code"), err.get("message", ""), err.get("data"))
        return msg.get("result")

    async def _connect(self):
        self._r, self._w = await open_conn(self.addr)
        self.connected = True

    def _close(self):
        if self._w is not None:
            try:
                self._w.close()
            except Exception:
                pass
        self._r = self._w = None
        if self.connected:
            self.reconnects += 1
        self.connected = False

    def close(self):
        self._close()
