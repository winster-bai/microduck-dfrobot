#!/bin/bash
# 一键把自建 robotd 移植到鸭子（在训练机/本地电脑运行，不在鸭子上运行）。
# 做的事：ssh 连鸭子 → 上传本仓库自带的 robotd → 备份鸭子原版 → 安装到 /opt → 重启服务 → 校验 sha。
#
# 用法:
#   ./install_robotd.sh [机器人IP] [ssh用户] [ssh密码]
#   默认: 192.168.10.125  radxa  dfrobot2026
#
# 前提: 本机装了 sshpass（Ubuntu: sudo apt install sshpass）。
# 安全: 会先把鸭子现有 robotd 备份成 robotd.bak（原版唯一备份，只在不存在时创建），可随时回滚。

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
IP="${1:-192.168.10.125}"
USER="${2:-radxa}"
PASS="${3:-dfrobot2026}"
DEST="/opt/robot/feetech-ft5-r5"
BIN="$HERE/robotd/robotd"

[ -f "$BIN" ] || { echo "找不到 $BIN —— 请在仓库根的 deploy/ 下运行"; exit 1; }
command -v sshpass >/dev/null || { echo "需要 sshpass：sudo apt install sshpass"; exit 1; }

LOCAL_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
echo "本地 robotd sha256: ${LOCAL_SHA:0:16}..."

SSH="sshpass -p $PASS ssh -o StrictHostKeyChecking=no $USER@$IP"
SCP="sshpass -p $PASS scp -o StrictHostKeyChecking=no"

echo "① 上传 robotd 到鸭子 /tmp ..."
$SCP "$BIN" "$USER@$IP:/tmp/robotd.new"

echo "② 备份原版（若 robotd.bak 不存在才备份，保护原版唯一备份）..."
$SSH "echo $PASS | sudo -S bash -c '[ -f $DEST/robotd.bak ] || cp $DEST/robotd $DEST/robotd.bak; echo 原版备份: \$(sha256sum $DEST/robotd.bak | cut -c1-16)'" 2>/dev/null

echo "③ 停服务 → 安装自建 robotd → 同时存一份持久 robotd.selfbuilt ..."
$SSH "echo $PASS | sudo -S systemctl stop robotd.service" 2>/dev/null || true
$SSH "echo $PASS | sudo -S install -o root -g root -m755 /tmp/robotd.new $DEST/robotd && echo $PASS | sudo -S cp /tmp/robotd.new $DEST/robotd.selfbuilt" 2>/dev/null

echo "④ 启动服务 ..."
$SSH "echo $PASS | sudo -S systemctl start robotd.service" 2>/dev/null
sleep 3

echo "⑤ 校验 ..."
REMOTE_SHA=$($SSH "sha256sum $DEST/robotd | cut -d' ' -f1" 2>/dev/null)
ACTIVE=$($SSH "systemctl is-active robotd.service" 2>/dev/null)
echo "   鸭子 robotd sha256: ${REMOTE_SHA:0:16}..."
echo "   robotd 服务: $ACTIVE"
if [ "$LOCAL_SHA" = "$REMOTE_SHA" ] && [ "$ACTIVE" = "active" ]; then
  echo "✅ 移植成功：自建 robotd 已安装并运行。"
  echo "   回滚原版: ssh 到鸭子执行 sudo install -m755 $DEST/robotd.bak $DEST/robotd && sudo systemctl restart robotd.service"
else
  echo "⚠ 校验未通过：sha 或服务状态不符，请 ssh 上去看 journalctl -u robotd.service"
  exit 1
fi
