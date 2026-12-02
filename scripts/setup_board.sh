#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

sudo apt update
sudo apt install -y python3-pip python3-opencv v4l-utils

python3 -m pip install --upgrade pip
# aarch64 上 opencv-python 无预编译包，会源码编译失败；已用 apt 装 python3-opencv
python3 -m pip install "numpy>=1.21" "PyYAML>=6.0"

echo ""
echo "板端 Python 依赖安装完成。"
echo "接下来请把 RKNN Lite2 的 wheel 文件拷贝到项目目录，然后执行："
echo "  python3 -m pip install rknn_toolkit_lite2-*.whl"
echo ""
echo "检查摄像头："
echo "  v4l2-ctl --list-devices"
echo ""
echo "使用 HDMI 显示前，请确认当前用户会话已设置 DISPLAY=:0"
