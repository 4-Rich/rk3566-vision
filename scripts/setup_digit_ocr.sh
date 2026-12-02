#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# 识别改用 OpenCV 模板匹配，不再需要 tesseract
# 若板上还没装 OpenCV / PyYAML，用下面命令安装（aarch64 用 apt 版 opencv）
sudo apt update
sudo apt install -y python3-opencv python3-yaml

echo ""
echo "数字识别依赖安装完成（OpenCV + PyYAML，无需 Tesseract）。"
echo "运行：python3 main.py"
echo "浏览器查看：http://<板子IP>:8080"
