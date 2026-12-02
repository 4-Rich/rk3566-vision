#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

sudo apt update
# tesseract-ocr 提供 OCR 引擎，pytesseract 是它的 Python 封装
sudo apt install -y tesseract-ocr tesseract-ocr-eng

# pytesseract 是纯 Python 包，直接 pip 装
python3 -m pip install pytesseract Pillow

echo ""
echo "数字识别依赖安装完成。"
echo "验证：tesseract --version"
echo "运行：python3 digit_main.py"
echo "浏览器查看：http://<板子IP>:8080"
