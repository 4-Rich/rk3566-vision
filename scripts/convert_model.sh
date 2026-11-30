#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${RKNN_MODEL_ZOO:?请设置 RKNN_MODEL_ZOO 环境变量，指向 rknn_model_zoo 仓库目录}"

MODEL="models/yolov5n.onnx"
OUTPUT="models/yolov5n.rknn"

if [ ! -f "$MODEL" ]; then
  wget -O "$MODEL" "https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov5/yolov5n.onnx"
fi

python "${RKNN_MODEL_ZOO}/examples/yolov5/python/convert.py" "$MODEL" rk3566 i8 "$OUTPUT"

echo "已生成 $OUTPUT，把它拷贝到泰山派的 models/ 目录即可运行。"
