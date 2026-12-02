# 泰山派 RK3566 数字识别系统

部署在 RK3566 上的**个位数（1-8）识别**系统：USB 摄像头采集 → OpenCV 定位数字 → ONNX 深度学习分类 → 浏览器实时查看。

**纯 CPU 运行，不需要 NPU / RKNN，不需要 Tesseract。**

## 功能

- 只识别 **1 到 8** 八个个位数，深度学习模型，比模板匹配准得多
- 自动在画面中定位数字，位置不固定也能识别
- 画面实时叠加：红色数字框 + 数字 + 置信度 + 顶部帧率
- 通过 HTTP 视频流推到电脑浏览器，不用接 HDMI、不用装 X server

## 目录结构

```text
rk3566_vision/
├── main.py                     # 主程序
├── config.yaml                 # 所有可调参数
├── requirements.txt
├── models/
│   └── digit18.onnx            # 1-8 分类模型（本地训练导出）
├── train/
│   ├── train_digit.py          # 训练脚本（在 Windows 本地跑）
│   └── real_samples/           # 放真实卡片照片（可选，用于微调）
├── vision/
│   ├── digit_ocr.py            # 定位 + ONNX 推理
│   └── stream.py               # 浏览器视频流
└── scripts/
    └── setup_digit_ocr.sh      # 板端依赖安装
```

## 一、把代码写到泰山派

用 WinSCP 把本地整个 `rk3566_vision` 目录传到板子：

```text
/userdata/project/rk3566_vision/
```

本地完整路径：

```text
D:\workbuddydata\2026-11-30-23-11-47\rk3566_vision
```

**注意**：`models/digit18.onnx` 必须传过去，否则无法识别。

## 二、安装依赖（板端执行一次）

```bash
cd /userdata/project/rk3566_vision
bash scripts/setup_digit_ocr.sh
```

脚本安装 `python3-opencv`（含 DNN 模块）和 `python3-yaml`。确认摄像头：

```bash
v4l2-ctl --list-devices
```

USB 摄像头通常是 `/dev/video9`。不是的话改 `config.yaml` 的 `camera.index`。

## 三、运行

```bash
python3 main.py
```

电脑浏览器打开（换成板子实际 IP）：

```text
http://10.16.185.138:8080
```

画面顶部显示 FPS；识别到数字时画红框，标注 `Digit X 置信度%`。按 `Ctrl+C` 退出。

## 四、配置说明

| 字段 | 含义 |
| --- | --- |
| `camera.index` | 摄像头编号 |
| `ocr.model` | ONNX 模型路径，默认 `models/digit18.onnx` |
| `ocr.min_conf` | 置信度百分比下限，低于此值不显示，默认 `50` |
| `stream.port` | 浏览器端口，默认 `8080` |

## 五、识别不准时怎么调

1. **让数字正对镜头、占画面大一些**，避免反光、阴影、倾斜
2. **误检太多** → 调高 `ocr.min_conf`（如 `70`）
3. **认不出** → 调低 `ocr.min_conf`（如 `30`）
4. 白底黑字、黑底白字都能识别，程序自动判断

## 六、用真实卡片照片微调（推荐）

当前模型是用 79 种字体合成数据训练的。**如果你拍到实际卡片，用它重新训练会明显更准**：

1. 拍 1-8 每个数字的照片（正对、光照均匀、数字占画面大一些）
2. 放到 `train/real_samples/` 目录，命名为 `1.jpg`、`2.jpg` … `8.jpg`
3. 在 Windows 本地运行（需 torch / onnx / pillow）：
   ```bash
   python train/train_digit.py
   ```
4. 训练脚本会**自动混合合成数据 + 你的真实照片**训练
5. 把新生成的 `models/digit18.onnx` 传到板子覆盖即可

## 七、当前限制

- 只识别 1-8，不认 0、9、多位数、字母、汉字
- 手写数字、七段数码管、LED 点阵屏不适用
