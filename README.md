# 泰山派 RK3566 数字识别系统

一个部署在 RK3566 上的**个位数识别**系统：USB 摄像头采集 → OpenCV 定位数字 → 模板匹配识别 → 浏览器实时查看。

**纯 CPU 运行，不需要 NPU / RKNN 模型，不需要训练，不需要 Tesseract。**

## 功能

- 只识别 **1 到 8** 这八个个位数（专用模板匹配，比通用 OCR 更准更快）
- 自动在画面中查找数字，位置不固定也能识别
- 画面实时叠加：数字框 + 识别结果 + 置信度 + 帧率
- 通过 HTTP 视频流推到电脑浏览器，不用接 HDMI、不用装 X server
- 配置文件驱动

## 目录结构

```text
rk3566_vision/
├── main.py                     # 主程序
├── config.yaml                 # 所有可调参数
├── requirements.txt
├── vision/
│   ├── digit_ocr.py            # 数字识别（定位 + 模板匹配）
│   └── stream.py               # 浏览器视频流
└── scripts/
    └── setup_digit_ocr.sh      # 板端依赖安装
```

## 一、把代码写到泰山派

用 WinSCP 把本地整个 `rk3566_vision` 目录的内容传到板子：

```text
/userdata/project/rk3566_vision/
```

本地完整路径：

```text
D:\workbuddydata\2026-11-30-23-11-47\rk3566_vision
```

## 二、安装依赖（板端执行一次）

```bash
cd /userdata/project/rk3566_vision
bash scripts/setup_digit_ocr.sh
```

脚本会安装 `python3-opencv` 和 `python3-yaml`。识别用 OpenCV 模板匹配，**不需要 Tesseract**。

确认摄像头正常：

```bash
v4l2-ctl --list-devices
```

USB 摄像头通常是 `/dev/video9`。如果不是，改 `config.yaml` 的 `camera.index`，或运行时用 `--camera` 覆盖。

## 三、运行

```bash
python3 main.py
```

然后在电脑浏览器打开（把 IP 换成板子的实际 IP）：

```text
http://10.16.185.138:8080
```

画面顶部显示帧率；识别到数字时画绿框，并标注数字和置信度。按 `Ctrl+C` 退出。同一局域网内多个设备可以同时打开观看。

常用参数：

```bash
python3 main.py --camera 9          # 指定摄像头编号
python3 main.py --stream-port 9000  # 换端口
python3 main.py --no-stream         # 关闭视频流
python3 main.py --config my.yaml    # 使用其他配置
```

## 四、配置说明

`config.yaml` 关键字段：

| 字段 | 含义 |
| --- | --- |
| `camera.index` | 摄像头编号，用 `v4l2-ctl --list-devices` 查看 |
| `ocr.min_conf` | 置信度阈值，调低认得多但误检多，默认 `20` |
| `stream.port` | 浏览器视频流端口，默认 `8080` |

## 五、识别不准时怎么调

1. **让数字尽量正对镜头、占画面大一些**，避免反光和阴影遮挡
2. **认不出/框不住** → 调低 `ocr.min_conf`（如 `10`）
3. **误检太多** → 调高 `ocr.min_conf`（如 `40`）
4. 数字是白底黑字或黑底白字都能识别，程序会自动判断极性

## 六、当前限制

- 只识别 **1-8** 八个个位数，不认 0、9、多位数、字母、汉字、小数点
- 数字要清晰、正对镜头；倾斜过大或反光会影响识别
- 手写数字、七段数码管、LED 点阵屏不适用（需要另外的方案）
