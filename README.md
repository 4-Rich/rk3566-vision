# 泰山派 RK3566 数字识别系统

一个部署在 RK3566 上的**印刷体数字识别**系统：USB 摄像头采集 → OpenCV 预处理 → Tesseract OCR 识别 → 浏览器实时查看。

**纯 CPU 运行，不需要 NPU / RKNN 模型，不需要训练。**

## 功能

- USB 摄像头采集（V4L2，MJPG）
- 自动在画面中查找并识别印刷体数字，位置不固定也能识别
- 识别结果画框显示：数字内容 + 置信度
- 通过 HTTP 视频流推到电脑浏览器，不用接 HDMI、不用装 X server
- 配置文件驱动，可调识别参数

## 目录结构

```text
rk3566_vision/
├── main.py                     # 主程序
├── config.yaml                 # 所有可调参数
├── requirements.txt
├── vision/
│   ├── digit_ocr.py            # 数字识别（预处理 + OCR）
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

这个脚本会安装：

- `tesseract-ocr` + `tesseract-ocr-eng`：OCR 引擎
- `pytesseract` + `Pillow`：Python 封装
- OpenCV 和 PyYAML（如果还没装）

确认摄像头正常：

```bash
v4l2-ctl --list-devices
```

如果摄像头不是 `/dev/video9`，改 `config.yaml` 的 `camera.index`，或运行时用 `--camera` 覆盖。

## 三、运行

```bash
python3 main.py
```

然后在电脑浏览器打开（把 IP 换成板子的实际 IP）：

```text
http://10.16.185.138:8080
```

画面里识别到的数字会被绿框框出，并显示数字内容和置信度。按 `Ctrl+C` 退出。同一局域网内多个设备可以同时打开观看。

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
| `ocr.whitelist` | 只认这些字符，默认 `0123456789.`；有负数改成 `0123456789.-` |
| `ocr.psm` | `11`=分散文本（位置不固定推荐），`6`=整块文本，`7`=单行 |
| `ocr.min_conf` | 置信度阈值，调低认得多但误检多 |
| `ocr.scale` | 图像放大倍数，小数字调大（如 `3.0`）提升识别率但更慢 |
| `stream.port` | 浏览器视频流端口 |

## 五、识别不准时怎么调

按这个顺序排查：

1. **摄像头对焦清楚、光照均匀**，避免反光和阴影遮挡数字
2. **数字太小认不出** → 调大 `ocr.scale`（如 `3.0`）
3. **数字连成一片认不出** → 调整 `ocr.psm`（试 `6` 或 `7`）
4. **误检太多** → 调高 `ocr.min_conf`（如 `50`）
5. **有负数或单位** → 改 `ocr.whitelist`
6. **完全认不出** → 在终端直接测试 Tesseract：
   ```bash
   tesseract --version
   python3 -c "import pytesseract; print(pytesseract.get_tesseract_version())"
   ```

## 六、当前限制

- 只能识别**印刷体数字**和 `.`，不认字母、汉字
- 数字要清晰、正对镜头、光照均匀；倾斜过大或反光会影响识别
- 识别速度取决于数字大小和 `ocr.scale`，大约几帧每秒
- 手写数字、七段数码管、LED 点阵屏不适用（需要另外的方案）
