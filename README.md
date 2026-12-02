# 泰山派 RK3566 视觉系统

一个可部署到 RK3566 的 Python 视觉系统骨架：**USB 摄像头采集 → RKNN NPU 上的 YOLOv5 检测 → HDMI 实时显示 → GPIO 按类别触发**。

> 说明：`.rknn` 模型不包含在仓库中，需要按下面的步骤自己转换；代码本身不依赖具体类别，替换模型与类别文件即可用于你的场景。

## 功能

- USB 摄像头采集（V4L2，MJPG）
- RKNN Lite 加载 `.rknn` 模型，在 RK3566 NPU 上推理
- YOLOv5 后处理：置信度过滤、NMS、letterbox 坐标还原
- HDMI 窗口显示检测框、类别、置信度和 FPS
- 检测到指定类别时触发 GPIO，支持保持时间与触发间隔
- 配置文件驱动，支持无显示、无 GPIO 的调试模式

## 目录结构

```text
rk3566_vision/
├── main.py                     # 主循环
├── config.yaml                 # 所有可调参数
├── requirements.txt
├── models/
│   ├── anchors_yolov5.txt      # YOLOv5 默认 anchors
│   └── coco.names              # COCO 80 类
├── vision/
│   ├── detector.py             # RKNN 检测器
│   ├── display.py              # HDMI 绘制与显示
│   ├── gpio_ctl.py             # GPIO 控制
│   └── utils.py                # 预处理与后处理
├── scripts/
│   ├── setup_board.sh          # 板端依赖安装
│   └── convert_model.sh        # PC 端模型转换
└── tests/
    └── smoke_test.py           # 不依赖板子的冒烟测试
```

## 一、准备 RKNN 模型

### 方案 A：使用预转换模型（推荐，无需 Linux PC）

FastDeploy 提供了已经转换好的 RK356X int8 模型：

```text
https://bj.bcebos.com/paddlehub/fastdeploy/rknpu2/yolov5-s-relu.zip
```

解压后使用：

```text
yolov5-s-relu/yolov5s_relu_tk2_RK356X_i8.rknn
```

把它放到项目的 `models/` 目录，并重命名为：

```text
models/yolov5s_relu_rk3566.rknn
```

`config.yaml` 已经默认指向这个文件。它是 YOLOv5s 模型，精度比 yolov5n 好，但速度稍慢。

### 方案 B：自己转换

需要一台装有 `rknn_toolkit_lite2` / `rknn_toolkit2` 的 x86 Linux 主机，以及瑞芯微的 `rknn_model_zoo`。

```bash
git clone https://github.com/airockchip/rknn_model_zoo.git
export RKNN_MODEL_ZOO=$PWD/rknn_model_zoo
bash scripts/convert_model.sh
```

脚本会下载 `yolov5n.onnx`，用 `rk3566` 目标平台和 `i8` 量化生成 `models/yolov5n.rknn`。

如果你已经有自己的 ONNX 模型，可直接调用：

```bash
python "${RKNN_MODEL_ZOO}/examples/yolov5/python/convert.py" \
  your_model.onnx rk3566 i8 models/your_model.rknn
```

把生成的 `.rknn` 拷贝到泰山派的 `models/` 目录，并修改 `config.yaml` 中的 `model.path`。

## 二、用 VSCode Remote-SSH 把代码写到泰山派

你已经用 VSCode 连上了泰山派，有两种写入方式。**如果板子里没有 `git` / `curl`，直接用方式 B。**

### 方式 A：在板子上 git clone

1. 在 VSCode 里按 `Ctrl + \`` 打开**远程终端**（标题栏应显示 `泰山派`）。
2. 先确认工具是否存在：

   ```bash
   command -v git && command -v curl
   ```

   如果没有，先安装：

   ```bash
   apt-get update
   apt-get install -y git curl ca-certificates
   ```

3. 在远程终端执行：

   ```bash
   mkdir -p /userdata/project/rk3566_vision && cd /userdata/project/rk3566_vision
   bash <(curl -fsSL https://raw.githubusercontent.com/4-Rich/rk3566-vision/main/scripts/deploy_on_board.sh)
   ```

   如果板子访问 GitHub 时也遇到证书吊销检查失败，改用：

   ```bash
   GIT_SSL_NO_VERIFY=1 git clone https://github.com/4-Rich/rk3566-vision.git .
   ```

4. 在 VSCode 里点 **File → Open Folder**，输入 `/userdata/project/rk3566_vision`。
5. 之后在 VSCode 左侧资源管理器里直接编辑远程文件，`Ctrl + S` 保存就是写到板子上。

### 方式 B：从 Windows 用 scp 推送（无需板子安装 git/curl）

在本地 Windows 的 **Git Bash** 里执行，注意这不是 VSCode 的远程终端：

```bash
scp -r D:/workbuddydata/2026-11-30-23-11-47/rk3566_vision/. root@10.16.185.138:/userdata/project/rk3566_vision/
```

执行前先在板子上创建目录：`mkdir -p /userdata/project/rk3566_vision`。这条命令会把项目内容直接填进去。`scp` 会提示输入板子密码。完成后在 VSCode 里打开 `/userdata/project/rk3566_vision`。

## 三、在泰山派上安装运行环境

```bash
bash scripts/setup_board.sh
```

脚本会安装 Python3、OpenCV、v4l-utils 和本项目依赖。之后还需把 RKNN Lite2 的 wheel 安装进去：

```bash
python3 -m pip install rknn_toolkit_lite2-*.whl
```

检查摄像头：

```bash
v4l2-ctl --list-devices
```

如果摄像头不是 `/dev/video0`，修改 `config.yaml` 的 `camera.index`，或运行时用 `--camera 2` 覆盖。

## 四、运行

默认配置已开启 HTTP 视频流（`config.yaml` 中 `stream.enabled: true`），**直接运行即可**：

```bash
python3 main.py
```

然后在电脑浏览器打开（把 IP 换成板子的实际 IP）：

```text
http://10.16.185.138:8080
```

画面上会实时叠加检测框、类别和 FPS。不需要接 HDMI、不需要装 X server。按 `Ctrl+C` 退出。同一局域网内多个设备可以同时打开观看。

常用参数：

```bash
python3 main.py --camera 0                 # 指定摄像头
python3 main.py --model models/xxx.rknn    # 指定模型
python3 main.py --no-stream                # 关闭视频流，改用本地 HDMI 窗口
python3 main.py --stream-port 9000         # 换端口
python3 main.py --config my_config.yaml    # 使用其他配置
```

本地 HDMI 显示（需要接屏幕）：`python3 main.py --no-stream`，然后 `export DISPLAY=:0`，按 `q` 或 `Esc` 退出。

GPIO 默认关闭（`gpio.backend: noop`），接好继电器后改成 `sysfs` 才会实际输出。

### 印刷体数字识别（独立程序，不用 RKNN）

如果要识别画面里的印刷体数字（位置不固定），用独立的 `digit_main.py`，走 CPU + Tesseract OCR，不需要 NPU 模型。

**首次安装依赖**（板端执行一次）：

```bash
bash scripts/setup_digit_ocr.sh
```

**运行**：

```bash
python3 digit_main.py
```

然后电脑浏览器打开 `http://<板子IP>:8080`，画面里识别到的数字会框出来并显示内容。按 `Ctrl+C` 退出。

数字识别有自己的配置文件 `config_digit.yaml`，关键参数：

| 字段 | 含义 |
| --- | --- |
| `ocr.whitelist` | 只认这些字符，默认 `0123456789.`；有负数改成 `0123456789.-` |
| `ocr.psm` | `11`=分散文本（位置不固定推荐），`6`=整块文本，`7`=单行 |
| `ocr.min_conf` | 置信度阈值，调低认得多但误检多 |
| `ocr.scale` | 图像放大倍数，小数字调大（如 `3.0`）提升识别率但更慢 |

**识别不准时的排查顺序**：
1. 摄像头对焦清楚、光照均匀，避免反光
2. 数字太小 → 调大 `ocr.scale`
3. 数字连成一片 → 调整 `ocr.psm`（试 `6` 或 `7`）
4. 误检太多 → 调高 `ocr.min_conf`
5. 有负数/单位 → 改 `ocr.whitelist`

## 五、配置说明

`config.yaml` 关键字段：

| 字段 | 含义 |
| --- | --- |
| `model.output_format` | `model_zoo` 对应瑞芯微优化版 YOLOv5 三尺度输出；`standard` 对应普通 `(1,N,85)` 输出 |
| `model.apply_sigmoid` | 官方 `model_zoo` 模型设为 `false`；如果你的模型输出是未激活的 logits，设为 `true` |
| `model.conf_thresh` | 置信度阈值 |
| `model.nms_thresh` | NMS IoU 阈值 |
| `gpio.backend` | `auto` / `sysfs` / `noop`；`noop` 只打印日志，不实际写引脚 |
| `gpio.rules[].class` | 触发 GPIO 的类别名，需要与 `coco.names` 或你的类别文件一致 |
| `gpio.rules[].pin` | 引脚名，例如 `GPIO3_C5` |
| `gpio.rules[].active_high` | `true` 表示高电平触发；继电器常见低电平有效，应设为 `false` |
| `gpio.rules[].hold_seconds` | 触发后保持多少秒 |
| `gpio.min_interval` | 同一引脚两次触发的最小间隔，避免抖动 |

## 六、GPIO 引脚编号

`sysfs` 编号换算规则：

```text
编号 = bank * 32 + group * 8 + index
其中 A=0, B=1, C=2, D=3
```

例如：

```text
GPIO3_C5 = 3*32 + 2*8 + 5 = 117
对应 /sys/class/gpio/gpio117
```

示例规则：检测到 `person` 时拉高 `GPIO3_C5` 两秒。

```yaml
gpio:
  backend: sysfs
  rules:
    - class: person
      pin: GPIO3_C5
      active_high: true
      hold_seconds: 2.0
```

如果系统没有导出 `/sys/class/gpio`，需要用 `libgpiod`（`gpiodetect` / `gpioset`）或设备树配置，本项目当前默认走 sysfs，检测不到时会自动降级为 `noop`。

## 七、常见问题

1. **提示未找到 `rknnlite`**  
   说明还没安装板端 RKNN Lite2 wheel，按第二节安装。

2. **`cv2.imshow` 报错或窗口打不开**  
   确认 SSH 会话带 X11 转发，或直接接 HDMI 显示器并设置 `DISPLAY=:0`；也可以加 `--headless` 只做检测。

3. **摄像头打不开**  
   用 `v4l2-ctl --list-devices` 确认设备号，检查用户是否在 `video` 组，或换一个 `camera.index`。

4. **一直检测不到目标**  
   先确认模型路径、anchors 和类别文件是否正确；如果用的是自定义模型，尝试切换 `apply_sigmoid`；也可以降低 `conf_thresh` 观察输出。

5. **画面很卡**  
   换成 `yolov5n.rknn`，降低摄像头分辨率，或把 `display.fullscreen` 关掉。RK3566 的 NPU 更适合轻量模型。

## 八、后续可扩展

- 增加网络上报（MQTT / HTTP / TCP）把检测结果发到服务器
- 增加录像与截图，按事件保存图片
- 用 C++ 重写主循环以降低延迟
- 多路 GPIO 联动、按目标位置控制舵机云台
- 换成自己训练并转换的专用检测模型
