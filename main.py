"""泰山派 RK3566 视觉系统主程序：USB 摄像头 + RKNN 检测 + HDMI 显示 + GPIO 控制。"""

import argparse
import time
from pathlib import Path

import cv2
import yaml

from vision.detector import YOLOv5RKNN
from vision.display import Display
from vision.gpio_ctl import GPIOManager
from vision.stream import MJPEGStreamer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="RK3566 视觉系统")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="配置文件路径")
    parser.add_argument("--camera", type=int, default=None, help="覆盖摄像头编号")
    parser.add_argument("--model", default=None, help="覆盖 RKNN 模型路径")
    parser.add_argument("--headless", action="store_true", help="不打开 HDMI 窗口")
    parser.add_argument("--no-gpio", action="store_true", help="禁用 GPIO 输出")
    parser.add_argument("--no-display", action="store_true", help="不显示画面")
    parser.add_argument("--stream", action="store_true", default=None,
                        help="强制启用 HTTP 视频流（默认读 config.yaml）")
    parser.add_argument("--no-stream", dest="stream", action="store_false",
                        help="强制关闭 HTTP 视频流")
    parser.add_argument("--stream-port", type=int, default=None, help="视频流端口")
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_paths(config):
    model_cfg = config.setdefault("model", {})
    for key in ("path", "anchors", "classes"):
        value = model_cfg.get(key)
        if value:
            path = Path(value)
            model_cfg[key] = str(path if path.is_absolute() else BASE_DIR / path)


def open_camera(camera_cfg):
    index = int(camera_cfg.get("index", 0))
    backend = cv2.CAP_V4L2 if hasattr(cv2, "CAP_V4L2") else 0
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and backend != 0:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("无法打开 USB 摄像头，编号: %d" % index)

    fourcc = camera_cfg.get("fourcc")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_cfg.get("width", 640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_cfg.get("height", 480)))
    cap.set(cv2.CAP_PROP_FPS, int(camera_cfg.get("fps", 30)))
    return cap


def main():
    args = parse_args()
    config = load_config(args.config)
    resolve_paths(config)

    if args.camera is not None:
        config.setdefault("camera", {})["index"] = args.camera
    if args.model:
        config.setdefault("model", {})["path"] = args.model

    stream_cfg = config.setdefault("stream", {})
    stream_enabled = bool(stream_cfg.get("enabled", False))
    if args.stream is not None:
        stream_enabled = args.stream
    if args.stream_port is not None:
        stream_cfg["port"] = args.stream_port
    stream_port = int(stream_cfg.get("port", 8080))

    if args.headless or args.no_display or stream_enabled:
        config.setdefault("display", {})["enabled"] = False
        config.setdefault("runtime", {})["headless"] = True
    if args.no_gpio:
        config.setdefault("gpio", {})["backend"] = "noop"

    model_cfg = config["model"]
    detector = YOLOv5RKNN(
        model_path=model_cfg["path"],
        input_size=model_cfg.get("input_size", (640, 640)),
        anchors_path=model_cfg.get("anchors"),
        classes_path=model_cfg.get("classes"),
        conf_thresh=model_cfg.get("conf_thresh", 0.5),
        nms_thresh=model_cfg.get("nms_thresh", 0.45),
        output_format=model_cfg.get("output_format", "model_zoo"),
        apply_sigmoid=model_cfg.get("apply_sigmoid", False),
    )
    detector.load()

    display_cfg = config.get("display", {})
    display = Display(
        enabled=display_cfg.get("enabled", True) and not config.get("runtime", {}).get("headless", False),
        window_name=display_cfg.get("window_name", "RK3566 Vision"),
        fullscreen=display_cfg.get("fullscreen", False),
        show_fps=display_cfg.get("show_fps", True),
    )
    gpio = GPIOManager(config.get("gpio", {}))
    streamer = None
    if stream_enabled:
        streamer = MJPEGStreamer(port=stream_port)
        streamer.start()
        print("视频流已启动: http://<板子IP>:%d" % stream_port)
    cap = None

    print("视觉系统启动，按 q 或 Esc 退出")
    try:
        cap = open_camera(config.get("camera", {}))
        frame_count = 0
        ema_fps = None
        last_time = time.perf_counter()
        log_every = int(config.get("runtime", {}).get("log_every", 30))

        while True:
            ok, frame = cap.read()
            if not ok:
                print("读取摄像头帧失败")
                break

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            ema_fps = instant_fps if ema_fps is None else 0.9 * ema_fps + 0.1 * instant_fps
            last_time = now

            detections = detector.infer(frame)
            gpio.update(detections)

            output = display.draw(frame, detections, ema_fps)
            display.show(output)
            if streamer is not None:
                streamer.publish(output)

            frame_count += 1
            if log_every and frame_count % log_every == 0:
                summary = ", ".join(
                    "%s:%.2f" % (d["label"], d["score"]) for d in detections[:3]
                )
                print(
                    "frame=%d fps=%.1f detections=%d %s"
                    % (frame_count, ema_fps, len(detections), summary)
                )

            key = display.poll_key()
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("收到中断，正在退出")
    finally:
        if cap is not None:
            cap.release()
        display.close()
        gpio.close()
        detector.close()
        if streamer is not None:
            streamer.stop()
        print("资源已释放")


if __name__ == "__main__":
    main()
