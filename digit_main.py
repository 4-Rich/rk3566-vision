"""印刷体数字识别主程序：USB 摄像头 + OpenCV + Tesseract + 浏览器视频流。

与 main.py（YOLO 目标检测）独立，仅用 CPU，不需要 RKNN 模型。
"""

import argparse
import time
from pathlib import Path

import cv2
import yaml

from vision.digit_ocr import DigitRecognizer
from vision.stream import MJPEGStreamer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config_digit.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="RK3566 数字识别")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="配置文件路径")
    parser.add_argument("--camera", type=int, default=None, help="覆盖摄像头编号")
    parser.add_argument("--stream-port", type=int, default=None, help="视频流端口")
    parser.add_argument("--no-stream", action="store_true", help="关闭视频流")
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def open_camera(camera_cfg):
    index = int(camera_cfg.get("index", 0))
    backend = cv2.CAP_V4L2 if hasattr(cv2, "CAP_V4L2") else 0
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and backend != 0:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，编号: %d" % index)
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

    camera_cfg = config.get("camera", {})
    if args.camera is not None:
        camera_cfg["index"] = args.camera

    ocr_cfg = config.get("ocr", {})
    recognizer = DigitRecognizer(
        lang=ocr_cfg.get("lang", "eng"),
        whitelist=ocr_cfg.get("whitelist", "0123456789."),
        psm=ocr_cfg.get("psm", 11),
        min_conf=ocr_cfg.get("min_conf", 30),
        scale=ocr_cfg.get("scale", 2.0),
    )

    stream_cfg = config.get("stream", {})
    stream_enabled = bool(stream_cfg.get("enabled", True)) and not args.no_stream
    stream_port = args.stream_port or int(stream_cfg.get("port", 8080))
    streamer = None
    if stream_enabled:
        streamer = MJPEGStreamer(port=stream_port)
        streamer.start()
        print("视频流已启动: http://<板子IP>:%d" % stream_port)

    cap = open_camera(camera_cfg)
    print("数字识别启动，按 Ctrl+C 退出")

    frame_count = 0
    last_time = time.perf_counter()
    ema_fps = None
    log_every = int(config.get("runtime", {}).get("log_every", 15))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("读取摄像头帧失败")
                break

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            ema_fps = instant_fps if ema_fps is None else 0.9 * ema_fps + 0.1 * instant_fps
            last_time = now

            results = recognizer.recognize(frame)
            output = DigitRecognizer.draw(frame, results)
            if streamer is not None:
                streamer.publish(output)

            frame_count += 1
            if log_every and frame_count % log_every == 0:
                texts = ", ".join(
                    "%s(%.0f%%)" % (r["text"], r["conf"]) for r in results
                )
                print("frame=%d fps=%.1f 识别=%d %s" % (
                    frame_count, ema_fps, len(results), texts
                ))
    except KeyboardInterrupt:
        print("收到中断，正在退出")
    finally:
        cap.release()
        if streamer is not None:
            streamer.stop()
        print("资源已释放")


if __name__ == "__main__":
    main()
