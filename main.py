"""印刷体数字识别主程序：USB 摄像头 + OpenCV + Tesseract + 浏览器视频流。

仅用 CPU，不需要 RKNN/NPU。运行：python3 main.py
OCR 在后台线程运行，避免阻塞画面推送。
"""

import argparse
import threading
import time
from pathlib import Path

import cv2
import yaml

from vision.digit_ocr import DigitRecognizer
from vision.stream import MJPEGStreamer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config.yaml"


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
        psm=ocr_cfg.get("psm", 6),
        psm_list=ocr_cfg.get("psm_list"),
        min_conf=ocr_cfg.get("min_conf", 20),
        scale=ocr_cfg.get("scale", 2.0),
    )

    runtime_cfg = config.get("runtime", {})
    ocr_interval = max(0.0, float(runtime_cfg.get("ocr_interval", 0.3)))
    log_every = int(runtime_cfg.get("log_every", 15))

    stream_cfg = config.get("stream", {})
    stream_enabled = bool(stream_cfg.get("enabled", True)) and not args.no_stream
    stream_port = args.stream_port or int(stream_cfg.get("port", 8080))
    streamer = None
    if stream_enabled:
        streamer = MJPEGStreamer(port=stream_port)
        streamer.start()
        print("视频流已启动: http://<板子IP>:%d" % stream_port, flush=True)

    # 共享状态：主循环负责采集和推流，OCR 线程只更新结果
    state = {
        "frame": None,
        "results": [],
        "lock": threading.Lock(),
        "stop": threading.Event(),
    }

    def ocr_worker():
        while not state["stop"].is_set():
            with state["lock"]:
                frame = state["frame"]
            if frame is None:
                state["stop"].wait(0.1)
                continue
            try:
                t0 = time.perf_counter()
                results = recognizer.recognize(frame)
                cost = time.perf_counter() - t0
                with state["lock"]:
                    state["results"] = results
                texts = ", ".join(
                    "%s(%.0f%%)" % (r["text"], r["conf"]) for r in results
                )
                print("[OCR] 耗时 %.2fs, 识别=%d %s" % (cost, len(results), texts), flush=True)
            except Exception as exc:
                print("[OCR] 出错: %s" % exc, flush=True)
            state["stop"].wait(ocr_interval)

    ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
    ocr_thread.start()

    cap = open_camera(camera_cfg)
    print("数字识别启动，按 Ctrl+C 退出", flush=True)

    frame_count = 0
    last_time = time.perf_counter()
    ema_fps = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("读取摄像头帧失败", flush=True)
                break

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            ema_fps = instant_fps if ema_fps is None else 0.9 * ema_fps + 0.1 * instant_fps
            last_time = now

            with state["lock"]:
                state["frame"] = frame.copy()
                results = list(state["results"])

            output = DigitRecognizer.draw(frame, results, fps=ema_fps)
            if streamer is not None:
                streamer.publish(output)

            frame_count += 1
            if log_every and frame_count % log_every == 0:
                print("frame=%d fps=%.1f" % (frame_count, ema_fps), flush=True)
    except KeyboardInterrupt:
        print("收到中断，正在退出", flush=True)
    finally:
        state["stop"].set()
        cap.release()
        if streamer is not None:
            streamer.stop()
        print("资源已释放", flush=True)


if __name__ == "__main__":
    main()
