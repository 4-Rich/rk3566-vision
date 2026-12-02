"""MJPEG over HTTP 视频流：把检测后的画面推到浏览器显示。"""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class _MJPEGHandler(BaseHTTPRequestHandler):
    """每个浏览器连接单独的线程，持续推送最新 JPEG 帧。"""

    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=--frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        streamer = self.server.streamer
        with streamer._cond:
            streamer._clients.add(self)

        try:
            while True:
                with streamer._cond:
                    streamer._cond.wait_for(
                        lambda: streamer._jpeg is not None, timeout=2.0
                    )
                    data = streamer._jpeg
                if data is None:
                    continue
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(b"Content-Length: " + str(len(data)).encode() + b"\r\n")
                self.wfile.write(b"\r\n")
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with streamer._cond:
                streamer._clients.discard(self)

    def log_message(self, fmt, *args):
        pass


class MJPEGStreamer:
    """在后台线程运行 HTTP 服务，主循环用 publish() 推送画面。"""

    def __init__(self, port=8080, quality=80):
        self._jpeg = None
        self._cond = threading.Condition()
        self._clients = set()
        self._quality = int(quality)
        self._httpd = ThreadingHTTPServer(("0.0.0.0", int(port)), _MJPEGHandler)
        self._httpd.streamer = self
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self):
        self._thread.start()

    def publish(self, frame):
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
        )
        if not ok:
            return
        with self._cond:
            self._jpeg = encoded.tobytes()
            self._cond.notify_all()

    def client_count(self):
        with self._cond:
            return len(self._clients)

    def stop(self):
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass
