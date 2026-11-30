"""HDMI 窗口显示与检测结果绘制。"""

import cv2


class Display:
    def __init__(self, enabled=True, window_name="RK3566 Vision", fullscreen=False, show_fps=True):
        self.enabled = bool(enabled)
        self.window_name = window_name
        self.fullscreen = bool(fullscreen)
        self.show_fps = bool(show_fps)
        self._fullscreen_applied = False

    def draw(self, frame, detections, fps=None):
        """在原图副本上绘制检测框、类别标签和帧率。"""
        image = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
            label = det.get("label", "?")
            score = det.get("score", 0.0)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            text = "%s %.2f" % (label, score)
            org = (x1, max(18, y1 - 6))
            cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        if self.show_fps and fps is not None:
            cv2.putText(
                image,
                "FPS: %.1f" % fps,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        return image

    def show(self, image):
        if not self.enabled:
            return
        try:
            cv2.imshow(self.window_name, image)
            if self.fullscreen and not self._fullscreen_applied:
                cv2.setWindowProperty(
                    self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                self._fullscreen_applied = True
        except cv2.error as exc:
            self.enabled = False
            print("HDMI 显示不可用，已关闭窗口显示: %s" % exc)

    def poll_key(self):
        if not self.enabled:
            return 255
        return cv2.waitKey(1) & 0xFF

    def close(self):
        if self.enabled:
            cv2.destroyAllWindows()
