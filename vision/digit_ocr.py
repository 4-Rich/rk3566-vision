"""1-8 个位数识别：OpenCV 定位数字 + ONNX 深度学习分类。

模型由 train/train_digit.py 训练，板端用 OpenCV DNN 加载，纯 CPU 运行。
场景：白底黑字（或黑底白字）的单个印刷体大数字，位置不固定。
"""

import os

import cv2
import numpy as np

CLASSES = [1, 2, 3, 4, 5, 6, 7, 8]
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DigitRecognizer:
    def __init__(self, lang="eng", whitelist=None, psm=None,
                 psm_list=None, min_conf=20, scale=2.0,
                 model_path=None, **kwargs):
        # 参数兼容旧 config；min_conf 这里当置信度下限用
        self.min_conf = int(min_conf)
        self.scale = float(scale)

        # 定位 ONNX 模型
        if model_path is None:
            model_path = os.path.join(BASE_DIR, "models", "digit18.onnx")
        self.model_path = model_path
        self.net = None
        if os.path.exists(model_path):
            self.net = cv2.dnn.readNetFromONNX(model_path)
        else:
            print("[WARN] 未找到模型 %s，识别将不可用" % model_path)

    def _locate(self, bgr):
        """定位画面中的数字，返回 32x32 归一化图和原图 bbox。"""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # Otsu 二值化，统一成白底黑字
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = np.count_nonzero(binary == 0)
        if dark > binary.size * 0.5:
            binary = cv2.bitwise_not(binary)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(clean, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        img_area = float(h * w)
        candidates = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if area < img_area * 0.002 or bw < 12 or bh < 20:
                continue
            ar = bw / float(bh)
            if ar < 0.25 or ar > 1.6:
                continue
            fill = area / float(bw * bh)
            if fill < 0.10 or fill > 0.85:
                continue
            candidates.append((area, x, y, bw, bh))

        if not candidates:
            # 兜底：整图
            mask = (clean < 128).astype(np.uint8) * 255
            if mask.sum() == 0:
                return None, None
            ys, xs = np.where(mask > 0)
            x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            candidates = [(mask.sum(), x1, y1, x2 - x1 + 1, y2 - y1 + 1)]

        candidates.sort(key=lambda t: -t[0])
        _, x, y, bw, bh = candidates[0]
        mx = max(2, int(bw * 0.08))
        my = max(2, int(bh * 0.08))
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(w, x + bw + mx)
        y2 = min(h, y + bh + my)

        # 从原灰度图裁剪（保留笔画灰度，不只用二值），白底黑字
        roi = gray[y1:y2, x1:x2]
        if dark > binary.size * 0.5:
            roi = 255 - roi  # 原图是黑底白字时反色

        # 等比居中缩放到 32x32（与训练一致）
        canvas = np.full((32, 32), 255, dtype=np.uint8)
        rh, rw = roi.shape[:2]
        if rh == 0 or rw == 0:
            return None, None
        s = min(28.0 / rh, 28.0 / rw)
        nw, nh = max(1, int(rw * s)), max(1, int(rh * s))
        resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (32 - nw) // 2
        oy = (32 - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized

        return canvas, [x1, y1, x2, y2]

    def recognize(self, bgr):
        """返回 [{'text', 'conf', 'bbox'}]，只识别 1-8。"""
        if self.net is None:
            return []
        norm, bbox = self._locate(bgr)
        if norm is None or bbox is None:
            return []

        # 输入归一到 [0,1]：训练时白底=1、黑字=0，这里保持一致
        blob = norm.astype(np.float32) / 255.0
        blob = blob[None, None, :, :]  # N,1,32,32
        self.net.setInput(blob)
        out = self.net.forward().flatten()

        # softmax
        e = np.exp(out - out.max())
        probs = e / e.sum()
        idx = int(probs.argmax())
        conf = float(probs[idx])
        digit = CLASSES[idx]

        if conf < self.min_conf / 100.0:  # min_conf 当百分比用，20 -> 0.20
            return []

        return [{"text": str(digit), "conf": conf * 100.0, "bbox": bbox}]

    @staticmethod
    def draw(frame, results, fps=None):
        """在原图上画 FPS 状态栏 + 数字框 + 数字 + 置信度。"""
        image = frame.copy()
        h, w = image.shape[:2]

        bar_h = 34
        cv2.rectangle(image, (0, 0), (w, bar_h), (0, 0, 0), -1)
        fps_text = "FPS: %.1f" % fps if fps is not None else "FPS: --"
        cv2.putText(image, fps_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            # 红框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            # 醒目标注：数字 + 置信度（红字带黑描边）
            label = "Digit %s  %.0f%%" % (r["text"], r["conf"])
            ty = max(bar_h + 28, y1 - 12)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 0), 5)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 60, 255), 2)
        return image
