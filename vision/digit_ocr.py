"""印刷体数字识别：OpenCV 预处理 + Tesseract OCR。

不依赖 RKNN/NPU，CPU 即可运行。适用于数字位置不固定的场景。
"""

import re

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    pytesseract = None


class DigitRecognizer:
    def __init__(
        self,
        lang="eng",
        whitelist="0123456789.",
        psm=11,
        min_conf=30,
        scale=2.0,
    ):
        if pytesseract is None:
            raise RuntimeError("未安装 pytesseract，请先 apt install tesseract-ocr 并 pip install pytesseract")
        self.lang = lang
        self.whitelist = whitelist
        self.psm = int(psm)
        self.min_conf = int(min_conf)
        self.scale = float(scale)
        self._config = "--psm %d -c tessedit_char_whitelist=%s" % (self.psm, self.whitelist)

    def preprocess(self, bgr):
        """灰度 → 放大 → 自适应二值化 → 去噪，提升小数字识别率。"""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        # 自适应阈值，对光照变化更稳
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )
        # 轻微形态学开运算去噪点
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return binary

    def recognize(self, bgr):
        """返回识别结果列表：[{'text', 'conf', 'bbox'}]，bbox 为原图坐标。"""
        binary = self.preprocess(bgr)
        h, w = binary.shape
        scale = self.scale

        data = pytesseract.image_to_data(
            binary,
            lang=self.lang,
            config=self._config,
            output_type=pytesseract.Output.DICT,
        )

        results = []
        n = len(data.get("text", []))
        for i in range(n):
            text = str(data["text"][i]).strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                continue
            if conf < self.min_conf:
                continue
            # 只要纯数字（可含小数点）
            if not re.fullmatch(r"[0-9.]+", text):
                continue
            x, y, bw, bh = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
            results.append(
                {
                    "text": text,
                    "conf": conf,
                    "bbox": [
                        int(x / scale),
                        int(y / scale),
                        int((x + bw) / scale),
                        int((y + bh) / scale),
                    ],
                }
            )
        return results

    @staticmethod
    def draw(frame, results):
        """在原图上画识别框和文字。"""
        image = frame.copy()
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
            text = "%s %.0f%%" % (r["text"], r["conf"])
            cv2.putText(image, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 3)
            cv2.putText(image, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 1)
        return image
