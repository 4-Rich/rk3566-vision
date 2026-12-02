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
        psm=6,
        psm_list=None,
        min_conf=20,
        scale=2.0,
    ):
        if pytesseract is None:
            raise RuntimeError("未安装 pytesseract，请先 apt install tesseract-ocr 并 pip install pytesseract")
        self.lang = lang
        self.whitelist = whitelist
        self.psm = int(psm)
        # 多种 psm 依次尝试，任一拿到高置信度结果就提前结束
        candidates = psm_list if psm_list else [self.psm, 11, 10]
        seen = set()
        self.psm_list = []
        for p in candidates:
            p = int(p)
            if p not in seen:
                seen.add(p)
                self.psm_list.append(p)
        self.min_conf = int(min_conf)
        self.scale = float(scale)
        self._configs = [
            "--psm %d -c tessedit_char_whitelist=%s" % (p, self.whitelist)
            for p in self.psm_list
        ]

    def preprocess(self, bgr):
        """灰度 → 放大 → Otsu 二值化 → 统一成黑字白底 → 闭合笔画。"""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale,
                              interpolation=cv2.INTER_CUBIC)
        # Otsu 全局阈值：对高对比度（白底黑字）比自适应阈值更稳
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 统一成白底黑字（Tesseract 习惯）
        dark = np.count_nonzero(binary == 0)
        if dark > binary.size * 0.5:
            binary = cv2.bitwise_not(binary)
        # 闭合运算连接断裂笔画，避免粗体数字被拆开
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary

    def recognize(self, bgr):
        """返回识别结果列表：[{'text', 'conf', 'bbox'}]，bbox 为原图坐标。"""
        binary = self.preprocess(bgr)
        scale = self.scale
        results = []

        for config in self._configs:
            try:
                data = pytesseract.image_to_data(
                    binary,
                    lang=self.lang,
                    config=config,
                    output_type=pytesseract.Output.DICT,
                )
            except Exception:
                continue

            n = len(data.get("text", []))
            for i in range(n):
                text = str(data["text"][i]).strip()
                if not text or not re.fullmatch(r"[0-9.]+", text):
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    continue
                if conf < self.min_conf:
                    continue

                x, y, bw, bh = (
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                bbox = [
                    int(x / scale),
                    int(y / scale),
                    int((x + bw) / scale),
                    int((y + bh) / scale),
                ]
                item = {"text": text, "conf": conf, "bbox": bbox}

                # 同一数字可能被多个 psm 重复识别，按位置去重、保留高置信度
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                merged = False
                for old in results:
                    ox = (old["bbox"][0] + old["bbox"][2]) / 2.0
                    oy = (old["bbox"][1] + old["bbox"][3]) / 2.0
                    if abs(cx - ox) < 40 and abs(cy - oy) < 40:
                        if conf > old["conf"]:
                            old.update(text=text, conf=conf, bbox=bbox)
                        merged = True
                        break
                if not merged:
                    results.append(item)

            # 已拿到可靠结果就不再尝试后面的 psm，节省时间
            if any(r["conf"] >= 85 for r in results):
                break

        results.sort(key=lambda r: -r["conf"])
        return results

    @staticmethod
    def draw(frame, results, fps=None):
        """在原图上画 FPS 状态栏 + 数字框 + 数字 + 置信度。"""
        image = frame.copy()
        h, w = image.shape[:2]

        # 顶部状态栏：帧率
        bar_h = 34
        cv2.rectangle(image, (0, 0), (w, bar_h), (0, 0, 0), -1)
        fps_text = "FPS: %.1f" % fps if fps is not None else "FPS: --"
        cv2.putText(image, fps_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        # 数字框 + 文字（黑描边 + 绿字，深浅背景都看得清）
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
            label = "%s %.0f%%" % (r["text"], r["conf"])
            ty = max(bar_h + 20, y1 - 8)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 0), 4)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
        return image
