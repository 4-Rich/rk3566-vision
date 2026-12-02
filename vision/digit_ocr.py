"""1-8 个位数专用识别：OpenCV 模板匹配，不依赖 Tesseract。

场景固定为白底黑字（或黑底白字）的单个印刷体大数字，位置不固定。
从画面中自动定位数字，归一化后与内置字体模板比对，取最匹配的数字。
相比通用 OCR，对 1-8 更准、更快（毫秒级）。
"""

import cv2
import numpy as np

# 用于生成模板的字体，覆盖常见印刷体风格
_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
]


class DigitRecognizer:
    def __init__(self, lang="eng", whitelist=None, psm=None,
                 psm_list=None, min_conf=20, scale=2.0, **kwargs):
        # 参数保留只为兼容旧 config，实际识别用模板匹配
        self.min_conf = int(min_conf)
        self.scale = float(scale)
        self._templates = self._build_templates()

    def _build_templates(self):
        """为 1-8 各生成多个字体的模板，归一化到 24x32。"""
        templates = []
        for digit in range(1, 9):
            text = str(digit)
            for font in _FONTS:
                for thickness in (2, 3, 4):
                    canvas = np.zeros((48, 48), dtype=np.uint8)
                    (tw, th), baseline = cv2.getTextSize(text, font, 1.0, thickness)
                    ox = (48 - tw) // 2
                    oy = (48 + th) // 2
                    if ox < 0 or oy - th < 0:
                        continue
                    cv2.putText(canvas, text, (ox, oy), font, 1.0, 255, thickness)
                    norm = self._normalize_mask(canvas)
                    if norm is not None:
                        templates.append((digit, norm))
        return templates

    @staticmethod
    def _normalize_mask(mask):
        """把白字黑底的 mask 等比居中缩放到 24x32。"""
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        crop = mask[y1:y2 + 1, x1:x2 + 1]
        ch, cw = crop.shape[:2]
        if ch == 0 or cw == 0:
            return None
        canvas = np.zeros((32, 24), dtype=np.uint8)
        s = min(28.0 / ch, 20.0 / cw)
        nw, nh = max(1, int(cw * s)), max(1, int(ch * s))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (24 - nw) // 2
        oy = (32 - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
        return canvas

    def _locate(self, bgr):
        """定位画面中的数字，返回归一化 24x32 图和原图 bbox。"""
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

        # 找连通域候选：面积够大、形状像数字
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
            return None, None

        candidates.sort(key=lambda t: -t[0])
        _, x, y, bw, bh = candidates[0]
        mx = max(2, int(bw * 0.08))
        my = max(2, int(bh * 0.08))
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(w, x + bw + mx)
        y2 = min(h, y + bh + my)
        roi = (clean[y1:y2, x1:x2] < 128).astype(np.uint8) * 255  # 白字黑底
        norm = self._normalize_mask(roi)
        return norm, [x1, y1, x2, y2]

    def recognize(self, bgr):
        """返回 [{'text', 'conf', 'bbox'}]，只识别 1-8。"""
        norm, bbox = self._locate(bgr)
        if norm is None or bbox is None:
            return []

        # 每个数字取它所有字体模板里的最高分，再横向比较 1-8
        digit_scores = {}
        for digit, tmpl in self._templates:
            score = float(cv2.matchTemplate(norm, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > digit_scores.get(digit, -1.0):
                digit_scores[digit] = score

        ranked = sorted(digit_scores.items(), key=lambda kv: -kv[1])
        best_digit, best_score = ranked[0]
        second_score = ranked[1][1]

        # 画面里根本没有数字时，所有分数都很低，直接放弃
        if best_score < 0.18:
            return []

        # 置信度主要看"领先第二名的幅度"，对斜拍/光照更稳
        margin = best_score - second_score
        conf = int(max(0, min(99, 55 + margin * 90 + max(0.0, best_score - 0.3) * 30)))
        if conf < self.min_conf:
            return []

        return [{"text": str(best_digit), "conf": float(conf), "bbox": bbox}]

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
            # 醒目标注：数字 + 置信度（红字带黑描边，深浅背景都清楚）
            label = "Digit %s  %.0f%%" % (r["text"], r["conf"])
            ty = max(bar_h + 28, y1 - 12)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 0), 5)
            cv2.putText(image, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 60, 255), 2)
        return image
