"""基于 RKNN Lite 的 YOLOv5 目标检测器。"""

from pathlib import Path

import cv2
import numpy as np

try:
    from rknnlite.api import RKNNLite
except ImportError:
    RKNNLite = None

from .utils import (
    letterbox,
    postprocess_model_zoo,
    postprocess_standard,
    scale_boxes,
    sigmoid,
)


class YOLOv5RKNN:
    def __init__(
        self,
        model_path,
        input_size=(640, 640),
        anchors_path=None,
        classes_path=None,
        conf_thresh=0.5,
        nms_thresh=0.45,
        output_format="model_zoo",
        apply_sigmoid=False,
    ):
        self.model_path = Path(model_path)
        self.input_size = tuple(int(v) for v in input_size)
        self.conf_thresh = float(conf_thresh)
        self.nms_thresh = float(nms_thresh)
        self.output_format = output_format
        self.apply_sigmoid = bool(apply_sigmoid)
        self.rknn = None

        if not self.model_path.exists():
            raise FileNotFoundError("RKNN 模型不存在: %s" % self.model_path)

        if anchors_path:
            anchors = np.loadtxt(anchors_path, dtype=np.float32)
            self.anchors = anchors.reshape(3, -1, 2).tolist()
        else:
            self.anchors = None

        if classes_path:
            with open(classes_path, "r", encoding="utf-8") as f:
                self.classes = [line.strip() for line in f if line.strip()]
        else:
            self.classes = []

    def load(self):
        if RKNNLite is None:
            raise RuntimeError(
                "未找到 rknnlite，请在 RK3566 板端安装 rknn_toolkit_lite2 的 wheel 包"
            )

        self.rknn = RKNNLite(verbose=False)
        ret = self.rknn.load_rknn(str(self.model_path))
        if ret != 0:
            raise RuntimeError("加载 RKNN 模型失败，错误码: %s" % ret)

        ret = self.rknn.init_runtime()
        if ret != 0:
            raise RuntimeError("初始化 NPU 运行环境失败，错误码: %s" % ret)

        return self

    def infer(self, bgr_frame):
        if self.rknn is None:
            raise RuntimeError("检测器尚未 load()，请先调用 load()")

        padded, scale, pad = letterbox(bgr_frame, self.input_size, color=(0, 0, 0))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        # RKNN 要求 NHWC 4 维输入 [1, H, W, 3]
        rgb = np.expand_dims(rgb, axis=0)

        outputs = self.rknn.inference(inputs=[rgb])
        if outputs is None:
            # 推理被中断（如 Ctrl+C）时返回空结果，让主循环正常退出
            return []
        if isinstance(outputs, np.ndarray):
            outputs = [outputs]
        if self.apply_sigmoid:
            outputs = [sigmoid(output) for output in outputs]

        if self.output_format == "model_zoo":
            if self.anchors is None:
                raise ValueError("model_zoo 格式必须提供 anchors 文件")
            boxes, classes, scores = postprocess_model_zoo(
                outputs,
                self.anchors,
                self.input_size,
                self.conf_thresh,
                self.nms_thresh,
            )
        elif self.output_format == "standard":
            boxes, classes, scores = postprocess_standard(
                outputs, self.input_size, self.conf_thresh, self.nms_thresh
            )
        else:
            raise ValueError("不支持的 output_format: %s" % self.output_format)

        if boxes.size == 0:
            return []

        boxes = scale_boxes(boxes, scale, pad)
        height, width = bgr_frame.shape[:2]
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)

        detections = []
        for box, cls, score in zip(boxes, classes, scores):
            class_id = int(cls)
            label = (
                self.classes[class_id]
                if class_id < len(self.classes)
                else "class_%d" % class_id
            )
            detections.append(
                {
                    "class_id": class_id,
                    "label": label,
                    "score": float(score),
                    "bbox": [int(round(v)) for v in box],
                }
            )
        return detections

    def close(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None
