"""不依赖 RKNN/摄像头的冒烟测试。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.gpio_ctl import GPIOManager, pin_to_number
from vision.utils import nms_boxes, postprocess_model_zoo

ANCHORS = [
    [[10.0, 13.0], [16.0, 30.0], [33.0, 23.0]],
    [[30.0, 61.0], [62.0, 45.0], [59.0, 119.0]],
    [[116.0, 90.0], [156.0, 198.0], [373.0, 326.0]],
]


def fake_outputs():
    outputs = []
    for size in (80, 40, 20):
        data = np.zeros((1, 255, size, size), dtype=np.float32)
        outputs.append(data)

    # 在 80x80 尺度上放一个高置信度目标
    data = outputs[0]
    anchor = 0
    y, x = 40, 40
    data[0, anchor * 85 + 0, y, x] = 0.25
    data[0, anchor * 85 + 1, y, x] = 0.25
    data[0, anchor * 85 + 2, y, x] = 0.5
    data[0, anchor * 85 + 3, y, x] = 0.5
    data[0, anchor * 85 + 4, y, x] = 0.9
    data[0, anchor * 85 + 5, y, x] = 0.9
    data[0, anchor * 85 + 6:, y, x] = 0.01
    return outputs


def test_postprocess():
    boxes, classes, scores = postprocess_model_zoo(
        fake_outputs(), ANCHORS, (640, 640), conf_thresh=0.5, nms_thresh=0.45
    )
    assert boxes.shape[0] == 1, boxes
    assert classes[0] == 0, classes
    assert scores[0] >= 0.5, scores
    print("postprocess_model_zoo: OK")


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms_boxes(boxes, scores, 0.5)
    assert set(keep.tolist()) == {0, 2}, keep
    print("nms_boxes: OK")


def test_gpio():
    assert pin_to_number("GPIO3_C5") == 117
    manager = GPIOManager(
        {
            "backend": "noop",
            "min_interval": 0.0,
            "rules": [
                {
                    "class": "person",
                    "pin": "GPIO3_C5",
                    "active_high": True,
                    "hold_seconds": 0.01,
                }
            ],
        }
    )
    manager.update([{"label": "person", "class_id": 0, "score": 0.9, "bbox": [0, 0, 1, 1]}])
    manager.close()
    print("gpio_ctl: OK")


if __name__ == "__main__":
    test_postprocess()
    test_nms()
    test_gpio()
    print("所有冒烟测试通过")
