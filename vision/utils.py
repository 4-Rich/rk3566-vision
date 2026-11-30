"""图像预处理与检测后处理工具函数。"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    """等比例缩放并补边，返回 (padded, scale, pad)。"""
    import cv2

    height, width = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    scale = min(new_shape[0] / height, new_shape[1] / width)
    new_unpad = (int(round(width * scale)), int(round(height * scale)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2.0
    dh /= 2.0

    if (width, height) != new_unpad:
        resized = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = im

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (dw, dh)


def scale_boxes(boxes, scale, pad):
    """把 letterbox 坐标系下的框映射回原图坐标系。"""
    dw, dh = pad
    mapped = boxes.astype(np.float32).copy()
    mapped[:, 0::2] = (mapped[:, 0::2] - dw) / scale
    mapped[:, 1::2] = (mapped[:, 1::2] - dh) / scale
    return mapped


def nms_boxes(boxes, scores, threshold):
    """非极大值抑制，返回保留框的索引。"""
    if len(boxes) == 0:
        return np.array([], dtype=int)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= threshold]

    return np.array(keep, dtype=int)


def box_process(position, anchors, input_size):
    """解析 model_zoo 格式单尺度输出，position 形状为 (3, 4, h, w)。"""
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)

    stride = np.array(
        [input_size[1] / grid_h, input_size[0] / grid_w], dtype=np.float32
    ).reshape(1, 2, 1, 1)
    col = np.repeat(col, len(anchors), axis=0)
    row = np.repeat(row, len(anchors), axis=0)

    anchor_array = np.asarray(anchors, dtype=np.float32)
    anchor_array = anchor_array.reshape(anchor_array.shape[0], anchor_array.shape[1], 1, 1)
    box_xy = position[:, :2, :, :] * 2.0 - 0.5
    box_wh = np.power(position[:, 2:4, :, :] * 2.0, 2) * anchor_array
    box_xy = (box_xy + grid) * stride

    xyxy = np.concatenate(
        (box_xy - box_wh / 2.0, box_xy + box_wh / 2.0), axis=1
    )
    return xyxy


def _flatten_channel_first(x):
    channels = x.shape[1]
    x = x.transpose(0, 2, 3, 1)
    return x.reshape(-1, channels)


def postprocess_model_zoo(outputs, anchors, input_size, conf_thresh, nms_thresh):
    """解析 RKNN model_zoo 优化版 YOLOv5 的三个尺度输出。"""
    boxes_list, scores_list, classes_list = [], [], []
    for i, output in enumerate(outputs):
        output = output.reshape(3, -1, output.shape[-2], output.shape[-1])
        boxes_list.append(box_process(output[:, :4, :, :], anchors[i], input_size))
        scores_list.append(output[:, 4:5, :, :])
        classes_list.append(output[:, 5:, :, :])

    boxes = np.concatenate([_flatten_channel_first(b) for b in boxes_list])
    scores = np.concatenate(
        [_flatten_channel_first(s).reshape(-1) for s in scores_list]
    )
    class_probs = np.concatenate([_flatten_channel_first(c) for c in classes_list])

    class_max = class_probs.max(axis=1)
    classes = class_probs.argmax(axis=1)
    confidence = class_max * scores
    mask = confidence >= conf_thresh
    if not np.any(mask):
        return np.empty((0, 4), dtype=np.float32), np.array([], dtype=int), np.array([])

    boxes = boxes[mask]
    classes = classes[mask]
    confidence = confidence[mask]

    kept_boxes, kept_scores, kept_classes = [], [], []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        keep = nms_boxes(boxes[idx], confidence[idx], nms_thresh)
        if keep.size == 0:
            continue
        kept_boxes.append(boxes[idx][keep])
        kept_scores.append(confidence[idx][keep])
        kept_classes.append(classes[idx][keep])

    if not kept_boxes:
        return np.empty((0, 4), dtype=np.float32), np.array([], dtype=int), np.array([])

    return (
        np.concatenate(kept_boxes),
        np.concatenate(kept_classes),
        np.concatenate(kept_scores),
    )


def postprocess_standard(outputs, input_size, conf_thresh, nms_thresh):
    """解析标准 YOLOv5 输出 (1, N, 85) 或 (N, 85)。"""
    output = np.asarray(outputs[0])
    if output.ndim == 3:
        output = output[0]
    if output.ndim != 2 or output.shape[1] < 85:
        raise ValueError(
            "standard 输出格式应为 (1, N, 85) 或 (N, 85)，当前形状为 %s" % (output.shape,)
        )

    box_xywh = output[:, :4].astype(np.float32)
    objectness = sigmoid(output[:, 4])
    class_probs = sigmoid(output[:, 5:85])
    class_max = class_probs.max(axis=1)
    classes = class_probs.argmax(axis=1)
    confidence = objectness * class_max

    mask = confidence >= conf_thresh
    if not np.any(mask):
        return np.empty((0, 4), dtype=np.float32), np.array([], dtype=int), np.array([])

    box_xywh = box_xywh[mask]
    classes = classes[mask]
    confidence = confidence[mask]

    cx, cy, bw, bh = box_xywh[:, 0], box_xywh[:, 1], box_xywh[:, 2], box_xywh[:, 3]
    boxes = np.stack(
        (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0), axis=1
    )

    kept_boxes, kept_scores, kept_classes = [], [], []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        keep = nms_boxes(boxes[idx], confidence[idx], nms_thresh)
        if keep.size == 0:
            continue
        kept_boxes.append(boxes[idx][keep])
        kept_scores.append(confidence[idx][keep])
        kept_classes.append(classes[idx][keep])

    if not kept_boxes:
        return np.empty((0, 4), dtype=np.float32), np.array([], dtype=int), np.array([])

    return (
        np.concatenate(kept_boxes),
        np.concatenate(kept_classes),
        np.concatenate(kept_scores),
    )
