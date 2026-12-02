"""训练 1-8 个位数分类器，导出 ONNX 供板端 OpenCV DNN 使用。

在 Windows 本地运行（需要 torch / onnx / pillow）：
    python train/train_digit.py

产物：models/digit18.onnx  （放到板子 models/ 目录）
"""

import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "models")
OUT_ONNX = os.path.join(OUT_DIR, "digit18.onnx")
IMG = 32
CLASSES = list(range(1, 9))  # 1-8

# 选常见字体，尽量覆盖不同字形风格
_FONT_KEYWORDS = [
    "arial", "calibri", "segoe", "tahoma", "verdana", "times", "cambria",
    "candara", "consola", "century", "comic", "frank", "gabriola", "georgia",
    "impact", "lucida", "trebuc", "msyh", "simhei", "simsun", "deng",
    "bahnschrift", "inkfree", "soans", "source han", "noto", "sansserif",
]
FONT_DIR = r"C:/Windows/Fonts"
REAL_DIR = os.path.join(BASE, "train", "real_samples")


def collect_fonts():
    fonts = glob.glob(os.path.join(FONT_DIR, "*.ttf")) + glob.glob(os.path.join(FONT_DIR, "*.otf"))
    sel = [f for f in fonts if any(k in os.path.basename(f).lower() for k in _FONT_KEYWORDS)]
    return sel if sel else fonts


def render_digit(digit, font_path, rng, img_size=IMG):
    """渲染单个数字，带随机旋转/缩放/位置/光照/噪声，模拟摄像头画面。"""
    # 白底黑字画布（比目标大，方便旋转裁剪）
    s = img_size * 3
    canvas = Image.new("L", (s, s), 255)
    draw = ImageDraw.Draw(canvas)

    size = rng.randint(int(img_size * 0.9), int(img_size * 1.9))
    try:
        font = ImageFont.truetype(font_path, size)
    except Exception:
        return None

    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (s - tw) / 2 + rng.randint(-6, 6)
    y = (s - th) / 2 - bbox[1] + rng.randint(-6, 6)
    fill = rng.randint(0, 60)
    draw.text((x, y), text, font=font, fill=fill)

    # 随机旋转
    angle = rng.uniform(-18, 18)
    canvas = canvas.rotate(angle, resample=Image.BILINEAR, fillcolor=255)

    # 随机裁一块再缩放到 img_size
    margin = int(s * 0.25)
    crop_size = s - 2 * margin
    cx = s // 2 + rng.randint(-int(margin * 0.5), int(margin * 0.5))
    cy = s // 2 + rng.randint(-int(margin * 0.5), int(margin * 0.5))
    half = crop_size // 2
    box = (cx - half, cy - half, cx + half, cy + half)
    canvas = canvas.crop(box).resize((img_size, img_size), Image.BILINEAR)

    arr = np.asarray(canvas, dtype=np.float32) / 255.0

    # 随机亮度/对比度
    arr = arr * rng.uniform(0.65, 1.15)
    arr = np.clip(arr, 0, 1)

    # 随机高斯噪声
    if rng.random() < 0.5:
        arr = arr + np.random.normal(0, rng.uniform(0.01, 0.06), arr.shape)
        arr = np.clip(arr, 0, 1)

    # 偶尔反色（黑底白字）
    if rng.random() < 0.12:
        arr = 1.0 - arr

    return arr


def augment_real_image(pil_img, rng, img_size=IMG):
    """对一张真实卡片照片做增强：裁剪数字 + 旋转 + 光照 + 噪声。"""
    s = img_size * 3
    im = pil_img.convert("L")
    # 先放大到统一画布
    im = im.resize((s, s), Image.BILINEAR)

    # 找数字区域（深色像素），裁掉周围白边
    arr = np.asarray(im)
    mask = arr < np.percentile(arr, 25)
    ys, xs = np.where(mask)
    if len(xs) > 10:
        x1, x2 = max(0, xs.min() - 4), min(s, xs.max() + 5)
        y1, y2 = max(0, ys.min() - 4), min(s, ys.max() + 5)
        # 裁成正方形并居中放大
        bw, bh = x2 - x1, y2 - y1
        side = max(bw, bh)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box = (int(cx - side / 2), int(cy - side / 2),
               int(cx + side / 2), int(cy + side / 2))
        try:
            im = im.crop(box)
        except Exception:
            pass

    # 旋转
    angle = rng.uniform(-15, 15)
    im = im.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
    im = im.resize((img_size, img_size), Image.BILINEAR)

    a = np.asarray(im, dtype=np.float32) / 255.0
    a = np.clip(a * rng.uniform(0.7, 1.15), 0, 1)
    if rng.random() < 0.5:
        a = np.clip(a + np.random.normal(0, rng.uniform(0.01, 0.05), a.shape), 0, 1)
    if rng.random() < 0.1:
        a = 1.0 - a
    return a


def load_real_samples(samples_per_digit=900, seed=7):
    """读取 train/real_samples/ 下 1.jpg~8.jpg，增强扩充。没有则返回空。"""
    rng = random.Random(seed)
    np.random.seed(seed)
    xs, ys = [], []
    found = 0
    for digit in CLASSES:
        img = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            p = os.path.join(REAL_DIR, "%d%s" % (digit, ext))
            if os.path.exists(p):
                try:
                    img = Image.open(p)
                except Exception:
                    img = None
                break
        if img is None:
            continue
        found += 1
        for _ in range(samples_per_digit):
            xs.append(augment_real_image(img, rng))
            ys.append(digit)
    if found:
        print("real samples found:", found, "digits ->", len(xs), "images")
    return xs, ys


def make_dataset(samples_per_digit=1800, seed=42):
    rng = random.Random(seed)
    np.random.seed(seed)
    fonts = collect_fonts()
    print("using fonts:", len(fonts))

    xs, ys = [], []
    for digit in CLASSES:
        for i in range(samples_per_digit):
            font = rng.choice(fonts)
            arr = render_digit(digit, font, rng)
            if arr is None:
                continue
            xs.append(arr)
            ys.append(digit)

    # 混入真实卡片照片（如果有）
    rx, ry = load_real_samples()
    xs.extend(rx)
    ys.extend(ry)

    x = np.stack(xs).astype(np.float32)[:, None, :, :]  # N,1,32,32
    y = np.array([CLASSES.index(d) for d in ys], dtype=np.int64)
    return torch.from_numpy(x), torch.from_numpy(y), len(fonts)


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 24, 3, padding=1)
        self.conv2 = nn.Conv2d(24, 48, 3, padding=1)
        self.conv3 = nn.Conv2d(48, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, len(CLASSES))

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)      # 16
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)      # 8
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)      # 4
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(42)

    print("generating dataset...")
    x, y, nfonts = make_dataset()
    print("dataset:", x.shape, "fonts:", nfonts)

    # 划分训练/验证
    n = x.shape[0]
    idx = torch.randperm(n)
    split = int(n * 0.9)
    xtr, ytr = x[idx[:split]], y[idx[:split]]
    xva, yva = x[idx[split:]], y[idx[split:]]

    model = DigitNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    batch = 128
    for epoch in range(12):
        model.train()
        total, correct = 0, 0.0
        for i in range(0, len(xtr), batch):
            xb, yb = xtr[i:i + batch], ytr[i:i + batch]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
        # 验证
        model.eval()
        with torch.no_grad():
            val_out = model(xva)
            val_acc = (val_out.argmax(1) == yva).float().mean().item()
        print("epoch %02d loss %.4f train %.3f val %.4f" % (
            epoch + 1, total / len(xtr), correct / len(xtr), val_acc))

    # 导出 ONNX
    model.eval()
    dummy = torch.zeros(1, 1, IMG, IMG)
    torch.onnx.export(
        model, dummy, OUT_ONNX,
        input_names=["input"], output_names=["output"],
        opset_version=11,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print("exported:", OUT_ONNX, os.path.getsize(OUT_ONNX), "bytes")


if __name__ == "__main__":
    main()
