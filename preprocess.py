"""Image preprocessing shared by training and serving."""
import numpy as np
from PIL import Image

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_ink(source):
    """Crop to the signature and pad to a square. Returns uint8, ink is bright."""
    gray = np.asarray(Image.open(source).convert("L"), dtype=np.float32)
    ink = np.clip(np.median(gray) - gray, 0, 255)  # remove paper background
    ys, xs = np.where(ink > 40)
    if len(ys) == 0:
        raise ValueError("No signature found in the image")
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ink = ink * (255.0 / ink.max())
    h, w = ink.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top:top + h, left:left + w] = ink.astype(np.uint8)
    return np.asarray(Image.fromarray(canvas).resize((SIZE, SIZE), Image.BILINEAR))


def to_tensor(ink):
    """uint8 (H, W) -> normalised float32 (3, H, W)."""
    x = ink.astype(np.float32) / 255.0
    x = (x[..., None] - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
