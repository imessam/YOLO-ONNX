from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
import requests
from PIL import Image


@dataclass
class LetterboxInfo:
    ratio: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0
    input_width: int = 640
    input_height: int = 640


def open_image(url: str) -> Image.Image:
    """Download an image from an HTTP(S) URL or open a local path via PIL."""
    if url.startswith(("http://", "https://")):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    return Image.open(url).convert("RGB")


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int],
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize and pad an image while preserving aspect ratio (Ultralytics style).

    Args:
        image: Input HWC image (RGB).
        target_size: (target_width, target_height).
        pad_color: Border fill color.
    """
    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size

    ratio = min(target_h / orig_h, target_w / orig_w)
    new_unpad_w = int(round(orig_w * ratio))
    new_unpad_h = int(round(orig_h * ratio))

    dw = (target_w - new_unpad_w) * 0.5
    dh = (target_h - new_unpad_h) * 0.5

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    bottom += target_h - (new_unpad_h + top + bottom)
    right += target_w - (new_unpad_w + left + right)

    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )

    info = LetterboxInfo(
        ratio=float(ratio),
        pad_x=float((target_w - orig_w * ratio) * 0.5),
        pad_y=float((target_h - orig_h * ratio) * 0.5),
        input_width=int(target_w),
        input_height=int(target_h),
    )
    return out, info


def scale_box_from_letterbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    info: LetterboxInfo,
    orig_width: int,
    orig_height: int,
) -> tuple[float, float, float, float]:
    """Map [x1, y1, x2, y2] from letterbox space to clamped float [x, y, w, h]."""
    inv_ratio = (1.0 / info.ratio) if info.ratio > 0 else 1.0
    sx1 = max(0.0, min((float(x1) - info.pad_x) * inv_ratio, float(orig_width)))
    sy1 = max(0.0, min((float(y1) - info.pad_y) * inv_ratio, float(orig_height)))
    sx2 = max(0.0, min((float(x2) - info.pad_x) * inv_ratio, float(orig_width)))
    sy2 = max(0.0, min((float(y2) - info.pad_y) * inv_ratio, float(orig_height)))
    return (sx1, sy1, max(0.0, sx2 - sx1), max(0.0, sy2 - sy1))


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    score_threshold: float,
    iou_threshold: float,
) -> list[int]:
    """Run NMS on floating-point [x, y, w, h] boxes."""
    if len(boxes) == 0:
        return []

    keep_mask = scores > score_threshold
    valid_indices = np.flatnonzero(keep_mask)
    if len(valid_indices) == 0:
        return []

    order = valid_indices[np.argsort(scores[valid_indices])[::-1]]
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = x1 + np.maximum(0.0, boxes[:, 2])
    y2 = y1 + np.maximum(0.0, boxes[:, 3])
    areas = (x2 - x1) * (y2 - y1)

    kept: list[int] = []
    while len(order) > 0:
        curr = int(order[0])
        kept.append(curr)
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[curr], x1[rest])
        iy1 = np.maximum(y1[curr], y1[rest])
        ix2 = np.minimum(x2[curr], x2[rest])
        iy2 = np.minimum(y2[curr], y2[rest])

        iw = np.maximum(0.0, ix2 - ix1)
        ih = np.maximum(0.0, iy2 - iy1)
        inter = iw * ih
        union = areas[curr] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return kept


def load_class_names(path: str) -> list[str]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic BGR color per class ID (Knuth multiplicative hash)."""
    h = (int(class_id) * 2654435761) & 0xFFFFFFFF
    return (h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF)


def draw_detections(
    image: np.ndarray,
    detections: list,
    class_names: Optional[list[str]] = None,
    fps: float = -1.0,
) -> np.ndarray:
    """Draw bounding boxes, optional masks, labels, and FPS overlay on BGR image."""
    result = image.copy()
    names = class_names or []

    has_masks = any(det.mask is not None for det in detections)
    if has_masks:
        overlay = result.copy()
        for det in detections:
            if det.mask is not None and det.mask.shape[:2] == result.shape[:2]:
                overlay[det.mask > 0] = class_color(det.class_id)
        cv2.addWeighted(overlay, 0.5, result, 0.5, 0.0, result)

    for det in detections:
        if det.box is None:
            continue
        x, y, w, h = det.box.x, det.box.y, det.box.width, det.box.height
        color = class_color(det.class_id)
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

        label = (
            names[det.class_id]
            if 0 <= det.class_id < len(names)
            else f"class_{det.class_id}"
        )
        text = f"{label} {det.conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
        top = max(0, y - th - 6)
        cv2.rectangle(result, (x, top), (x + tw + 6, top + th + 6), color, -1)
        cv2.putText(result, text, (x + 3, top + th + 2), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if fps >= 0.0:
        cv2.putText(result, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    return result
