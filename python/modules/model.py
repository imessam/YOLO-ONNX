import os
import sys
import time
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

from .onnx_runtime import OnnxRuntimeSession
from .utils import (
    LetterboxInfo,
    draw_detections,
    letterbox,
    load_class_names,
    nms_boxes,
    open_image,
    scale_box_from_letterbox,
)

_DET_DATA_PY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "libs", "DetectionData", "python")
)
if os.path.isdir(_DET_DATA_PY_DIR) and _DET_DATA_PY_DIR not in sys.path:
    sys.path.insert(0, _DET_DATA_PY_DIR)

from detection_data import BoundingBox, Detection, Detections, NormalizedBoundingBox  # noqa: E402

ImageInput = Union[str, os.PathLike, np.ndarray, Image.Image]

DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_MAX_NUMBER_BOXES = 300
DEFAULT_INPUT_SIZE = 640
NMS_CLASS_OFFSET = 7680.0


class YOLOModel:
    """High-level class for Ultralytics YOLO ONNX inference (NMS & END2END)."""

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        provider: str = "auto",
        trt_cache_path: Optional[str] = None,
        labels_path: Optional[str] = None,
        output_format: str = "auto",
    ):
        fmt = (output_format or "auto").lower()
        if fmt in {"nms_free", "nms-free"}:
            fmt = "end2end"
        if fmt not in {"auto", "nms", "end2end"}:
            raise ValueError(
                f"Unsupported YOLO output format '{output_format}'. Expected 'auto', 'nms', or 'end2end'."
            )
        self.output_format = fmt

        self.ort_session_ = OnnxRuntimeSession(
            model_path,
            device=device,
            provider=provider,
            trt_cache_path=trt_cache_path,
        )
        input_shape = self.ort_session_.get_input_shape()
        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D NCHW input shape, got {input_shape}")

        channels, height, width = input_shape[1], input_shape[2], input_shape[3]
        self.input_channels = int(channels) if isinstance(channels, int) and channels > 0 else 3
        self.input_height = int(height) if isinstance(height, int) and height > 0 else DEFAULT_INPUT_SIZE
        self.input_width = int(width) if isinstance(width, int) and width > 0 else DEFAULT_INPUT_SIZE
        self.class_names = load_class_names(labels_path) if labels_path else []

    @staticmethod
    def _load_bgr_image(image: ImageInput) -> np.ndarray:
        if isinstance(image, (str, os.PathLike)):
            path_str = os.fspath(image)
            if path_str.startswith(("http://", "https://")):
                pil_img = open_image(path_str)
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            bgr = cv2.imread(path_str)
            if bgr is None:
                if not os.path.exists(path_str):
                    raise FileNotFoundError(f"Could not load image: {path_str}")
                pil_img = open_image(path_str)
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            return bgr

        if isinstance(image, Image.Image):
            return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Input image array is empty.")
            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.ndim == 3 and image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if image.ndim == 3 and image.shape[2] == 3:
                return image
            raise ValueError(f"Unsupported image shape: {image.shape}")

        raise TypeError(
            f"Unsupported image type '{type(image).__name__}'. "
            "Expected file path/URL, numpy.ndarray (BGR), or PIL.Image.Image."
        )

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        letterboxed, info = letterbox(rgb, (self.input_width, self.input_height))
        if self.input_channels == 1:
            gray = cv2.cvtColor(letterboxed, cv2.COLOR_RGB2GRAY)
            chw = (gray.astype(np.float32) / 255.0)[np.newaxis, :, :]
        else:
            chw = np.transpose(letterboxed.astype(np.float32) / 255.0, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32, copy=False), info

    def _post_process(
        self,
        outputs: list[np.ndarray],
        info: LetterboxInfo,
        origin_height: int,
        origin_width: int,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES,
    ) -> list[Detection]:
        if max_number_boxes <= 0 or not outputs:
            return []

        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim == 3:
            raw = raw[0]
        elif raw.ndim != 2:
            raise ValueError(f"Expected 2D or 3D YOLO output tensor, got shape {raw.shape}")

        if raw.size == 0:
            return []

        fmt = self.output_format
        if fmt == "auto":
            fmt = "end2end" if (raw.shape[1] == 6 and raw.shape[0] != 6) else "nms"

        inv_w = (1.0 / origin_width) if origin_width > 0 else 0.0
        inv_h = (1.0 / origin_height) if origin_height > 0 else 0.0

        def _make_det(box_f: tuple[float, float, float, float], score: float, cls_id: int) -> Detection:
            bx, by, bw, bh = box_f
            return Detection(
                box=BoundingBox(int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))),
                normalized_box=NormalizedBoundingBox(bx * inv_w, by * inv_h, bw * inv_w, bh * inv_h),
                conf=float(score),
                class_id=int(cls_id),
            )

        if fmt == "end2end":
            if raw.shape[1] < 6:
                raise ValueError("END2END YOLO output expects at least 6 columns.")
            scores = raw[:, 4]
            valid = raw[scores > confidence_threshold]
            if len(valid) == 0:
                return []
            valid = valid[np.argsort(valid[:, 4])[::-1]][:max_number_boxes]
            detections: list[Detection] = []
            for row in valid:
                box_f = scale_box_from_letterbox(
                    row[0], row[1], row[2], row[3], info, origin_width, origin_height
                )
                if box_f[2] > 0 and box_f[3] > 0:
                    detections.append(_make_det(box_f, float(row[4]), int(round(float(row[5])))))
            return detections

        # Standard NMS format: [4+C, N] or [N, 4+C]
        preds = raw.T if (raw.shape[0] < raw.shape[1] and raw.shape[0] >= 5) else raw
        if preds.shape[1] < 5:
            return []

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), class_ids]
        mask = scores > confidence_threshold
        if not np.any(mask):
            return []

        preds = preds[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = cx - w * 0.5
        y1 = cy - h * 0.5
        x2 = cx + w * 0.5
        y2 = cy + h * 0.5

        scaled_boxes = []
        nms_input_boxes = []
        kept_scores = []
        kept_cls = []

        for i in range(len(scores)):
            box_f = scale_box_from_letterbox(
                x1[i], y1[i], x2[i], y2[i], info, origin_width, origin_height
            )
            if box_f[2] <= 0.0 or box_f[3] <= 0.0:
                continue
            offset = float(class_ids[i]) * NMS_CLASS_OFFSET
            scaled_boxes.append(box_f)
            nms_input_boxes.append([box_f[0] + offset, box_f[1] + offset, box_f[2], box_f[3]])
            kept_scores.append(scores[i])
            kept_cls.append(int(class_ids[i]))

        if not scaled_boxes:
            return []

        indices = nms_boxes(
            np.asarray(nms_input_boxes, dtype=np.float32),
            np.asarray(kept_scores, dtype=np.float32),
            confidence_threshold,
            iou_threshold,
        )[:max_number_boxes]

        return [_make_det(scaled_boxes[idx], kept_scores[idx], kept_cls[idx]) for idx in indices]

    def predict(
        self,
        image: ImageInput,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES,
    ) -> tuple[list[Detection], dict[str, float]]:
        start_total = time.perf_counter()

        image_bgr = self._load_bgr_image(image)
        origin_height, origin_width = image_bgr.shape[:2]

        start_pre = time.perf_counter()
        input_tensor, info = self._preprocess(image_bgr)
        end_pre = time.perf_counter()

        start_run = time.perf_counter()
        outputs = self.ort_session_.run(input_tensor)
        end_run = time.perf_counter()

        start_post = time.perf_counter()
        detections = self._post_process(
            outputs,
            info,
            origin_height,
            origin_width,
            confidence_threshold,
            iou_threshold,
            max_number_boxes,
        )
        end_post = time.perf_counter()
        end_total = time.perf_counter()

        timings = {
            "preprocess": (end_pre - start_pre) * 1000.0,
            "ort_run": (end_run - start_run) * 1000.0,
            "postprocess": (end_post - start_post) * 1000.0,
            "total": (end_total - start_total) * 1000.0,
        }
        return detections, timings

    def save_detections(
        self,
        image: ImageInput,
        detections: list[Detection],
        save_image_path: Union[str, os.PathLike],
    ) -> None:
        image_bgr = self._load_bgr_image(image)
        annotated = draw_detections(image_bgr, detections, self.class_names)

        save_path_str = os.fspath(save_image_path)
        parent_dir = os.path.dirname(save_path_str)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        if not cv2.imwrite(save_path_str, annotated):
            raise RuntimeError(f"Failed to save annotated image to: {save_path_str}")


__all__ = [
    "BoundingBox",
    "NormalizedBoundingBox",
    "Detection",
    "Detections",
    "YOLOModel",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_IOU_THRESHOLD",
    "DEFAULT_MAX_NUMBER_BOXES",
]
