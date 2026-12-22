import argparse
import logging
import os
import sys

PYTHON_DIR = os.path.abspath(os.path.dirname(__file__))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from modules.model import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_NUMBER_BOXES,
    YOLOModel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run image inference with a YOLO ONNX model.")
    parser.add_argument("--model", required=True, type=str, help="Path to the ONNX model file")
    parser.add_argument("--image", required=True, type=str, help="Path or URL to input image")
    parser.add_argument("--labels", default=None, type=str, help="Path to class names file")
    parser.add_argument("--output", default="output/output.jpg", type=str, help="Output image path")
    parser.add_argument("--threshold", default=DEFAULT_CONFIDENCE_THRESHOLD, type=float)
    parser.add_argument("--iou", default=DEFAULT_IOU_THRESHOLD, type=float)
    parser.add_argument("--max_number_boxes", default=DEFAULT_MAX_NUMBER_BOXES, type=int)
    parser.add_argument("--format", default="auto", choices=["auto", "nms", "end2end"])
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--provider", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    parser.add_argument("--trt-cache", default=None, type=str)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[YOLO][%(levelname)s] %(message)s")
    args = parse_args()
    model = YOLOModel(
        args.model,
        device=args.device,
        provider=args.provider,
        trt_cache_path=args.trt_cache,
        labels_path=args.labels,
        output_format=args.format,
    )
    detections, timings = model.predict(
        args.image,
        confidence_threshold=args.threshold,
        iou_threshold=args.iou,
        max_number_boxes=args.max_number_boxes,
    )
    proc = timings["preprocess"] + timings["ort_run"] + timings["postprocess"]
    print(f"Detections found: {len(detections)}")
    print(
        f"Pre: {timings['preprocess']:.2f} ms | ORT: {timings['ort_run']:.2f} ms | "
        f"Post: {timings['postprocess']:.2f} ms | Total: {proc:.2f} ms"
    )
    model.save_detections(args.image, detections, args.output)
    print(f"Saved annotated image to: {args.output}")


if __name__ == "__main__":
    main()
