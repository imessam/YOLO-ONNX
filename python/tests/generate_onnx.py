import argparse
import json
import os
import sys
import time
import cv2

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
for p in (REPO_ROOT, PYTHON_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.model import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_IOU_THRESHOLD, YOLOModel


def main():
    parser = argparse.ArgumentParser(description="Generate Python YOLO ONNX inference results.")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--device", default="gpu", choices=["cpu", "gpu"])
    parser.add_argument("--threshold", default=DEFAULT_CONFIDENCE_THRESHOLD, type=float)
    parser.add_argument("--iou", default=DEFAULT_IOU_THRESHOLD, type=float)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    model = YOLOModel(args.model, device=args.device)

    assets = sorted(
        f for f in os.listdir(args.input) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    for asset_name in assets:
        img = cv2.imread(os.path.join(args.input, asset_name))
        if img is None:
            continue
        t0 = time.perf_counter()
        dets, _ = model.predict(
            img,
            confidence_threshold=args.threshold,
            iou_threshold=args.iou,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        payload = {
            "asset": asset_name,
            "implementation": "Python ONNX",
            "latency_ms": latency,
            "detections": [
                {
                    "bbox": det.normalized_box.to_list(),
                    "class_id": det.class_id,
                    "score": float(det.conf),
                }
                for det in dets
            ],
        }
        out_path = os.path.join(args.output, f"{os.path.splitext(asset_name)[0]}.json")
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=4)
        if args.verbose:
            print(f"  - {asset_name}: {len(dets)} detections ({latency:.2f} ms)")


if __name__ == "__main__":
    main()
