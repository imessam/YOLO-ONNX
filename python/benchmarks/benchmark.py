import argparse
import json
import os
import sys
import time
import cv2
import numpy as np

base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, os.path.join(base_path, "python"))

from modules.model import YOLOModel


def main():
    parser = argparse.ArgumentParser(description="Python Benchmark for YOLO ONNX")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--iterations", default=100, type=int)
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--output", default="benchmark_python.json", type=str)
    args = parser.parse_args()

    model = YOLOModel(args.model, device=args.device)
    if os.path.isdir(args.input):
        images = [
            cv2.imread(os.path.join(args.input, f))
            for f in sorted(os.listdir(args.input))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        images = [img for img in images if img is not None]
    else:
        img = cv2.imread(args.input)
        images = [img] if img is not None else []
    if not images:
        raise SystemExit(f"No valid images found at {args.input}")

    for i in range(args.warmup):
        model.predict(images[i % len(images)])

    pre, ort_t, post, total = [], [], [], []
    for i in range(args.iterations):
        _, t = model.predict(images[i % len(images)])
        pre.append(t["preprocess"])
        ort_t.append(t["ort_run"])
        post.append(t["postprocess"])
        total.append(t["preprocess"] + t["ort_run"] + t["postprocess"])

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    tot_stats = stats(total)
    tot_stats["fps"] = float(1000.0 / tot_stats["median"]) if tot_stats["median"] > 0 else 0.0
    results = {
        "implementation": "Python",
        "device": args.device,
        "num_iterations": args.iterations,
        "data_source": args.input,
        "metrics": {
            "preprocessing": stats(pre),
            "ort_run": stats(ort_t),
            "postprocessing": stats(post),
            "total_processing": tot_stats,
        },
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
