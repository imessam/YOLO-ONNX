import argparse
import json
import os
import tempfile
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Ultralytics PyTorch reference detections.")
    parser.add_argument("--weights", default="yolo11n", type=str, help="Model name or .pt path")
    parser.add_argument("--assets_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--threshold", default=0.25, type=float)
    parser.add_argument("--iou", default=0.45, type=float)
    parser.add_argument("--end2end", action="store_true", help="Match NMS-free end-to-end ONNX exports")
    parser.add_argument("--onnx", default="", type=str, help="Optional ONNX path to auto-detect end-to-end output shape")
    args = parser.parse_args()

    from ultralytics import YOLO

    use_end2end = args.end2end
    if not use_end2end and args.onnx and os.path.exists(args.onnx):
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
            out_shape = sess.get_outputs()[0].shape
            if len(out_shape) == 3 and out_shape[-1] == 6:
                use_end2end = True
                print(f"Auto-detected end-to-end ONNX output shape {out_shape}; using end2end reference mode.")
        except Exception as e:
            print(f"Warning: could not inspect ONNX output shape ({e}); defaulting to standard NMS mode.")

    os.makedirs(args.output_dir, exist_ok=True)
    weights_arg = args.weights if args.weights.endswith(".pt") else f"{args.weights}.pt"
    torch_device = "0" if args.device == "gpu" else "cpu"

    with tempfile.TemporaryDirectory() as tmpdir:
        cwd = os.getcwd()
        try:
            if not os.path.isabs(weights_arg) and not os.path.exists(weights_arg):
                os.chdir(tmpdir)
            model = YOLO(weights_arg)
        finally:
            os.chdir(cwd)

    assets = sorted(
        f for f in os.listdir(args.assets_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    for asset_name in assets:
        asset_path = os.path.join(args.assets_dir, asset_name)
        t0 = time.perf_counter()
        predict_kwargs = {
            "source": asset_path,
            "conf": args.threshold,
            "iou": args.iou,
            "device": torch_device,
            "verbose": False,
        }
        if use_end2end:
            predict_kwargs["end2end"] = True
        results = model.predict(**predict_kwargs)
        latency = (time.perf_counter() - t0) * 1000.0
        r = results[0]
        orig_h, orig_w = r.orig_shape
        detections = []
        if r.boxes is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            for box, conf, cls_id in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                detections.append(
                    {
                        "bbox": [x1 / orig_w, y1 / orig_h, (x2 - x1) / orig_w, (y2 - y1) / orig_h],
                        "class_id": int(cls_id),
                        "score": float(conf),
                    }
                )
        payload = {
            "asset": asset_name,
            "implementation": "Ultralytics PyTorch",
            "latency_ms": latency,
            "detections": detections,
        }
        out_path = os.path.join(args.output_dir, f"{os.path.splitext(asset_name)[0]}.json")
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=4)
        print(f"  - {asset_name}: {len(detections)} reference detections ({latency:.2f} ms)")


if __name__ == "__main__":
    main()
