import argparse
import os
import shutil
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a fresh Ultralytics YOLO model to ONNX.")
    parser.add_argument("--model", default="yolo11n", type=str, help="Model name or .pt path (e.g. yolo11n, yolov8n)")
    parser.add_argument("--imgsz", default=640, type=int, help="Export input image size")
    parser.add_argument("--opset", default=17, type=int, help="ONNX opset version")
    parser.add_argument("--output", default="models/onnx", type=str, help="Output directory for .onnx file")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch/spatial axes")
    parser.add_argument("--half", action="store_true", help="Export FP16 model")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX graph")
    parser.add_argument("--end2end", action="store_true", help="Export NMS-free end-to-end graph (when supported)")
    args = parser.parse_args()

    from ultralytics import YOLO

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    model_name = args.model
    weights_arg = model_name if model_name.endswith(".pt") else f"{model_name}.pt"

    with tempfile.TemporaryDirectory() as tmpdir:
        cwd = os.getcwd()
        try:
            if not os.path.isabs(weights_arg) and not os.path.exists(weights_arg):
                os.chdir(tmpdir)
            model = YOLO(weights_arg)
            export_kwargs = {
                "format": "onnx",
                "imgsz": args.imgsz,
                "opset": args.opset,
                "dynamic": args.dynamic,
                "simplify": args.simplify,
            }
            if args.half:
                export_kwargs["half"] = True
            if args.end2end:
                export_kwargs["end2end"] = True
            exported_path = os.path.abspath(str(model.export(**export_kwargs)))
        finally:
            os.chdir(cwd)

        stem = os.path.splitext(os.path.basename(weights_arg))[0]
        dest_name = f"{stem}_fp16.onnx" if args.half else f"{stem}.onnx"
        dest_path = os.path.join(output_dir, dest_name)
        shutil.copy2(exported_path, dest_path)

    print(f"Exported fresh ONNX model to: {dest_path}")


if __name__ == "__main__":
    main()
