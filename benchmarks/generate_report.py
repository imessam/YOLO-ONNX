#!/usr/bin/env python3
"""
Benchmark Report Generator for YOLO-ONNX

Reads JSON benchmark results and generates a comprehensive markdown report
comparing Python and C++ implementations across different devices.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def get_system_info() -> Dict[str, str]:
    """Collect CPU, RAM, and GPU specifications of the current machine."""
    info: Dict[str, str] = {}

    cpu_model = platform.processor() or "Unknown"
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                cpu_model = result.stdout.strip()
        except Exception:
            pass

    info["cpu_model"] = re.sub(r"\s+", " ", cpu_model)
    info["cpu_cores"] = str(os.cpu_count() or "?")
    info["cpu_threads"] = info["cpu_cores"]

    if sys.platform.startswith("linux"):
        try:
            result = subprocess.run(["nproc", "--all"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                info["cpu_threads"] = result.stdout.strip()
        except Exception:
            pass
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("cpu cores"):
                        info["cpu_cores"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass

    ram_gb = "Unknown"
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = f"{kb / 1024 / 1024:.1f} GB"
                        break
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                ram_gb = f"{int(result.stdout.strip()) / 1024**3:.1f} GB"
        except Exception:
            pass
    info["ram_gb"] = ram_gb

    gpu = "Not detected"
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                gpus = []
                for line in result.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 3:
                        name, vram_mib, driver = parts
                        vram_gb = f"{int(vram_mib) / 1024:.1f} GB"
                        gpus.append(f"{name} ({vram_gb} VRAM, driver {driver})")
                if gpus:
                    gpu = "; ".join(gpus)
        except Exception:
            pass
    elif shutil.which("rocm-smi"):
        try:
            result = subprocess.run(
                ["rocm-smi", "--showproductname"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                gpu = result.stdout.strip().splitlines()[-1].strip()
        except Exception:
            pass
    info["gpu"] = gpu

    return info


def generate_system_section(system_info: Dict[str, str]) -> str:
    lines = [
        "## System Information\n",
        "| Component | Details |",
        "| :--- | :--- |",
        f"| **CPU** | {system_info.get('cpu_model', 'Unknown')} |",
        f"| **CPU Cores / Threads** | {system_info.get('cpu_cores', '?')} cores / {system_info.get('cpu_threads', '?')} threads |",
        f"| **RAM** | {system_info.get('ram_gb', 'Unknown')} |",
        f"| **GPU** | {system_info.get('gpu', 'Not detected')} |",
        "",
    ]
    return "\n".join(lines) + "\n"


def load_benchmark_results(results_dir: str) -> Dict[str, Dict]:
    results = {}
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"Warning: Results directory '{results_dir}' does not exist", file=sys.stderr)
        return results

    for json_file in sorted(results_path.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                results[json_file.stem] = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to read {json_file}: {e}", file=sys.stderr)
    return results


def parse_result_filename(filename: str) -> Optional[Dict[str, str]]:
    parts = filename.split("_")
    if len(parts) < 4:
        return None
    return {
        "impl": parts[0],
        "device": parts[1],
        "test_type": parts[2],
        "model_name": "_".join(parts[3:]),
    }


def extract_models(results: Dict[str, Dict]) -> List[str]:
    models = set()
    for filename in results:
        parsed = parse_result_filename(filename)
        if parsed:
            models.add(parsed["model_name"])
    return sorted(models)


def extract_test_types(results: Dict[str, Dict]) -> List[str]:
    test_types = set()
    for filename in results:
        parsed = parse_result_filename(filename)
        if parsed:
            test_types.add(parsed["test_type"])
    return sorted(test_types)


def format_metric(value: float, is_best: bool, is_fps: bool = False) -> str:
    formatted = f"{value:.2f}"
    if is_best:
        emoji = " 🚀" if is_fps else ""
        return f"**{formatted}**{emoji}"
    return formatted


def generate_test_case_table(test_type: str, model_name: str, results: Dict[str, Dict]) -> str:
    rows = []
    for impl in ["python", "cpp"]:
        for dev in ["cpu", "gpu"]:
            key = f"{impl}_{dev}_{test_type}_{model_name}"
            if key in results:
                result = results[key]
                metrics = result.get("metrics", {})
                rows.append({
                    "impl": result.get("implementation", impl.title()),
                    "device": result.get("device", dev).upper(),
                    "preprocess": metrics.get("preprocessing", {}).get("median", 0.0),
                    "ort_run": metrics.get("ort_run", {}).get("median", 0.0),
                    "postprocess": metrics.get("postprocessing", {}).get("median", 0.0),
                    "total": metrics.get("total_processing", {}).get("median", 0.0),
                    "fps": metrics.get("total_processing", {}).get("fps", 0.0),
                })

    if not rows:
        return ""

    min_pre = min(r["preprocess"] for r in rows)
    min_ort = min(r["ort_run"] for r in rows)
    min_post = min(r["postprocess"] for r in rows)
    min_total = min(r["total"] for r in rows)
    max_fps = max(r["fps"] for r in rows)

    table = f"### {test_type.replace('_', ' ').title()}\n\n"
    table += "| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |\n"
    table += "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n"
    for row in rows:
        table += (
            f"| {row['impl']} | {row['device']} "
            f"| {format_metric(row['preprocess'], row['preprocess'] == min_pre)} "
            f"| {format_metric(row['ort_run'], row['ort_run'] == min_ort)} "
            f"| {format_metric(row['postprocess'], row['postprocess'] == min_post)} "
            f"| {format_metric(row['total'], row['total'] == min_total)} "
            f"| {format_metric(row['fps'], row['fps'] == max_fps, is_fps=True)} |\n"
        )
    table += "\n"
    return table


def generate_summary_section(results: Dict[str, Dict]) -> str:
    python_count = sum(1 for k in results if k.startswith("python_"))
    cpp_count = sum(1 for k in results if k.startswith("cpp_"))
    cpu_count = sum(1 for k in results if "_cpu_" in k)
    gpu_count = sum(1 for k in results if "_gpu_" in k)
    iterations = next(iter(results.values())).get("num_iterations", "N/A")

    return (
        "## Summary\n\n"
        f"- **Total benchmarks:** {len(results)}\n"
        f"- **Python benchmarks:** {python_count}\n"
        f"- **C++ benchmarks:** {cpp_count}\n"
        f"- **CPU benchmarks:** {cpu_count}\n"
        f"- **GPU benchmarks:** {gpu_count}\n\n"
        f"- **Iterations per benchmark:** {iterations}\n\n"
    )


def generate_report(results_dir: str = "results", output_file: str = "results.md") -> None:
    results = load_benchmark_results(results_dir)
    if not results:
        print("No benchmark results found. Cannot generate report.", file=sys.stderr)
        sys.exit(1)

    system_info = get_system_info()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    markdown = "# YOLO-ONNX Benchmark Results\n\n"
    markdown += f"**Generated:** {timestamp}\n\n"
    markdown += generate_system_section(system_info)
    markdown += "---\n\n"
    markdown += generate_summary_section(results)

    models = extract_models(results)
    test_types = extract_test_types(results)
    if not models:
        markdown += "*No models found in results.*\n"
    else:
        for model_name in models:
            markdown += f"## Model: {model_name}\n\n"
            for test_type in test_types:
                table = generate_test_case_table(test_type, model_name, results)
                if table:
                    markdown += table
            if model_name != models[-1]:
                markdown += "---\n\n"

    markdown += "---\n\n"
    markdown += (
        "*Note: Best performance values are **highlighted in bold**. "
        "For timing metrics (ms), lower is better. For FPS, higher is better.*\n"
    )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"✓ Report generated successfully: {output_file}")
    print(f"  - Total results processed: {len(results)}")
    print(f"  - Models: {len(models)}")
    print(f"  - Test cases: {len(test_types)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate YOLO-ONNX benchmark report from JSON results")
    parser.add_argument("--results-dir", default="results", help="Directory containing JSON result files")
    parser.add_argument("--output", default="results.md", help="Output markdown file")
    args = parser.parse_args()
    generate_report(args.results_dir, args.output)


if __name__ == "__main__":
    main()
