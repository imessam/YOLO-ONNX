# Accuracy Validation Report

| Asset | Implementation | Torch (ms) | ONNX (ms) | Speedup | Avg IOU | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| drone_street | Python ONNX | 1823.59 | 36.95 | 49.4x | 0.9605 | ✅ PASS |
| | C++ ONNX | 1823.59 | 68.12 | 26.8x | 0.9605 | ✅ PASS |
| | | | | | | |