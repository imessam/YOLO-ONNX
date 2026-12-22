# Accuracy Validation Report

| Asset | Implementation | Torch (ms) | ONNX (ms) | Speedup | Avg IOU | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| drone_street | Python ONNX | 8433.16 | 70.73 | 119.2x | 0.9679 | ✅ PASS |
| | C++ ONNX | 8433.16 | 90.97 | 92.7x | 0.9679 | ✅ PASS |
| | | | | | | |