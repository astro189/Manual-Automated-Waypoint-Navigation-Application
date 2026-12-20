# MAWNA Edge AI Model Optimization & Inference Benchmarks

Measured locally on CPU across PyTorch FP32, Pruned FP32, ONNX Runtime FP32, INT8 Quantized, and C++17 ONNX Runtime.

## 1. YOLOv8n Object Detection (640x640)

| Variant | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Cosine vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (Ultralytics) | 6.25 | 32.41 | 32.63 | 33.90 | 30.86 | 1.00000 |
| ONNX Runtime FP32 | 12.23 | 38.87 | 38.60 | 41.07 | 25.73 | 1.00000 |
| ONNX Runtime INT8 (Dynamic) | 3.33 | 42.65 | 42.75 | 45.39 | 23.44 | 0.99936 |
| ONNX Runtime INT8 (Static QDQ) | 3.36 | 38.95 | 38.68 | 40.62 | 25.67 | 0.99884 |
| C++17 ORT INT8 (mawna_edge_bench) | 3.33 | 49.12 | 47.73 | 60.73 | 20.36 | — |

## 2. SafetyZoneCNN Patch Classifier (64x64, 4 Safety Classes)

| Variant | Size (MB) | Val Acc (%) | Mean (ms) | P95 (ms) | FPS | Cosine vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 0.059 | 100.00% | 0.773 | 1.103 | 1293.5 | 1.00000 |
| PyTorch Pruned (35% sparsity) | 0.059 | 100.00% | 0.829 | 1.022 | 1206.1 | 0.98815 |
| ONNX Runtime FP32 | 0.047 | 100.00% | 0.059 | 0.064 | 17012.6 | 1.00000 |
| ONNX Runtime Pruned | 0.047 | 100.00% | 0.058 | 0.060 | 17208.2 | 0.98815 |
| ONNX Runtime INT8 (QDQ) | 0.026 | 100.00% | 0.074 | 0.080 | 13520.2 | 0.99984 |

## 3. C++17 Turn-Penalized Dynamic A* Planner (800-node Grid)

- Mean planning latency: **0.0313 ms**
