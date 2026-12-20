# MAWNA Configuration & CLI Reference

This document lists all command-line flags, C++ engine options, environment variables, and planner/vision settings available in MAWNA.

---

## 1. Python Pipeline CLI (`run_pipeline.py`)

Run with:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py [OPTIONS]
```

| Flag | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `--mode` | `optimize`, `vision-nav`, `video`, `show`, `cpp-bench`, `compare-planners`, `all` | `all` | Pipeline stage to execute. `video` runs the vision/tracking/planner pipeline on a video source; `show` plays back a video file directly; `compare-planners` runs the 4-way Regular vs. MAWNA planner benchmark. |
| `--planner` | `astar`, `dstar` | `astar` | Path planning algorithm: Turn-Penalized Dynamic Weighted A\* (`astar`) or State-Augmented Incremental D\* Lite (`dstar`). |
| `--video` | `str` (path or camera index) | `None` | Custom video file path (e.g., `videos/First-person-view.mp4`) or webcam index (`0`). Defaults to `Readme_files/MAWNA Demo.mp4` when omitted. |
| `--output-video` | `str` (path) | `None` | Output path for annotated video. Defaults to `outputs/mawna_demo_annotated.mp4` (demo) or `outputs/<stem>_annotated.mp4` (custom video). |
| `--show` | flag | `False` | Display live annotated frames in a resizable OpenCV window (`q`/`ESC` to quit early, `SPACE`/`p` to pause/resume). |
| `--play-output` | flag | `False` | Play back the saved annotated video in an OpenCV window after processing completes. |
| `--skip-map` | flag | `False` (`True` when `--video` is set) | Skip the top-down map re-routing demo (`Final_Map1.png`) and hardware photo annotation (`IMG20231216015212.jpg`). |
| `--max-frames` | `int` | `400` (demo) / `0` (`--video`) | Maximum number of video frames to process. `0` processes the entire video. |
| `--stride` | `int` | `4` (demo) / `1` (`--video`) | Process every N-th frame from the input video. |
| `--no-cpp` | flag | `False` | Force the Python ONNX Runtime backend instead of the compiled C++17 `mawna_core.dll` ORT backend. |

---

## 2. C++17 Benchmark Binary (`cpp_edge/build/mawna_edge_bench.exe`)

Run with:
```powershell
.\cpp_edge\build\mawna_edge_bench.exe [OPTIONS]
```

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--model` | `str` | `""` | Path to ONNX model (e.g., `models/yolov8n_int8_dynamic.onnx`). If omitted, only the C++17 A\* benchmark runs. |
| `--input-bin` | `str` | `""` | Optional raw BGR `uint8` frame file for C++ inference (uses a synthetic `128`-filled buffer if omitted). |
| `--width` | `int` | `640` | Input raw frame width in pixels. |
| `--height` | `int` | `480` | Input raw frame height in pixels. |
| `--warmup` | `int` | `3` | Number of un-timed warmup inference iterations. |
| `--runs` | `int` | `15` | Number of timed inference iterations for min/mean/p50/p95/FPS stats. |
| `--threads` | `int` | `4` | ONNX Runtime intra-op CPU thread count (`SetIntraOpNumThreads`). |
| `--out-json` | `str` | `""` | Optional output path to write JSON benchmark metrics. |

### CMake Build Options (`cpp_edge/CMakeLists.txt`)
| Option | Default | Description |
| --- | --- | --- |
| `ENABLE_ONNXRUNTIME` | `ON` | Links `third_party/onnxruntime` to enable `OnnxYoloEngine` and C-ABI ORT functions in `mawna_core.dll`. |
| `ORT_ROOT` | `${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime` | Path to the ONNX Runtime C++ SDK (`include/` and `lib/`). |
| `CMAKE_BUILD_TYPE` | — | Set to `Release` for `-O3` / `/O2` optimizations. |

---

## 3. Environment Variables

| Variable | Default in Code | Description |
| --- | --- | --- |
| `YOLO_CONFIG_DIR` | `<repo>/models/.ultralytics` | Overrides Ultralytics settings directory so `ultralytics` stays self-contained within the workspace. |

---

## 4. Core Module Parameters (Python API)

### Planners (`mawna/planner/`)
- **`DynamicAStarPlanner(map_image, weight=1.5, min_cell_area=50.0)`**:
  - `weight`: Dynamic weighted A\* inflation factor (`1.5`).
  - `min_cell_area`: Minimum contour area in pixels to register a traversable grid cell.
  - `path_turn_cost(current_dir, neighbor_dir, step_cost=116.0)`: `0` straight, `500` for 90° turn, `1000` for 180° reversal, plus `116.0` base step cost; wall/corner `edge_score` adds `1000.0` (boundary) / `500.0` (adjacent).
- **`DynamicDStarLitePlanner(map_image, weight=1.0, min_cell_area=50.0)`**:
  - Uses state-augmented `(cell_id, heading_dir)` nodes and an admissible cell-scaled Manhattan heuristic (`110.0 * weight` per cell) for exact incremental replanning (`incremental=True`).
- **`DStarLiteGrid` (`D STAR/D_Star.py`)**:
  - `turn_weight=1.2`: Scales 45° (`0.25x`), 90° (`1.0x`), 135° (`1.6x`), and 180° (`2.4x`) turn penalties.
  - `collision_weight=1.5`: Scales obstacle/wall proximity penalty across 8-connected neighbors.

### Vision & Safety (`mawna/vision/`)
- **`EdgeYoloDetector(model_path, input_size=640, conf_thresh=0.25, iou_thresh=0.45, threads=4, cpp_dll_path=None, use_cpp_backend=False)`**:
  - Automatically falls back to Python `onnxruntime` if `mawna_core.dll` is unavailable or `use_cpp_backend=False`.
- **`MultiObjectTracker(iou_thresh=0.28, max_missed=6)`**:
  - `iou_thresh`: Minimum predicted-box IoU to associate detections across frames.
  - `max_missed`: Frames before an unmatched track is dropped.
  - Risk levels: `SAFE`, `CAUTION` (`CAUTION_SLOW` / `CAUTION_STOP_SIGN`), `HAZARD` (`HAZARD_REROUTE`).

---

## 5. Generated Output Artifacts (`outputs/`)

| File | Produced By | Description |
| --- | --- | --- |
| `outputs/benchmarks/model_benchmarks.md` & `.json` | `--mode optimize` / `cpp-bench` | FP32, Pruned, ONNX, INT8, and C++17 ORT latency, size, and cosine similarity metrics. |
| `outputs/benchmarks/planner_comparison.md`, `.json`, `planner_4way_paths_scenario_{a,b,c}.png`, `planner_metrics_chart.png` | `--mode compare-planners` | 4-way quantitative & visual comparison across Scenarios A, B, and C between Regular A\*/D\* Lite and MAWNA A\*/D\* Lite. |
| `outputs/dynamic_reroute_comparison.png` | `--mode vision-nav --planner astar` | Top-down static vs. vision-aware A\* re-routing figure. |
| `outputs/dynamic_reroute_dstar.png` | `--mode vision-nav --planner dstar` | Top-down static vs. vision-aware D\* Lite re-routing figure. |
| `outputs/<stem>_annotated.mp4` | `--mode vision-nav` / `video` | Annotated video with bounding boxes, track IDs, privacy blur, BEV path, and telemetry HUD. |
| `outputs/<stem>_keyframe.png` | `--mode vision-nav` / `video` | Highest-activity annotated frame snapshot. |
| `outputs/telemetry_events.jsonl` / `<stem>_telemetry.jsonl` | `--mode vision-nav` / `video` | Per-frame JSONL log of detections, risk state, zone class, inference latency, and waypoints. |

---

## 6. Interactive Path Planner Studio (`interactive_planner.py`)

Run with:
```powershell
.\.venv\Scripts\python.exe interactive_planner.py [OPTIONS]
```

| Flag | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `--map` | `Final_Map1`, `Slalom Grid`, `Map Builder`, or PNG path | `Final_Map1` | Initial map preset or custom black/white grid PNG. |
| `--mode` | `Single`, `Compare Split`, `Compare Overlay` | `Compare Split` | Initial viewport mode (`Compare Split` shows Algo A & B side-by-side; `Compare Overlay` overlays both paths). |
| `--algo-a` | `Regular A*`, `MAWNA A*`, `Regular D* Lite`, `MAWNA D* Lite` | `Regular A*` | Initial Algorithm A (cyan). |
| `--algo-b` | `Regular A*`, `MAWNA A*`, `Regular D* Lite`, `MAWNA D* Lite` | `MAWNA D* Lite` | Initial Algorithm B (amber) in Compare Mode. |

**Interactive Shortcuts**: `1`–`5` select tools (`Hazard`, `Moving`, `Start`, `Goal`, `Erase`), `6`/`7` (`Wall`/`Carve` in `Map Builder`), `Space` play/pause robot & moving hazards, `N` step once, `H` toggle safety-field overlay, `C` clear hazards, `S` save screenshot, `Q`/`Esc` quit.
