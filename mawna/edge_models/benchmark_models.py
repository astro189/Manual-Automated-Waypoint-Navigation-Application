"""Benchmark suite comparing PyTorch FP32, Pruned, ONNX FP32, INT8, and C++17 ORT."""

import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
import torch

from mawna.edge_models.model_optimizer import REPO_ROOT, letterbox_bgr
from mawna.edge_models.safety_cnn import (
    SafetyZoneCNN,
    generate_domain_patch_dataset,
)

DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_BENCH_DIR = REPO_ROOT / "outputs" / "benchmarks"
os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_MODELS_DIR / ".ultralytics"))


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 3) if path.exists() else 0.0


def _time_callable(fn: Callable[[], Any], warmup: int = 5, runs: int = 20) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    latencies: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "min_ms": round(float(arr.min()), 3),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _make_ort_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


def benchmark_safety_cnn(models_dir: Path = DEFAULT_MODELS_DIR, runs: int = 60) -> List[Dict[str, Any]]:
    """Benchmark SafetyZoneCNN variants across PyTorch and ONNX Runtime."""
    map_path = REPO_ROOT / "Photos" / "Final_Map1.png"
    X_val, y_val = generate_domain_patch_dataset(map_path, samples_per_class=40, seed=99)
    sample_batch = X_val[:1]
    sample_tensor = torch.from_numpy(sample_batch)
    val_tensor = torch.from_numpy(X_val)

    results: List[Dict[str, Any]] = []

    # 1. PyTorch FP32
    fp32_pt_path = models_dir / "safety_cnn_fp32.pt"
    pt_model = SafetyZoneCNN(4).eval()
    pt_model.load_state_dict(torch.load(fp32_pt_path, map_location="cpu"))
    with torch.no_grad():
        fp32_logits = pt_model(val_tensor).numpy()
        fp32_acc = float((fp32_logits.argmax(axis=1) == y_val).mean())
        t_pt = _time_callable(lambda: pt_model(sample_tensor), warmup=10, runs=runs)
    results.append({
        "model": "SafetyZoneCNN",
        "variant": "PyTorch FP32",
        "size_mb": _file_size_mb(fp32_pt_path),
        "val_accuracy_pct": round(fp32_acc * 100.0, 2),
        "cosine_vs_fp32": 1.0,
        **t_pt,
    })

    # 2. PyTorch Pruned FP32
    pruned_pt_path = models_dir / "safety_cnn_pruned.pt"
    pruned_model = SafetyZoneCNN(4).eval()
    pruned_model.load_state_dict(torch.load(pruned_pt_path, map_location="cpu"))
    with torch.no_grad():
        pr_logits = pruned_model(val_tensor).numpy()
        pr_acc = float((pr_logits.argmax(axis=1) == y_val).mean())
        t_pr = _time_callable(lambda: pruned_model(sample_tensor), warmup=10, runs=runs)
    results.append({
        "model": "SafetyZoneCNN",
        "variant": "PyTorch Pruned (35% sparsity)",
        "size_mb": _file_size_mb(pruned_pt_path),
        "val_accuracy_pct": round(pr_acc * 100.0, 2),
        "cosine_vs_fp32": round(_cosine_sim(fp32_logits, pr_logits), 5),
        **t_pr,
    })

    # 3. ORT FP32 / Pruned / Static INT8
    for label, fname in [
        ("ONNX Runtime FP32", "safety_cnn_fp32.onnx"),
        ("ONNX Runtime Pruned", "safety_cnn_pruned.onnx"),
        ("ONNX Runtime INT8 (QDQ)", "safety_cnn_int8.onnx"),
    ]:
        fpath = models_dir / fname
        if not fpath.exists():
            continue
        sess = _make_ort_session(fpath)
        in_name = sess.get_inputs()[0].name
        logits = np.concatenate([sess.run(None, {in_name: X_val[i : i + 1]})[0] for i in range(len(X_val))], axis=0)
        acc = float((logits.argmax(axis=1) == y_val).mean())
        timing = _time_callable(lambda: sess.run(None, {in_name: sample_batch}), warmup=10, runs=runs)
        results.append({
            "model": "SafetyZoneCNN",
            "variant": label,
            "size_mb": _file_size_mb(fpath),
            "val_accuracy_pct": round(acc * 100.0, 2),
            "cosine_vs_fp32": round(_cosine_sim(fp32_logits, logits), 5),
            **timing,
        })
    return results


def benchmark_yolov8(
    models_dir: Path = DEFAULT_MODELS_DIR,
    runs: int = 15,
    cpp_bench_json: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Benchmark YOLOv8n variants across PyTorch, ONNX FP32, INT8 Dynamic/Static, and C++17 ORT."""
    from ultralytics import YOLO

    sample_img_path = REPO_ROOT / "Readme_files" / "IMG20231216015212.jpg"
    img = cv2.imread(str(sample_img_path))
    if img is None:
        img = np.full((480, 640, 3), 128, dtype=np.uint8)
    input_tensor = letterbox_bgr(img, 640)

    results: List[Dict[str, Any]] = []

    pt_path = models_dir / "yolov8n.pt"
    if pt_path.exists():
        yolo = YOLO(str(pt_path))
        t_pt = _time_callable(lambda: yolo.predict(img, imgsz=640, verbose=False), warmup=2, runs=max(5, runs // 2))
        results.append({
            "model": "YOLOv8n",
            "variant": "PyTorch FP32 (Ultralytics)",
            "size_mb": _file_size_mb(pt_path),
            "cosine_vs_fp32": 1.0,
            **t_pt,
        })

    fp32_onnx = models_dir / "yolov8n_fp32.onnx"
    fp32_out: Optional[np.ndarray] = None
    if fp32_onnx.exists():
        sess_fp32 = _make_ort_session(fp32_onnx)
        in_name = sess_fp32.get_inputs()[0].name
        fp32_out = sess_fp32.run(None, {in_name: input_tensor})[0]
        t_ort = _time_callable(lambda: sess_fp32.run(None, {in_name: input_tensor}), warmup=3, runs=runs)
        results.append({
            "model": "YOLOv8n",
            "variant": "ONNX Runtime FP32",
            "size_mb": _file_size_mb(fp32_onnx),
            "cosine_vs_fp32": 1.0,
            **t_ort,
        })

    for label, fname in [
        ("ONNX Runtime INT8 (Dynamic)", "yolov8n_int8_dynamic.onnx"),
        ("ONNX Runtime INT8 (Static QDQ)", "yolov8n_int8_static.onnx"),
    ]:
        fpath = models_dir / fname
        if not fpath.exists():
            continue
        sess = _make_ort_session(fpath)
        in_name = sess.get_inputs()[0].name
        out = sess.run(None, {in_name: input_tensor})[0]
        cos = _cosine_sim(fp32_out, out) if fp32_out is not None else 0.0
        timing = _time_callable(lambda: sess.run(None, {in_name: input_tensor}), warmup=3, runs=runs)
        results.append({
            "model": "YOLOv8n",
            "variant": label,
            "size_mb": _file_size_mb(fpath),
            "cosine_vs_fp32": round(cos, 5),
            **timing,
        })

    if cpp_bench_json and cpp_bench_json.exists():
        cpp_data = json.loads(cpp_bench_json.read_text(encoding="utf-8"))
        if cpp_data.get("ort_executed"):
            results.append({
                "model": "YOLOv8n",
                "variant": "C++17 ORT INT8 (mawna_edge_bench)",
                "size_mb": _file_size_mb(models_dir / "yolov8n_int8_dynamic.onnx"),
                "cosine_vs_fp32": None,
                "min_ms": round(float(cpp_data["ort_min_ms"]), 3),
                "mean_ms": round(float(cpp_data["ort_mean_ms"]), 3),
                "p50_ms": round(float(cpp_data["ort_p50_ms"]), 3),
                "p95_ms": round(float(cpp_data["ort_p95_ms"]), 3),
                "max_ms": None,
                "fps": round(float(cpp_data["ort_fps"]), 2),
            })
    return results


def write_benchmark_report(
    cnn_rows: List[Dict[str, Any]],
    yolo_rows: List[Dict[str, Any]],
    out_dir: Path = DEFAULT_BENCH_DIR,
    cpp_astar_ms: Optional[float] = None,
) -> Path:
    """Save JSON and Markdown benchmark reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "safety_cnn": cnn_rows,
        "yolov8n": yolo_rows,
        "cpp_astar_mean_ms": cpp_astar_ms,
    }
    (out_dir / "model_benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# MAWNA Edge AI Model Optimization & Inference Benchmarks",
        "",
        "Measured locally on CPU across PyTorch FP32, Pruned FP32, ONNX Runtime FP32, INT8 Quantized, and C++17 ONNX Runtime.",
        "",
        "## 1. YOLOv8n Object Detection (640x640)",
        "",
        "| Variant | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Cosine vs FP32 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in yolo_rows:
        cos = f"{r['cosine_vs_fp32']:.5f}" if isinstance(r.get("cosine_vs_fp32"), float) else "—"
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.2f} | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.2f} | {cos} |"
        )

    lines.extend([
        "",
        "## 2. SafetyZoneCNN Patch Classifier (64x64, 4 Safety Classes)",
        "",
        "| Variant | Size (MB) | Val Acc (%) | Mean (ms) | P95 (ms) | FPS | Cosine vs FP32 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in cnn_rows:
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.3f} | {r['val_accuracy_pct']:.2f}% | {r['mean_ms']:.3f} | {r['p95_ms']:.3f} | {r['fps']:.1f} | {r['cosine_vs_fp32']:.5f} |"
        )

    if cpp_astar_ms is not None:
        lines.extend([
            "",
            "## 3. C++17 Turn-Penalized Dynamic A* Planner (800-node Grid)",
            "",
            f"- Mean planning latency: **{cpp_astar_ms:.4f} ms**",
        ])

    md_path = out_dir / "model_benchmarks.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
