"""Unified CLI pipeline for MAWNA Phase-3: Edge Optimization, Vision-Nav, and C++17 Benchmarks."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
BENCH_DIR = OUTPUTS_DIR / "benchmarks"
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR / ".ultralytics"))

from mawna.edge_models.benchmark_models import (
    benchmark_safety_cnn,
    benchmark_yolov8,
    write_benchmark_report,
)
from mawna.edge_models.model_optimizer import run_all_optimizations
from mawna.planner.compare_planners import run_planner_comparison
from mawna.planner.dynamic_costmap import (
    plan_bev_local_corridor,
    run_map_dynamic_reroute_demo,
)
from mawna.vision.detector import (
    CppCoreBridge,
    EdgeYoloDetector,
    SafetyZoneClassifier,
)
from mawna.vision.tracker_safety import (
    MultiObjectTracker,
    # apply_privacy_redaction,
    draw_safety_hud,
)


def _find_cpp_artifacts() -> Dict[str, Optional[Path]]:
    candidates_dll = [
        REPO_ROOT / "cpp_edge" / "build" / "Release" / "mawna_core.dll",
        REPO_ROOT / "cpp_edge" / "build" / "mawna_core.dll",
    ]
    candidates_exe = [
        REPO_ROOT / "cpp_edge" / "build" / "Release" / "mawna_edge_bench.exe",
        REPO_ROOT / "cpp_edge" / "build" / "mawna_edge_bench.exe",
    ]
    dll = next((p for p in candidates_dll if p.exists()), None)
    exe = next((p for p in candidates_exe if p.exists()), None)
    return {"dll": dll, "exe": exe}


def run_optimize() -> Dict[str, object]:
    print("\n=== [1/3] Running Model Optimization & INT8 Quantization ===")
    opt_info = run_all_optimizations(MODELS_DIR)
    cnn_rows = benchmark_safety_cnn(MODELS_DIR)
    yolo_rows = benchmark_yolov8(MODELS_DIR)
    report_path = write_benchmark_report(cnn_rows, yolo_rows, BENCH_DIR)
    print(f"Optimization complete. Benchmark report: {report_path}")
    return {"optimization": opt_info, "report": str(report_path)}


def _play_video(video_path: Path, window_name: str = "MAWNA Edge Vision - Playback", dim=(640, 480)) -> None:
    """Play a saved video file in an OpenCV window (press q/ESC to close, SPACE to pause)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video for playback: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay_ms = max(1, int(round(1000.0 / fps)))
    # cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    paused = False
    try:
        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                print(f"Size:{frame.shape[-2:]}")
                frame  = cv2.resize(frame, (640, 480))
                cv2.imshow(window_name, frame)
            key = cv2.waitKey(30 if paused else delay_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("p")):
                paused = not paused
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _resolve_video_source(video_arg: Optional[str]) -> Tuple[object, str, bool]:
    """Return (cv2_source, output_stem, is_custom)."""
    if not video_arg:
        default_vid = REPO_ROOT / "Readme_files" / "MAWNA Demo.mp4"
        return str(default_vid), "mawna_demo", False
    if video_arg.isdigit():
        idx = int(video_arg)
        return idx, f"camera_{idx}", True
    p = Path(video_arg)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Custom video not found: {p}")
    return str(p), p.stem, True


def run_vision_nav(
    max_frames: int = 400,
    stride: int = 4,
    use_cpp_backend: bool = True,
    video_arg: Optional[str] = None,
    output_video_arg: Optional[str] = None,
    show: bool = False,
    play_output: bool = False,
    skip_map: Optional[bool] = None,
    planner_type: str = "astar",
) -> Dict[str, object]:
    print(f"\n=== [2/3] Running Edge Vision + Safety Tracking + Dynamic Planner ({planner_type.upper()}) ===")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    cv_source, stem, is_custom = _resolve_video_source(video_arg)
    should_skip_map = is_custom if skip_map is None else skip_map

    map_summary: Optional[Dict[str, object]] = None
    if not should_skip_map:
        # 1. Top-down map dynamic obstacle re-routing showcase
        map_out_name = (
            "dynamic_reroute_comparison.png"
            if planner_type == "astar"
            else f"dynamic_reroute_{planner_type}.png"
        )
        map_summary = run_map_dynamic_reroute_demo(
            map_path=REPO_ROOT / "Photos" / "Final_Map1.png",
            out_image_path=OUTPUTS_DIR / map_out_name,
            planner_type=planner_type,
        )
        print(
            f"Map Dynamic Re-Route ({planner_type}): baseline={map_summary['baseline_path_len']} cells ({map_summary['baseline_ms']}ms) "
            f"-> rerouted={map_summary['rerouted_path_len']} cells ({map_summary['rerouted_ms']}ms)"
        )

    # 2. Video stream vision + tracking + privacy + BEV A* pipeline
    cpp = _find_cpp_artifacts()
    yolo_int8 = MODELS_DIR / "yolov8n_int8_dynamic.onnx"
    if not yolo_int8.exists():
        yolo_int8 = MODELS_DIR / "yolov8n_fp32.onnx"
    cnn_int8 = MODELS_DIR / "safety_cnn_int8.onnx"

    detector = EdgeYoloDetector(
        model_path=yolo_int8,
        conf_thresh=0.25,
        iou_thresh=0.45,
        cpp_dll_path=cpp["dll"],
        use_cpp_backend=use_cpp_backend,
    )
    zone_clf = SafetyZoneClassifier(cnn_int8) if cnn_int8.exists() else None
    cpp_bridge = CppCoreBridge(cpp["dll"]) if cpp["dll"] else None
    tracker = MultiObjectTracker()

    out_video_path = Path(output_video_arg) if output_video_arg else (OUTPUTS_DIR / f"{stem}_annotated.mp4")
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    keyframe_path = OUTPUTS_DIR / f"{stem}_keyframe.png"
    telemetry_path = OUTPUTS_DIR / (
        "telemetry_events.jsonl" if not is_custom else f"{stem}_telemetry.jsonl"
    )

    cap = cv2.VideoCapture(cv_source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {cv_source}")

    fps = (cap.get(cv2.CAP_PROP_FPS) or 24.0) / max(1, stride)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    window_name = f"MAWNA Edge Vision [{stem}]"
    if show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    best_score = -1.0
    best_frame: Optional[np.ndarray] = None
    processed = 0
    raw_idx = 0
    total_infer_ms = 0.0
    paused = False

    try:
        with open(telemetry_path, "w", encoding="utf-8") as tel_f:
            while cap.isOpened() and (max_frames <= 0 or processed < max_frames):
                if show and paused:
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord(" "), ord("p")):
                        paused = False
                    continue

                ret, frame = cap.read()
                if not ret:
                    break
                if raw_idx % max(1, stride) != 0:
                    raw_idx += 1
                    continue
                raw_idx += 1

                dets, timing = detector.detect(frame)
                tracks, frame_risk = tracker.update(dets, frame.shape)
                # redacted = apply_privacy_redaction(frame, dets)

                # Classify forward corridor center patch with SafetyZoneCNN INT8
                zone_label = "n/a"
                if zone_clf is not None:
                    cy1, cy2 = int(0.58 * height), int(0.88 * height)
                    cx1, cx2 = int(0.38 * width), int(0.62 * width)
                    zone_cls, zone_prob = zone_clf.classify_patch(frame[cy1:cy2, cx1:cx2])
                    zone_label = f"{zone_cls} ({zone_prob:.2f})"

                corridor_pts = plan_bev_local_corridor(
                    frame.shape, dets, cols=16, rows=8, cpp_bridge=cpp_bridge, planner_type=planner_type
                )

                annotated = draw_safety_hud(
                    frame,
                    tracks=tracks,
                    frame_risk=frame_risk,
                    infer_ms=timing["total_ms"],
                    backend_label=detector.backend,
                    corridor_path_px=corridor_pts,
                    zone_summary=zone_label,
                )
                writer.write(annotated)

                if show:
                    annotated = cv2.resize(annotated, (1280, 720))
                    cv2.imshow("mawna", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord(" "), ord("p")):
                        paused = True

                scene_contrast = float(np.std(frame))
                frame_score = len(tracks) * 50.0 + (20.0 if frame_risk != "NOMINAL" else 0.0) + min(scene_contrast, 60.0)
                if frame_score > best_score:
                    best_score = frame_score
                    best_frame = annotated.copy()

                total_infer_ms += timing["total_ms"]
                event = {
                    "frame_idx": processed,
                    "backend": detector.backend,
                    "infer_ms": round(timing["infer_ms"], 2),
                    "total_ms": round(timing["total_ms"], 2),
                    "risk_state": frame_risk,
                    "zone_class": zone_label,
                    "num_tracks": len(tracks),
                    "tracks": [
                        {
                            "id": t.track_id,
                            "cls": t.class_name,
                            "conf": round(t.score, 3),
                            "risk": t.risk_level,
                        }
                        for t in tracks
                    ],
                    "astar_waypoints": len(corridor_pts),
                }
                tel_f.write(json.dumps(event) + "\n")
                processed += 1
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    if best_frame is not None:
        cv2.imwrite(str(keyframe_path), best_frame)

    if not should_skip_map:
        # 3. Also run on IMG20231216015212.jpg (hardware robot photo)
        bot_photo = REPO_ROOT / "Readme_files" / "IMG20231216015212.jpg"
        bot_out = OUTPUTS_DIR / "robot_vision_annotated.png"
        if bot_photo.exists():
            b_img = cv2.imread(str(bot_photo))
            if b_img is not None:
                b_img_resized = cv2.resize(b_img, (960, 720))
                b_dets, b_time = detector.detect(b_img_resized)
                b_tracks, b_risk = MultiObjectTracker().update(b_dets, b_img_resized.shape)
                # b_red = apply_privacy_redaction(b_img_resized, b_dets)
                b_path = plan_bev_local_corridor(
                    b_img_resized.shape, b_dets, cpp_bridge=cpp_bridge, planner_type=planner_type
                )
                b_vis = draw_safety_hud(
                    b_red, b_tracks, b_risk, b_time["total_ms"], detector.backend, corridor_path_px=b_path
                )
                cv2.imwrite(str(bot_out), b_vis)

    mean_ms = total_infer_ms / max(1, processed)
    fps_out = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    print(
        f"Processed {processed} video frames via {detector.backend} | "
        f"Mean frame pipeline latency: {mean_ms:.2f}ms ({fps_out:.1f} FPS) | Saved: {out_video_path}"
    )

    if play_output and out_video_path.exists():
        _play_video(out_video_path, window_name=f"MAWNA Playback [{stem}]")

    return {
        "map_demo": map_summary,
        "video_frames": processed,
        "backend": detector.backend,
        "mean_frame_ms": round(mean_ms, 2),
        "annotated_video": str(out_video_path),
        "keyframe": str(keyframe_path),
        "telemetry": str(telemetry_path),
    }


def run_cpp_bench() -> Dict[str, object]:
    print("\n=== [3/3] Running C++17 + ONNX Runtime Benchmark Engine ===")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    cpp = _find_cpp_artifacts()
    exe = cpp["exe"]
    if exe is None:
        raise FileNotFoundError(
            "C++ benchmark binary not built. Run CMake configure & build in cpp_edge/ first."
        )

    sample_img = cv2.imread(str(REPO_ROOT / "Readme_files" / "IMG20231216015212.jpg"))
    if sample_img is None:
        sample_img = np.full((480, 640, 3), 128, dtype=np.uint8)
    else:
        sample_img = cv2.resize(sample_img, (640, 480))

    raw_bin = BENCH_DIR / "sample_frame.bin"
    raw_bin.write_bytes(np.ascontiguousarray(sample_img, dtype=np.uint8).tobytes())

    cpp_json = BENCH_DIR / "cpp_bench.json"
    model_path = MODELS_DIR / "yolov8n_int8_dynamic.onnx"
    if not model_path.exists():
        model_path = MODELS_DIR / "yolov8n_fp32.onnx"

    cmd = [
        str(exe),
        "--model", str(model_path),
        "--input-bin", str(raw_bin),
        "--width", "640",
        "--height", "480",
        "--warmup", "3",
        "--runs", "15",
        "--threads", "4",
        "--out-json", str(cpp_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout.strip())

    cpp_data = json.loads(cpp_json.read_text(encoding="utf-8"))
    cnn_rows = benchmark_safety_cnn(MODELS_DIR)
    yolo_rows = benchmark_yolov8(MODELS_DIR, cpp_bench_json=cpp_json)
    md_path = write_benchmark_report(
        cnn_rows, yolo_rows, BENCH_DIR, cpp_astar_ms=cpp_data.get("astar_mean_ms")
    )
    print(f"Updated unified benchmark report: {md_path}")
    return cpp_data


def run_compare_planners() -> Dict[str, object]:
    print("\n=== [4/4] Running 4-Way Planner Comparative Analysis (Regular vs. MAWNA) ===")
    summary = run_planner_comparison(out_dir=BENCH_DIR)
    for scen_key, label in [
        ("scenario_a_static_final_map1", "Static Final_Map1"),
        ("scenario_b_dynamic_midpath_replan", "Dynamic Mid-Path Replan"),
        ("scenario_c_synthetic_slalom", "Synthetic Slalom Grid"),
    ]:
        print(f"--- {label} ---")
        for name, m in summary[scen_key].items():
            print(
                f"  {name:16s} | cells={m['path_len_cells']:2d} | turns90={m['turns_90']:2d} "
                f"| wall={m['wall_adjacent_cells']:2d} | exp={m['expanded_nodes']:4d} | {m['latency_ms']:.2f}ms"
            )
    print(f"Saved planner comparison report & charts in: {BENCH_DIR}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MAWNA Phase-3 Edge Vision & Planning Pipeline")
    parser.add_argument(
        "--mode",
        choices=["optimize", "vision-nav", "video", "show", "cpp-bench", "compare-planners", "all"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a custom video file or camera index (e.g. videos/First-person-view.mp4 or 0).",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default=None,
        help="Optional output path for the annotated video.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live annotated frames in an OpenCV window (q/ESC to quit, SPACE/p to pause).",
    )
    parser.add_argument(
        "--play-output",
        action="store_true",
        help="Play the saved annotated video in an OpenCV window after processing.",
    )
    parser.add_argument(
        "--skip-map",
        action="store_true",
        help="Skip top-down map re-routing & hardware photo steps during vision-nav.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Max video frames to process (0 = entire video; defaults to 400 for demo, 0 for --video).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Frame stride (defaults to 4 for demo video, 1 for custom --video).",
    )
    parser.add_argument(
        "--planner",
        choices=["astar", "dstar"],
        default="astar",
        help="Path planning algorithm: turn-penalized Dynamic Weighted A* ('astar') or D* Lite ('dstar').",
    )
    parser.add_argument("--no-cpp", action="store_true", help="Force Python ONNX Runtime backend.")
    args = parser.parse_args()

    if args.mode == "show":
        target, _, _ = _resolve_video_source(args.video)
        _play_video(Path(str(target)))
        return

    max_frames = args.max_frames if args.max_frames is not None else (0 if args.video else 400)
    stride = args.stride if args.stride is not None else (1 if args.video else 4)

    if args.mode in ("optimize", "all"):
        run_optimize()
    if args.mode in ("vision-nav", "video", "all"):
        run_vision_nav(
            max_frames=max_frames,
            stride=stride,
            use_cpp_backend=not args.no_cpp,
            video_arg=args.video,
            output_video_arg=args.output_video,
            show=args.show,
            play_output=args.play_output,
            skip_map=True if args.skip_map else None,
            planner_type=args.planner,
        )
    if args.mode in ("cpp-bench", "all"):
        run_cpp_bench()
    if args.mode in ("compare-planners", "all"):
        run_compare_planners()


if __name__ == "__main__":
    main()
