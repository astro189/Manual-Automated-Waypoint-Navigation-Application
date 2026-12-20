"""Automated verification suite for MAWNA Phase-3."""

import ctypes
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Get_world_coords import CameraCalibrator, Get_World_Coords, HomographyMapper
from mawna.planner.astar_planner import DynamicAStarPlanner, DynamicObstacle
from mawna.planner.compare_planners import run_planner_comparison
from mawna.planner.dstar_planner import DynamicDStarLitePlanner
from mawna.planner.dynamic_costmap import plan_bev_local_corridor
from mawna.vision.detector import CppCoreBridge, Detection, EdgeYoloDetector
from mawna.vision import tracker_safety
from mawna.vision.tracker_safety import MultiObjectTracker


def test_camera_calibration_and_homography_roundtrip():
    cal = CameraCalibrator()
    assert cal.camera_matrix.shape == (3, 3)
    mapper = HomographyMapper()
    pts = [[1000.0, 800.0], [3120.0, 1845.0]]
    world = mapper.pixels_to_world(pts)
    recovered = mapper.world_to_pixels(world[0])
    assert np.allclose(recovered[0], np.array(pts, dtype=np.float32), atol=1e-2)
    legacy = Get_World_Coords(pts)
    assert legacy.shape == (1, 2, 2)


def test_dynamic_astar_reroutes_around_obstacles():
    map_path = REPO_ROOT / "Photos" / "Final_Map1.png"
    planner = DynamicAStarPlanner.from_file(map_path, weight=1.5)
    assert len(planner.spots) > 100

    goal_id = max(
        range(len(planner.spots)),
        key=lambda idx: planner.spots[idx].centre[0] + planner.spots[idx].centre[1],
    )
    baseline = planner.plan(goal_id=goal_id)
    assert len(baseline.path_ids) > 10

    mid_x, mid_y = baseline.path_pixels[len(baseline.path_pixels) // 2]
    obstacle = DynamicObstacle(
        cx=float(mid_x),
        cy=float(mid_y),
        hard_radius_px=max(planner.w_avg, planner.h_avg) * 1.2,
        safety_radius_px=max(planner.w_avg, planner.h_avg) * 2.5,
    )
    rerouted = planner.plan(goal_id=goal_id, obstacles=[obstacle])
    assert len(rerouted.path_ids) > 10
    assert rerouted.path_ids != baseline.path_ids
    # Ensure blocked cell near obstacle center is not traversed
    for cid in rerouted.path_ids:
        assert not planner.spots[cid].blocked


def test_tracker_persistence_and_privacy_redaction():
    tracker = MultiObjectTracker(iou_thresh=0.3)
    shape = (480, 640, 3)
    det1 = [Detection(250, 220, 310, 380, 0.9, 0, "person", "PEDESTRIAN")]
    det2 = [Detection(255, 222, 315, 382, 0.91, 0, "person", "PEDESTRIAN")]

    tracks1, _ = tracker.update(det1, shape)
    tracks2, risk2 = tracker.update(det2, shape)
    assert len(tracks1) == 1 and len(tracks2) == 1
    assert tracks1[0].track_id == tracks2[0].track_id
    assert risk2 in ("CAUTION_SLOW", "HAZARD_REROUTE")

    # Verify privacy redaction if enabled in tracker_safety
    if hasattr(tracker_safety, "apply_privacy_redaction"):
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 255, shape, dtype=np.uint8)
        redacted = tracker_safety.apply_privacy_redaction(frame, det1)
        face_before = frame[220:270, 250:310]
        face_after = redacted[220:270, 250:310]
        assert not np.array_equal(face_before, face_after)


def test_safety_cnn_and_yolo_onnx_parity():
    cnn_fp32 = REPO_ROOT / "models" / "safety_cnn_fp32.onnx"
    cnn_int8 = REPO_ROOT / "models" / "safety_cnn_int8.onnx"
    if not (cnn_fp32.exists() and cnn_int8.exists()):
        pytest.skip("Optimized ONNX models not generated yet.")

    s_fp32 = ort.InferenceSession(str(cnn_fp32), providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(cnn_int8), providers=["CPUExecutionProvider"])
    x = np.random.RandomState(0).rand(1, 3, 64, 64).astype(np.float32)
    out_fp32 = s_fp32.run(None, {s_fp32.get_inputs()[0].name: x})[0]
    out_int8 = s_int8.run(None, {s_int8.get_inputs()[0].name: x})[0]
    assert out_fp32.shape == (1, 4)
    assert out_int8.shape == (1, 4)
    cos = float(np.dot(out_fp32.ravel(), out_int8.ravel()) / (np.linalg.norm(out_fp32) * np.linalg.norm(out_int8)))
    assert cos > 0.90

    yolo_int8 = REPO_ROOT / "models" / "yolov8n_int8_dynamic.onnx"
    if yolo_int8.exists():
        det = EdgeYoloDetector(yolo_int8)
        dummy_img = np.full((480, 640, 3), 120, dtype=np.uint8)
        dets, timing = det.detect(dummy_img)
        assert isinstance(dets, list)
        assert timing["total_ms"] > 0.0


def test_cpp_dll_ffi_preprocess_and_nms():
    dll_candidates = [
        REPO_ROOT / "cpp_edge" / "build" / "Release" / "mawna_core.dll",
        REPO_ROOT / "cpp_edge" / "build" / "mawna_core.dll",
    ]
    dll_path = next((p for p in dll_candidates if p.exists()), None)
    if dll_path is None:
        pytest.skip("C++ mawna_core.dll not built yet.")

    bridge = CppCoreBridge(dll_path)
    bridge.lib.mawna_letterbox_bgr_to_nchw.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    src = np.full((480, 640, 3), 200, dtype=np.uint8)
    dst = np.zeros((3 * 640 * 640,), dtype=np.float32)
    scale = ctypes.c_float()
    px = ctypes.c_int32()
    py = ctypes.c_int32()
    bridge.lib.mawna_letterbox_bgr_to_nchw(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        640, 480, 640,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(scale), ctypes.byref(px), ctypes.byref(py),
    )
    assert abs(scale.value - 1.0) < 1e-4
    assert py.value == 80
    assert np.isclose(dst[0], 114.0 / 255.0, atol=1e-3)


def test_dstar_priority_queue_and_standalone_grid():
    dstar_dir = str(REPO_ROOT / "D STAR")
    if dstar_dir not in sys.path:
        sys.path.insert(0, dstar_dir)
    from priorityQueue import PriorityQueue
    from D_Star import DStarLiteGrid

    pq = PriorityQueue()
    assert pq.top_key() == [float("inf"), float("inf")]
    pq.insert("a", [5.0, 1.0])
    pq.insert("b", [2.0, 3.0])
    pq.insert("c", [4.0, 0.0])
    assert pq.top() == "b"
    pq.update("b", [6.0, 0.0])
    assert pq.top() == "c"
    pq.remove("c")
    assert pq.top() == "a"

    grid = DStarLiteGrid(rows=10, cols=12, start=(0, 0), goal=(9, 11))
    grid.compute_shortest_path()
    path = grid.extract_path()
    assert path[0] == (0, 0) and path[-1] == (9, 11)

    # Toggle obstacle on path & verify incremental replanning
    mid = path[len(path) // 2]
    assert grid.toggle_obstacle(mid)
    grid.compute_shortest_path()
    new_path = grid.extract_path()
    assert new_path and mid not in new_path

    # Unreachable goal should return empty path cleanly without IndexError
    walled = DStarLiteGrid(
        rows=5,
        cols=5,
        start=(0, 0),
        goal=(4, 4),
        obstacles=[(3, 3), (3, 4), (4, 3)],
    )
    walled.compute_shortest_path()
    assert walled.extract_path() == []


def test_dynamic_dstar_lite_planner_and_bev_corridor():
    map_path = REPO_ROOT / "Photos" / "Final_Map1.png"
    planner = DynamicDStarLitePlanner.from_file(map_path, weight=1.0)
    goal_id = max(
        range(len(planner.spots)),
        key=lambda idx: planner.spots[idx].centre[0] + planner.spots[idx].centre[1],
    )
    baseline = planner.plan(goal_id=goal_id)
    assert len(baseline.path_ids) > 10
    assert baseline.path_ids[0] == planner.start_id
    assert baseline.path_ids[-1] == goal_id

    mid_x, mid_y = baseline.path_pixels[len(baseline.path_pixels) // 2]
    obstacle = DynamicObstacle(
        cx=float(mid_x),
        cy=float(mid_y),
        hard_radius_px=max(planner.w_avg, planner.h_avg) * 1.2,
        safety_radius_px=max(planner.w_avg, planner.h_avg) * 2.5,
    )
    rerouted = planner.plan(goal_id=goal_id, obstacles=[obstacle], incremental=True)
    assert len(rerouted.path_ids) > 10
    assert rerouted.path_ids != baseline.path_ids
    for cid in rerouted.path_ids:
        assert not planner.spots[cid].blocked

    # Verify incremental replanning after advancing start_id uses fewer expansions than cold-start
    mid_start = baseline.path_ids[max(0, len(baseline.path_ids) // 2 - 4)]
    inc_res = planner.plan(goal_id=goal_id, start_id=mid_start, obstacles=[obstacle], incremental=True)
    cold_planner = DynamicDStarLitePlanner.from_file(map_path, weight=1.0)
    cold_res = cold_planner.plan(goal_id=goal_id, start_id=mid_start, obstacles=[obstacle], incremental=False)
    assert inc_res.path_ids == cold_res.path_ids
    assert inc_res.expanded_nodes <= cold_res.expanded_nodes

    # BEV local corridor with D* Lite avoids centered obstacle
    dets = [Detection(270, 300, 370, 440, 0.9, 0, "person", "PEDESTRIAN")]
    pts = plan_bev_local_corridor((480, 640, 3), dets, planner_type="dstar")
    assert len(pts) >= 2


def test_planner_comparative_analysis_improvements(tmp_path):
    summary = run_planner_comparison(out_dir=tmp_path)
    static_m = summary["scenario_a_static_final_map1"]
    synth_m = summary["scenario_c_synthetic_slalom"]

    # MAWNA planners significantly reduce wall-adjacent cells and match/reduce 90-deg turns
    assert static_m["MAWNA A*"]["wall_adjacent_cells"] < static_m["Regular A*"]["wall_adjacent_cells"]
    assert static_m["MAWNA D* Lite"]["wall_adjacent_cells"] < static_m["Regular D* Lite"]["wall_adjacent_cells"]
    assert static_m["MAWNA A*"]["turns_90"] <= static_m["Regular A*"]["turns_90"]
    assert static_m["MAWNA D* Lite"]["turns_90"] <= static_m["Regular D* Lite"]["turns_90"]
    assert synth_m["MAWNA D* Lite"]["wall_adjacent_cells"] < synth_m["Regular D* Lite"]["wall_adjacent_cells"]

    assert (tmp_path / "planner_comparison.md").exists()
    assert (tmp_path / "planner_comparison.json").exists()
    assert (tmp_path / "planner_4way_paths.png").exists()
    assert (tmp_path / "planner_4way_paths_scenario_a.png").exists()
    assert (tmp_path / "planner_4way_paths_scenario_b.png").exists()
    assert (tmp_path / "planner_4way_paths_scenario_c.png").exists()
    assert (tmp_path / "planner_metrics_chart.png").exists()


def test_interactive_planner_studio_state(tmp_path):
    from interactive_planner import PlannerStudioState

    state = PlannerStudioState(
        map_key="Final_Map1",
        view_mode="Compare Split",
        algo_a="Regular A*",
        algo_b="MAWNA D* Lite",
    )
    assert state.snap_a is not None and state.snap_b is not None
    assert state.verdict is not None
    assert state.snap_b.metrics["wall_adjacent_cells"] < state.snap_a.metrics["wall_adjacent_cells"]

    # Inject mid-path hazards & step moving hazard
    state.inject_midpath_hazards()
    assert len(state.obstacles) == 2
    assert state.snap_a.result.replanned_around_hazards
    assert state.snap_b.result.replanned_around_hazards

    state.clear_obstacles()
    assert len(state.obstacles) == 0

    # Switch to Map Builder, edit a wall cell, and export custom PNG
    state.load_map("Map Builder")
    assert state.apply_builder_edit(100, 100, blocked=True)
    exported = state.save_custom_map(out_dir=tmp_path)
    assert exported.exists()

    # Step simulation advances robot & moving hazard
    px, py = state.planner_a.spots[state.start_id].centre
    state.add_obstacle(px + 80, py, moving=True)
    prev_robot = state.robot_cell_id
    state.step_simulation()
    assert state.robot_cell_id != prev_robot or state.robot_cell_id == state.goal_id
