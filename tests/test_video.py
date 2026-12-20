from pathlib import Path
import cv2
from mawna.vision.detector import CppCoreBridge, EdgeYoloDetector
from mawna.vision.tracker_safety import MultiObjectTracker, apply_privacy_redaction, draw_safety_hud
from mawna.planner.dynamic_costmap import plan_bev_local_corridor

dll = Path("cpp_edge/build/mawna_core.dll")
detector = EdgeYoloDetector(Path("models/yolov8n_int8_dynamic.onnx"), cpp_dll_path=dll, use_cpp_backend=True)
bridge = CppCoreBridge(dll) if dll.exists() else None
tracker = MultiObjectTracker()

cap = cv2.VideoCapture("C:\Users\Shirshak\Desktop\MAWNA\videos\First-person-view.mp4")  # or 0 for webcam
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("outputs/custom_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30.0, (w, h))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    dets, timing = detector.detect(frame)
    tracks, risk = tracker.update(dets, frame.shape)
    redacted = apply_privacy_redaction(frame, dets)
    path_pts = plan_bev_local_corridor(frame.shape, dets, cpp_bridge=bridge)
    vis = draw_safety_hud(redacted, tracks, risk, timing["total_ms"], detector.backend, corridor_path_px=path_pts)
    out.write(vis)
    cv2.imshow("MAWNA Edge Vision", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()