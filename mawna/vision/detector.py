"""Edge YOLOv8 ONNX/C++ detector and SafetyZoneCNN patch classifier."""

import ctypes
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

SAFETY_CLASS_MAP = {
    "person": "PEDESTRIAN",
    "bicycle": "VEHICLE",
    "motorcycle": "VEHICLE",
    "car": "VEHICLE",
    "bus": "VEHICLE",
    "train": "VEHICLE",
    "truck": "VEHICLE",
    "stop sign": "TRAFFIC_SIGN",
    "traffic light": "TRAFFIC_SIGN",
}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str
    safety_class: str

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def foot_point(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, self.y2)


class _CDetection(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_int32),
    ]


class CppCoreBridge:
    """Optional ctypes FFI wrapper around compiled cpp_edge/build/.../mawna_core.dll."""

    def __init__(self, dll_path: Path):
        dll_path = Path(dll_path).resolve()
        if not dll_path.exists():
            raise FileNotFoundError(f"C++ DLL not found: {dll_path}")
        # Ensure sibling onnxruntime.dll can be resolved on Windows
        dll_dir = str(dll_path.parent)
        if hasattr(os_add := __import__("os"), "add_dll_directory"):
            os_add.add_dll_directory(dll_dir)
        self.lib = ctypes.CDLL(str(dll_path))

        self.lib.mawna_decode_yolov8_nms.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_CDetection),
            ctypes.c_int32,
        ]
        self.lib.mawna_decode_yolov8_nms.restype = ctypes.c_int32

        self.has_ort = hasattr(self.lib, "mawna_ort_create")
        if self.has_ort:
            self.lib.mawna_ort_create.argtypes = [ctypes.c_char_p, ctypes.c_int32]
            self.lib.mawna_ort_create.restype = ctypes.c_void_p
            self.lib.mawna_ort_destroy.argtypes = [ctypes.c_void_p]
            self.lib.mawna_ort_destroy.restype = None
            self.lib.mawna_ort_infer_yolo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.POINTER(_CDetection),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.mawna_ort_infer_yolo.restype = ctypes.c_int32


def _map_class(cls_id: int) -> Tuple[str, str]:
    name = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"
    return name, SAFETY_CLASS_MAP.get(name, "OBSTACLE")


class EdgeYoloDetector:
    """Runs YOLOv8 ONNX inference via ONNX Runtime Python or C++17 mawna_core.dll."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        threads: int = 4,
        cpp_dll_path: Optional[Path] = None,
        use_cpp_backend: bool = False,
    ):
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.cpp_bridge: Optional[CppCoreBridge] = None
        self.cpp_ort_handle: Optional[int] = None
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = "images"

        if cpp_dll_path and cpp_dll_path.exists():
            try:
                self.cpp_bridge = CppCoreBridge(cpp_dll_path)
            except Exception:
                self.cpp_bridge = None

        if use_cpp_backend and self.cpp_bridge and self.cpp_bridge.has_ort:
            self.cpp_ort_handle = self.cpp_bridge.lib.mawna_ort_create(
                str(self.model_path).encode("utf-8"), threads
            )
            if self.cpp_ort_handle:
                self.backend = "cpp_ort"
                return

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.backend = "onnxruntime_py"

    def __del__(self) -> None:
        if self.cpp_ort_handle and self.cpp_bridge and self.cpp_bridge.has_ort:
            self.cpp_bridge.lib.mawna_ort_destroy(self.cpp_ort_handle)
            self.cpp_ort_handle = None

    def _preprocess(self, bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = bgr.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        px = (self.input_size - nw) // 2
        py = (self.input_size - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb[None, ...]), scale, px, py

    def _decode_python(
        self, raw: np.ndarray, scale: float, pad_x: int, pad_y: int, src_w: int, src_h: int
    ) -> List[Detection]:
        # raw: [1, 4+C, N] -> [N, 4+C]
        pred = raw[0].T
        boxes_xywh = pred[:, :4]
        scores_mat = pred[:, 4:]
        class_ids = np.argmax(scores_mat, axis=1)
        scores = scores_mat[np.arange(len(pred)), class_ids]
        mask = scores > self.conf_thresh
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        inv_scale = 1.0 / scale
        x1 = np.clip((boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2] - pad_x) * inv_scale, 0, src_w)
        y1 = np.clip((boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3] - pad_y) * inv_scale, 0, src_h)
        w = np.clip(boxes_xywh[:, 2] * inv_scale, 0, src_w)
        h = np.clip(boxes_xywh[:, 3] * inv_scale, 0, src_h)

        # Offset boxes by class_id * 4096 for class-aware NMS via OpenCV
        nms_boxes = np.stack([x1 + class_ids * 4096.0, y1, w, h], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return []

        dets: List[Detection] = []
        for idx in np.asarray(indices).reshape(-1):
            cls_id = int(class_ids[idx])
            name, safety = _map_class(cls_id)
            bx1 = float(x1[idx])
            by1 = float(y1[idx])
            bx2 = float(min(src_w, bx1 + w[idx]))
            by2 = float(min(src_h, by1 + h[idx]))
            dets.append(
                Detection(
                    x1=bx1, y1=by1, x2=bx2, y2=by2,
                    score=float(scores[idx]),
                    class_id=cls_id,
                    class_name=name,
                    safety_class=safety,
                )
            )
        return dets

    def detect(self, bgr: np.ndarray) -> Tuple[List[Detection], Dict[str, float]]:
        h, w = bgr.shape[:2]
        if self.backend == "cpp_ort" and self.cpp_ort_handle and self.cpp_bridge:
            bgr_c = np.ascontiguousarray(bgr, dtype=np.uint8)
            max_det = 200
            out_arr = (_CDetection * max_det)()
            t_pre, t_inf, t_post = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            n = self.cpp_bridge.lib.mawna_ort_infer_yolo(
                self.cpp_ort_handle,
                bgr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w, h, self.input_size,
                self.conf_thresh, self.iou_thresh,
                out_arr, max_det,
                ctypes.byref(t_pre), ctypes.byref(t_inf), ctypes.byref(t_post),
            )
            dets: List[Detection] = []
            for i in range(max(0, n)):
                d = out_arr[i]
                name, safety = _map_class(d.class_id)
                dets.append(
                    Detection(d.x1, d.y1, d.x2, d.y2, d.score, d.class_id, name, safety)
                )
            return dets, {
                "preprocess_ms": t_pre.value,
                "infer_ms": t_inf.value,
                "postprocess_ms": t_post.value,
                "total_ms": t_pre.value + t_inf.value + t_post.value,
            }

        assert self.session is not None
        t0 = time.perf_counter()
        tensor, scale, px, py = self._preprocess(bgr)
        t1 = time.perf_counter()
        raw = self.session.run(None, {self.input_name: tensor})[0]
        t2 = time.perf_counter()
        dets = self._decode_python(raw, scale, px, py, w, h)
        t3 = time.perf_counter()
        return dets, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }


class SafetyZoneClassifier:
    """Runs INT8 ONNX SafetyZoneCNN on 64x64 corridor patches."""

    CLASSES = ("free_corridor", "static_obstacle", "pedestrian_hazard", "stop_zone")

    def __init__(self, model_path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def classify_patch(self, bgr_patch: np.ndarray) -> Tuple[str, float]:
        resized = cv2.resize(bgr_patch, (64, 64), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        logits = self.session.run(None, {self.input_name: np.ascontiguousarray(rgb[None, ...])})[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        return self.CLASSES[idx], float(probs[idx])
