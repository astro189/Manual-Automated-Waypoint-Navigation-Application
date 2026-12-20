"""End-to-end PyTorch pruning, ONNX export, and INT8 quantization pipeline for MAWNA."""

import os
from pathlib import Path
import shutil
from typing import Dict, List, Optional

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from mawna.edge_models.safety_cnn import (
    SafetyZoneCNN,
    generate_domain_patch_dataset,
    prune_safety_cnn,
    train_safety_cnn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_MODELS_DIR / ".ultralytics"))


def letterbox_bgr(img: np.ndarray, size: int = 640) -> np.ndarray:
    """Letterbox BGR uint8 image to RGB float32 NCHW [1, 3, size, size] in [0, 1]."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    px = (size - nw) // 2
    py = (size - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb[None, ...])


class ArrayCalibrationReader(CalibrationDataReader):
    """ONNX Runtime CalibrationDataReader backed by pre-normalized numpy tensors."""

    def __init__(self, input_name: str, samples: List[np.ndarray]):
        self.input_name = input_name
        self.samples = iter(samples)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        batch = next(self.samples, None)
        if batch is None:
            return None
        return {self.input_name: batch}


def collect_calibration_frames(repo_root: Path = REPO_ROOT, max_frames: int = 16) -> List[np.ndarray]:
    """Collect real BGR calibration frames from MAWNA Demo.mp4 and Photos/."""
    frames: List[np.ndarray] = []
    video_path = repo_root / "Readme_files" / "MAWNA Demo.mp4"
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, total // max(1, max_frames // 2))
        idx = 0
        while cap.isOpened() and len(frames) < max_frames // 2:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(frame)
            idx += 1
        cap.release()

    for img_path in sorted((repo_root / "Photos").glob("*.*")):
        if img_path.suffix.lower() in {".png", ".jpg", ".jpeg"} and len(frames) < max_frames:
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)

    if not frames:
        frames.append(np.full((480, 640, 3), 128, dtype=np.uint8))
    return frames


def _export_torch_to_onnx(model: torch.nn.Module, dummy: torch.Tensor, out_path: Path) -> None:
    model.eval()
    kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0"],
    )
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **kwargs)


def optimize_safety_cnn(models_dir: Path = DEFAULT_MODELS_DIR, map_path: Optional[Path] = None) -> Dict[str, object]:
    """Train, prune, export to ONNX, and statically quantize SafetyZoneCNN to INT8."""
    models_dir.mkdir(parents=True, exist_ok=True)
    map_file = map_path or (REPO_ROOT / "Photos" / "Final_Map1.png")

    model, train_info = train_safety_cnn(map_file, epochs=8)
    pruned_model, sparsity_pct = prune_safety_cnn(model, amount=0.35, map_path=map_file, finetune_epochs=8)

    fp32_pt = models_dir / "safety_cnn_fp32.pt"
    pruned_pt = models_dir / "safety_cnn_pruned.pt"
    torch.save(model.state_dict(), fp32_pt)
    torch.save(pruned_model.state_dict(), pruned_pt)

    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    fp32_onnx = models_dir / "safety_cnn_fp32.onnx"
    pruned_onnx = models_dir / "safety_cnn_pruned.onnx"
    prep_onnx = models_dir / "_safety_cnn_prep.onnx"
    int8_onnx = models_dir / "safety_cnn_int8.onnx"

    _export_torch_to_onnx(model, dummy, fp32_onnx)
    _export_torch_to_onnx(pruned_model, dummy, pruned_onnx)

    quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=False)
    X_calib, _ = generate_domain_patch_dataset(map_file, samples_per_class=16, seed=7)
    calib_samples = [X_calib[i : i + 1] for i in range(min(32, len(X_calib)))]
    onnx_model = onnx.load(str(prep_onnx))
    in_name = onnx_model.graph.input[0].name

    quantize_static(
        model_input=str(prep_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=ArrayCalibrationReader(in_name, calib_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    if prep_onnx.exists():
        prep_onnx.unlink()

    return {
        "train_val_accuracy": train_info["val_accuracy"],
        "num_params": int(train_info["num_params"]),
        "sparsity_pct": sparsity_pct,
        "fp32_onnx": str(fp32_onnx),
        "pruned_onnx": str(pruned_onnx),
        "int8_onnx": str(int8_onnx),
    }


def optimize_yolov8(models_dir: Path = DEFAULT_MODELS_DIR) -> Dict[str, str]:
    """Export YOLOv8n to FP32 ONNX, Dynamic INT8 ONNX, and Static QDQ INT8 ONNX."""
    from ultralytics import YOLO

    models_dir.mkdir(parents=True, exist_ok=True)
    pt_path = models_dir / "yolov8n.pt"
    if not pt_path.exists():
        # Download into current/models dir cleanly
        yolo_tmp = YOLO("yolov8n.pt")
        local_dl = Path("yolov8n.pt")
        if local_dl.exists():
            shutil.move(str(local_dl), str(pt_path))
        yolo = YOLO(str(pt_path)) if pt_path.exists() else yolo_tmp
    else:
        yolo = YOLO(str(pt_path))

    fp32_onnx = models_dir / "yolov8n_fp32.onnx"
    if not fp32_onnx.exists():
        exported = Path(yolo.export(format="onnx", imgsz=640, opset=17, simplify=False))
        if exported.resolve() != fp32_onnx.resolve():
            shutil.move(str(exported), str(fp32_onnx))

    prep_onnx = models_dir / "_yolov8n_prep.onnx"
    quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=True)

    int8_dyn_onnx = models_dir / "yolov8n_int8_dynamic.onnx"
    quantize_dynamic(
        model_input=str(prep_onnx),
        model_output=str(int8_dyn_onnx),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul"],
    )

    int8_static_onnx = models_dir / "yolov8n_int8_static.onnx"
    frames = collect_calibration_frames(REPO_ROOT, max_frames=12)
    calib_tensors = [letterbox_bgr(f, 640) for f in frames]
    onnx_model = onnx.load(str(prep_onnx))
    in_name = onnx_model.graph.input[0].name

    # Exclude final YOLOv8 detection-head decode nodes to preserve coordinate precision
    exclude_nodes = [
        n.name
        for n in onnx_model.graph.node
        if any(tag in n.name for tag in ("/model.22/dfl", "/model.22/Sigmoid", "/model.22/Concat_5", "/model.22/Sub", "/model.22/Add", "/model.22/Div"))
    ]

    quantize_static(
        model_input=str(prep_onnx),
        model_output=str(int8_static_onnx),
        calibration_data_reader=ArrayCalibrationReader(in_name, calib_tensors),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul"],
        nodes_to_exclude=exclude_nodes,
    )
    if prep_onnx.exists():
        prep_onnx.unlink()

    return {
        "pt_path": str(pt_path),
        "fp32_onnx": str(fp32_onnx),
        "int8_dynamic_onnx": str(int8_dyn_onnx),
        "int8_static_onnx": str(int8_static_onnx),
    }


def run_all_optimizations(models_dir: Path = DEFAULT_MODELS_DIR) -> Dict[str, object]:
    """Run both SafetyZoneCNN and YOLOv8n optimization pipelines."""
    cnn_info = optimize_safety_cnn(models_dir=models_dir)
    yolo_info = optimize_yolov8(models_dir=models_dir)
    return {"safety_cnn": cnn_info, "yolov8n": yolo_info}
