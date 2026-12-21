"""Camera calibration, undistortion, and homography world-coordinate mapping."""

from pathlib import Path
import pickle
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION_PATH = REPO_ROOT / "calibration.pkl"
DEFAULT_PIXEL_BOUNDS = np.array(
    [[0, 0], [6240, 0], [6240, 3691], [0, 3691]], dtype=np.float32
)
DEFAULT_WORLD_BOUNDS_CM = np.array(
    [[0, 0], [542, 0], [542, 321], [0, 321]], dtype=np.float32
)


def get_real_world_coordinates(grid_size: float, rows: int, columns: int) -> np.ndarray:
    """Generate planar Z=0 checkerboard world coordinates in centimeters."""
    real_world_points = []
    for row in range(rows):
        for col in range(columns):
            real_world_points.append([col * grid_size, row * grid_size, 0.0])
    return np.array(real_world_points, dtype=np.float32)


class CameraCalibrator:
    """Loads intrinsic camera parameters and undistorts images."""

    def __init__(self, calibration_path: Optional[Path] = None):
        path = Path(calibration_path) if calibration_path else DEFAULT_CALIBRATION_PATH
        with open(path, "rb") as f:
            calibration_data = pickle.load(f)
        self.camera_matrix = np.asarray(calibration_data[0], dtype=np.float64)
        self.distortion_coefficients = np.asarray(calibration_data[1], dtype=np.float64)

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Undistort an image using the calibrated intrinsics."""
        return cv2.undistort(image, self.camera_matrix, self.distortion_coefficients)


class HomographyMapper:
    """Maps 2D image coordinates to planar real-world coordinates (cm) and back."""

    def __init__(
        self,
        pixel_points: np.ndarray = DEFAULT_PIXEL_BOUNDS,
        world_points: np.ndarray = DEFAULT_WORLD_BOUNDS_CM,
    ):
        self.pixel_points = np.asarray(pixel_points, dtype=np.float32)
        self.world_points = np.asarray(world_points, dtype=np.float32)
        self.H_pix_to_world, _ = cv2.findHomography(self.pixel_points, self.world_points)
        self.H_world_to_pix, _ = cv2.findHomography(self.world_points, self.pixel_points)

    def pixels_to_world(self, points: Iterable[Iterable[float]]) -> np.ndarray:
        pts = np.asarray(list(points), dtype=np.float32)
        if pts.size == 0:
            return np.empty((1, 0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(pts.reshape(1, -1, 2), self.H_pix_to_world)

    def world_to_pixels(self, points: Iterable[Iterable[float]]) -> np.ndarray:
        pts = np.asarray(list(points), dtype=np.float32)
        if pts.size == 0:
            return np.empty((1, 0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(pts.reshape(1, -1, 2), self.H_world_to_pix)


_default_mapper: Optional[HomographyMapper] = None


def Get_World_Coords(
    path_in_pixels: Iterable[Iterable[float]],
    image_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Backward-compatible helper converting pixel path points to world coordinates (cm)."""
    global _default_mapper
    if image_shape is not None:
        h, w = image_shape[:2]
        pixel_bounds = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        mapper = HomographyMapper(pixel_points=pixel_bounds)
        return mapper.pixels_to_world(path_in_pixels)
    if _default_mapper is None:
        _default_mapper = HomographyMapper()
    return _default_mapper.pixels_to_world(path_in_pixels)


if __name__ == "__main__":
    sample_path = REPO_ROOT / "Photos" / "Paths" / "path5.png"
    calibrator = CameraCalibrator()
    if sample_path.exists():
        img = cv2.imread(str(sample_path))
        undistorted = calibrator.undistort(img)
        print(f"Undistorted {sample_path.name}: shape={undistorted.shape}")
    print("Sample world transform:", Get_World_Coords([[3120, 1845]]))
