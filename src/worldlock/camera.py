from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pyrender
from numpy.typing import ArrayLike


def _look_at_matrix(
    eye: ArrayLike,
    target: ArrayLike = (0.0, 0.0, 0.0),
    up: ArrayLike = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Builds a 4x4 OpenGL/pyrender camera-to-world pose matrix looking from `eye` toward `target`."""
    eye_arr = np.asarray(eye, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)
    up_arr = np.asarray(up, dtype=np.float64)

    forward = eye_arr - target_arr
    norm_f = np.linalg.norm(forward)
    if norm_f < 1e-8:
        raise ValueError("Camera `eye` position and `target` cannot be identical.")
    z_axis = forward / norm_f

    x_axis = np.cross(up_arr, z_axis)
    norm_x = np.linalg.norm(x_axis)
    if norm_x < 1e-8:
        # Fallback up vector when looking straight along +/-Y
        fallback_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_axis = np.cross(fallback_up, z_axis)
        norm_x = np.linalg.norm(x_axis)
    x_axis /= norm_x

    y_axis = np.cross(z_axis, x_axis)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = eye_arr
    return pose


@dataclass
class CameraPath:
    """Represents a sequence of 3D camera poses and lens settings across video frames."""

    poses: List[np.ndarray]
    yfov: float = float(np.pi / 4.2)
    aspect_ratio: float = 1.0
    znear: float = 0.05
    zfar: float = 100.0

    def __post_init__(self) -> None:
        if not self.poses:
            raise ValueError("CameraPath requires at least one 4x4 pose matrix.")

    def __len__(self) -> int:
        return len(self.poses)

    @property
    def num_frames(self) -> int:
        return len(self.poses)

    def get_pose(self, frame_idx: int) -> np.ndarray:
        """Returns the 4x4 camera-to-world pose matrix for `frame_idx`."""
        return self.poses[frame_idx]

    def build_pyrender_camera(self, aspect_ratio: float | None = None) -> pyrender.PerspectiveCamera:
        """Creates a pyrender PerspectiveCamera matching this path's lens parameters."""
        return pyrender.PerspectiveCamera(
            yfov=self.yfov,
            aspectRatio=aspect_ratio if aspect_ratio is not None else self.aspect_ratio,
            znear=self.znear,
            zfar=self.zfar,
        )

    @classmethod
    def static(
        cls,
        position: Sequence[float] = (1.8, 3.8, 4.1),
        target: Sequence[float] = (0.0, 0.0, 0.0),
        num_frames: int = 16,
        fov_radians: float = np.pi / 4.2,
    ) -> "CameraPath":
        """Creates a stationary camera path (ideal for object turntable animations)."""
        if num_frames < 1:
            raise ValueError("`num_frames` must be >= 1.")
        pose = _look_at_matrix(eye=position, target=target)
        poses = [pose.copy() for _ in range(num_frames)]
        return cls(poses=poses, yfov=fov_radians, aspect_ratio=1.0)

    @classmethod
    def orbit(
        cls,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        radius: float = 4.5,
        height: float = 2.8,
        degrees: float = 180.0,
        num_frames: int = 16,
        start_degrees: float = 0.0,
        fov_radians: float = float(np.pi / 4.2),
        aspect_ratio: float = 1.0,
    ) -> "CameraPath":
        """Creates a smooth horizontal circular orbit around `center`."""
        if num_frames < 1:
            raise ValueError("`num_frames` must be >= 1.")
        if radius <= 0.0:
            raise ValueError("`radius` must be positive.")

        target_arr = np.asarray(center, dtype=np.float64)
        poses: List[np.ndarray] = []

        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            angle_rad = np.deg2rad(start_degrees + t * degrees)
            cam_x = target_arr[0] + radius * np.sin(angle_rad)
            cam_y = target_arr[1] + height
            cam_z = target_arr[2] + radius * np.cos(angle_rad)
            poses.append(_look_at_matrix(eye=(cam_x, cam_y, cam_z), target=target_arr))

        return cls(poses=poses, yfov=fov_radians, aspect_ratio=aspect_ratio)

    @classmethod
    def dolly(
        cls,
        start_position: Sequence[float] = (2.2, 3.6, 5.5),
        end_position: Sequence[float] = (1.4, 2.4, 3.2),
        target: Sequence[float] = (0.0, 0.0, 0.0),
        num_frames: int = 16,
        fov_radians: float = float(np.pi / 4.2),
        aspect_ratio: float = 1.0,
    ) -> "CameraPath":
        """Creates a smooth linear push-in or pull-out camera move toward `target`."""
        if num_frames < 1:
            raise ValueError("`num_frames` must be >= 1.")

        start_arr = np.asarray(start_position, dtype=np.float64)
        end_arr = np.asarray(end_position, dtype=np.float64)
        poses: List[np.ndarray] = []

        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            eye = (1.0 - t) * start_arr + t * end_arr
            poses.append(_look_at_matrix(eye=eye, target=target))

        return cls(poses=poses, yfov=fov_radians, aspect_ratio=aspect_ratio)
