from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pyrender
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.scene import WorldScene


@dataclass
class ConditioningSequence:
    """Container holding aligned per-frame conditioning maps extracted from a 3D scene."""

    depth_maps: List[Image.Image]
    canny_maps: List[Image.Image]
    rgb_maps: List[Image.Image]

    def __len__(self) -> int:
        return len(self.depth_maps)

    def save(self, output_dir: str | Path = "scene_frames") -> dict[str, List[Path]]:
        """Saves depth, canny, and rgb conditioning frames to disk for inspection or caching."""
        base = Path(output_dir)
        rgb_dir = base / "rgb"
        depth_dir = base / "depth"
        canny_dir = base / "canny"

        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        canny_dir.mkdir(parents=True, exist_ok=True)

        saved: dict[str, List[Path]] = {"rgb": [], "depth": [], "canny": []}
        for idx, (rgb_img, depth_img, canny_img) in enumerate(zip(self.rgb_maps, self.depth_maps, self.canny_maps)):
            rgb_path = rgb_dir / f"frame_{idx:03d}.png"
            depth_path = depth_dir / f"frame_{idx:03d}.png"
            canny_path = canny_dir / f"frame_{idx:03d}.png"

            rgb_img.save(rgb_path)
            depth_img.save(depth_path)
            canny_img.save(canny_path)

            saved["rgb"].append(rgb_path)
            saved["depth"].append(depth_path)
            saved["canny"].append(canny_path)

        return saved


class ConditioningExtractor:
    """Renders offscreen Depth, Multi-Channel ID Canny, and Natural RGB maps from WorldScene."""

    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        min_depth: float = 4.5,
        max_depth: float = 9.0,
        depth_gamma: float = 1.8,
        canny_thresholds: Tuple[int, int] = (10, 30),
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Viewport width and height must be positive integers.")
        if max_depth <= min_depth:
            raise ValueError("max_depth must be strictly greater than min_depth.")

        self.width = width
        self.height = height
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.depth_gamma = depth_gamma
        self.canny_thresholds = canny_thresholds

    def extract(
        self,
        scene: WorldScene,
        camera_path: CameraPath,
        save_dir: Optional[str | Path] = None,
    ) -> ConditioningSequence:
        """Steps through `camera_path` and `scene` animations to render all conditioning maps."""
        num_frames = len(camera_path)
        if num_frames == 0:
            raise ValueError("CameraPath must contain at least one frame pose.")

        renderer = pyrender.OffscreenRenderer(
            viewport_width=self.width,
            viewport_height=self.height,
        )
        aspect_ratio = self.width / float(self.height)
        py_camera = camera_path.build_pyrender_camera(aspect_ratio=aspect_ratio)
        cam_node = scene.pyrender_scene.add(py_camera, pose=camera_path.poses[0])

        depth_maps: List[Image.Image] = []
        canny_maps: List[Image.Image] = []
        rgb_maps: List[Image.Image] = []

        try:
            for frame_idx in range(num_frames):
                scene.step_animations(frame_idx)
                scene.pyrender_scene.set_pose(cam_node, pose=camera_path.poses[frame_idx])

                # Pass 1: Natural base RGB + float32 depth buffer
                scene.set_render_pass("natural")
                color_natural, depth_buffer = renderer.render(scene.pyrender_scene)
                rgb_maps.append(Image.fromarray(color_natural).convert("RGB"))
                depth_maps.append(self._normalize_depth(depth_buffer))

                # Pass 2: Flat-lit Color-ID segmentation pass for multi-channel Canny edges
                scene.set_render_pass("id")
                color_id, _ = renderer.render(scene.pyrender_scene)
                canny_maps.append(self._extract_multichannel_canny(color_id))
        finally:
            scene.pyrender_scene.remove_node(cam_node)
            renderer.delete()
            scene.set_render_pass("natural")

        sequence = ConditioningSequence(
            depth_maps=depth_maps,
            canny_maps=canny_maps,
            rgb_maps=rgb_maps,
        )
        if save_dir is not None:
            sequence.save(save_dir)

        return sequence

    def _normalize_depth(self, depth: np.ndarray) -> Image.Image:
        """Normalizes float32 depth buffer into a gamma-expanded 8-bit RGB depth map."""
        valid_mask = depth > 0
        depth_norm = np.zeros_like(depth, dtype=np.float32)

        if np.any(valid_mask):
            clipped = np.clip(depth[valid_mask], self.min_depth, self.max_depth)
            linear = 1.0 - (clipped - self.min_depth) / (self.max_depth - self.min_depth)
            depth_norm[valid_mask] = 255.0 * (linear**self.depth_gamma)

        return Image.fromarray(depth_norm.astype(np.uint8)).convert("RGB")

    def _extract_multichannel_canny(self, color_id: np.ndarray) -> Image.Image:
        """Runs Canny edge detection independently across R, G, and B channels."""
        low, high = self.canny_thresholds
        edge_r = cv2.Canny(color_id[:, :, 0], threshold1=low, threshold2=high)
        edge_g = cv2.Canny(color_id[:, :, 1], threshold1=low, threshold2=high)
        edge_b = cv2.Canny(color_id[:, :, 2], threshold1=low, threshold2=high)
        edges = np.maximum(np.maximum(edge_r, edge_g), edge_b)
        return Image.fromarray(edges).convert("RGB")
