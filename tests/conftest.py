from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.conditioning import ConditioningSequence
from worldlock.scene import WorldScene


@pytest.fixture
def empty_scene() -> WorldScene:
    """Provides a fresh WorldScene with default ambient lighting."""
    return WorldScene()


@pytest.fixture
def crate_scene() -> WorldScene:
    """Provides a WorldScene populated with the reference slatted crate animated over 4 frames."""
    scene = WorldScene()
    scene.add_directional_light()
    crate = scene.add_slatted_crate("hero_crate")
    crate.animate_rotation(axis="y", degrees=180.0, num_frames=4)
    return scene


@pytest.fixture
def static_camera() -> CameraPath:
    """Provides a 4-frame stationary 3/4 camera looking at the world origin."""
    return CameraPath.static(
        position=(1.8, 3.8, 4.1),
        target=(0.0, 0.0, 0.0),
        num_frames=4,
    )


@pytest.fixture
def dummy_conditioning() -> ConditioningSequence:
    """Provides a lightweight 4-frame ConditioningSequence of 64x64 PIL images."""
    depth_maps = [Image.new("RGB", (64, 64), color=(180, 180, 180)) for _ in range(4)]
    canny_maps = [Image.new("RGB", (64, 64), color=(0, 0, 0)) for _ in range(4)]
    rgb_maps = [Image.new("RGB", (64, 64), color=(140, 110, 80)) for _ in range(4)]
    return ConditioningSequence(
        depth_maps=depth_maps,
        canny_maps=canny_maps,
        rgb_maps=rgb_maps,
    )


@pytest.fixture
def mock_offscreen_renderer() -> MagicMock:
    """Mocks pyrender.OffscreenRenderer with a split-color RGB buffer and mid-range depth map."""
    fake_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    fake_rgb[:, :32] = [240, 50, 20]
    fake_rgb[:, 32:] = [45, 135, 215]
    fake_depth = np.full((64, 64), 5.5, dtype=np.float32)

    renderer = MagicMock()
    renderer.render.return_value = (fake_rgb, fake_depth)
    return renderer


@pytest.fixture
def mock_animatediff_pipe(dummy_conditioning: ConditioningSequence) -> MagicMock:
    """Mocks AnimateDiffControlNetPipeline for fast offline renderer and integration tests."""
    pipe = MagicMock()
    pipe.scheduler.config = {}
    pipe.return_value = SimpleNamespace(frames=[dummy_conditioning.rgb_maps])
    return pipe
