from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.conditioning import ConditioningExtractor, ConditioningSequence
from worldlock.scene import WorldScene


class TestConditioningExtractor:
    def test_extract_generates_maps_and_saves_to_disk(
        self,
        crate_scene: WorldScene,
        static_camera: CameraPath,
        mock_offscreen_renderer: MagicMock,
        tmp_path: Path,
    ):
        with patch(
            "worldlock.conditioning.pyrender.OffscreenRenderer",
            return_value=mock_offscreen_renderer,
        ):
            extractor = ConditioningExtractor(
                width=64,
                height=64,
                min_depth=3.0,
                max_depth=10.0,
            )
            seq = extractor.extract(crate_scene, static_camera, save_dir=tmp_path)

        assert isinstance(seq, ConditioningSequence)
        assert len(seq) == 4
        assert len(seq.depth_maps) == 4
        assert len(seq.canny_maps) == 4
        assert len(seq.rgb_maps) == 4

        for d_img, c_img, r_img in zip(seq.depth_maps, seq.canny_maps, seq.rgb_maps):
            assert isinstance(d_img, Image.Image) and d_img.size == (64, 64) and d_img.mode == "RGB"
            assert isinstance(c_img, Image.Image) and c_img.size == (64, 64) and c_img.mode == "RGB"
            assert isinstance(r_img, Image.Image) and r_img.size == (64, 64) and r_img.mode == "RGB"
            # Verify vertical color-ID seam at x=32 triggers Canny white pixels
            assert np.array(c_img).max() == 255

        # Verify all 3 conditioning folders were written to disk
        assert (tmp_path / "depth" / "frame_000.png").exists()
        assert (tmp_path / "canny" / "frame_003.png").exists()
        assert (tmp_path / "rgb" / "frame_000.png").exists()
        mock_offscreen_renderer.delete.assert_called_once()

    def test_depth_normalization_clamps_near_far_and_background(
        self,
        empty_scene: WorldScene,
    ):
        cam = CameraPath.static(num_frames=1)
        fake_rgb = np.zeros((32, 32, 3), dtype=np.uint8)

        # Depth buffer with background (0.0), near-clamped (1.0), and far-clamped (20.0)
        fake_depth = np.zeros((32, 32), dtype=np.float32)
        fake_depth[:10, :] = 1.0  # Closer than min_depth=3.0 -> clamps to 255
        fake_depth[10:20, :] = 20.0  # Farther than max_depth=10.0 -> clamps to 0

        mock_renderer = MagicMock()
        mock_renderer.render.return_value = (fake_rgb, fake_depth)

        with patch("worldlock.conditioning.pyrender.OffscreenRenderer", return_value=mock_renderer):
            extractor = ConditioningExtractor(width=32, height=32, min_depth=3.0, max_depth=10.0)
            seq = extractor.extract(empty_scene, cam)

        depth_arr = np.array(seq.depth_maps[0])
        assert np.all(depth_arr[:10, :] == 255)
        assert np.all(depth_arr[10:20, :] == 0)
        assert np.all(depth_arr[20:, :] == 0)
        mock_renderer.delete.assert_called_once()

    def test_multichannel_canny_detects_isoluminant_color_boundaries(
        self,
        empty_scene: WorldScene,
    ):
        cam = CameraPath.static(num_frames=1)
        fake_depth = np.full((32, 32), 5.0, dtype=np.float32)

        # Two isoluminant colors (~same grayscale brightness) that only differ in R vs G channels
        fake_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        fake_rgb[:, :16] = [180, 90, 100]
        fake_rgb[:, 16:] = [70, 146, 100]

        mock_renderer = MagicMock()
        mock_renderer.render.return_value = (fake_rgb, fake_depth)

        with patch("worldlock.conditioning.pyrender.OffscreenRenderer", return_value=mock_renderer):
            extractor = ConditioningExtractor(width=32, height=32)
            seq = extractor.extract(empty_scene, cam)

        canny_arr = np.array(seq.canny_maps[0])
        assert canny_arr[:, 15:18].max() == 255
