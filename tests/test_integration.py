from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from worldlock import (
    CameraPath,
    ConditioningExtractor,
    RenderedVideo,
    WorldRenderer,
    WorldScene,
)


class TestWorldlockIntegration:
    def test_end_to_end_turntable_pipeline_saves_mp4(
        self,
        mock_offscreen_renderer: MagicMock,
        mock_animatediff_pipe: MagicMock,
        tmp_path: Path,
    ):
        """Verifies full public API workflow from 3D scene setup to saved .mp4 video."""
        # 1. Build persistent 3D world with animated hero crate
        scene = WorldScene()
        scene.add_directional_light()
        scene.add_ground_grid(half_extent=2)

        crate = scene.add_slatted_crate("hero_crate")
        crate.animate_rotation(axis="y", degrees=180.0, num_frames=4)

        # 2. Configure stationary 3/4 camera
        camera = CameraPath.static(
            position=(1.8, 3.8, 4.1),
            target=(0.0, 0.0, 0.0),
            num_frames=4,
        )

        # 3. Extract conditioning maps to a temporary directory
        frames_dir = tmp_path / "scene_frames"
        with patch(
            "worldlock.conditioning.pyrender.OffscreenRenderer",
            return_value=mock_offscreen_renderer,
        ):
            extractor = ConditioningExtractor(width=64, height=64)
            conditioning = extractor.extract(scene, camera, save_dir=frames_dir)

        assert len(conditioning) == 4
        assert (frames_dir / "depth" / "frame_000.png").exists()
        assert (frames_dir / "canny" / "frame_003.png").exists()

        # 4. Render video and export .mp4
        output_mp4 = tmp_path / "worldlock_demo.mp4"
        with (
            patch("worldlock.renderer.MotionAdapter.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.ControlNetModel.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.AutoencoderKL.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.DDIMScheduler.from_config", return_value=MagicMock()),
            patch(
                "worldlock.renderer.AnimateDiffControlNetPipeline.from_pretrained",
                return_value=mock_animatediff_pipe,
            ),
        ):
            renderer = WorldRenderer(low_vram=True)
            video = renderer.render_from_conditioning(
                conditioning=conditioning,
                prompt="RAW photo, oak wooden slatted crate on granite tiles, 8k uhd",
                num_inference_steps=2,
            )
            saved_path = video.save(output_mp4, fps=16)

        assert isinstance(video, RenderedVideo)
        assert saved_path == output_mp4
        assert output_mp4.exists() and output_mp4.stat().st_size > 0

    def test_end_to_end_camera_orbit_pipeline(
        self,
        mock_offscreen_renderer: MagicMock,
        mock_animatediff_pipe: MagicMock,
        tmp_path: Path,
    ):
        """Verifies orbiting camera trajectory wired directly through WorldRenderer.render()."""
        scene = WorldScene()
        scene.add_directional_light()
        scene.add_slatted_crate("static_crate")

        camera = CameraPath.orbit(
            center=(0.0, 0.0, 0.0),
            radius=4.5,
            height=2.8,
            degrees=180.0,
            num_frames=4,
        )

        output_gif = tmp_path / "orbit_demo.gif"
        with (
            patch(
                "worldlock.conditioning.pyrender.OffscreenRenderer",
                return_value=mock_offscreen_renderer,
            ),
            patch("worldlock.renderer.MotionAdapter.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.ControlNetModel.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.AutoencoderKL.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.DDIMScheduler.from_config", return_value=MagicMock()),
            patch(
                "worldlock.renderer.AnimateDiffControlNetPipeline.from_pretrained",
                return_value=mock_animatediff_pipe,
            ),
        ):
            renderer = WorldRenderer(low_vram=True)
            video = renderer.render(
                scene=scene,
                camera_path=camera,
                prompt="RAW photo, weathered oak crate in stone courtyard, 8k uhd",
                width=64,
                height=64,
                num_inference_steps=2,
            )
            saved_path = video.save(output_gif, fps=8)

        assert saved_path == output_gif
        assert output_gif.exists() and output_gif.stat().st_size > 0

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
    def test_real_cuda_smoke_render(self, tmp_path: Path):
        """Optional real-GPU smoke test (run locally with: pytest -m gpu)."""
        scene = WorldScene()
        scene.add_directional_light()
        crate = scene.add_slatted_crate("crate")
        crate.animate_rotation(axis="y", degrees=90.0, num_frames=4)

        camera = CameraPath.static(num_frames=4)
        renderer = WorldRenderer(low_vram=True)
        video = renderer.render(
            scene=scene,
            camera_path=camera,
            prompt="RAW photo, oak wooden slatted crate, 8k",
            width=256,
            height=256,
            num_inference_steps=2,
        )
        out_path = video.save(tmp_path / "gpu_smoke.mp4", fps=8)
        assert out_path.exists() and out_path.stat().st_size > 0
