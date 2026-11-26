from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.conditioning import ConditioningSequence
from worldlock.renderer import RenderedVideo, WorldRenderer
from worldlock.scene import WorldScene


class TestRenderedVideo:
    def test_save_gif_and_mp4(self, tmp_path: Path):
        frames = [Image.fromarray(np.full((32, 32, 3), fill_value=i * 60, dtype=np.uint8)) for i in range(4)]
        video = RenderedVideo(frames=frames)
        assert len(video) == 4

        gif_path = tmp_path / "demo.gif"
        saved_gif = video.save(gif_path, fps=8)
        assert saved_gif == gif_path
        assert gif_path.exists() and gif_path.stat().st_size > 0

        mp4_path = tmp_path / "demo.mp4"
        saved_mp4 = video.save(mp4_path, fps=16)
        assert saved_mp4 == mp4_path
        assert mp4_path.exists() and mp4_path.stat().st_size > 0


class TestWorldRenderer:
    def test_render_from_conditioning_enables_low_vram_optimizations(
        self,
        dummy_conditioning: ConditioningSequence,
        mock_animatediff_pipe: MagicMock,
    ):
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
            result = renderer.render_from_conditioning(
                conditioning=dummy_conditioning,
                prompt="RAW photo, oak wooden crate, 8k",
                num_inference_steps=2,
            )

        assert isinstance(result, RenderedVideo)
        assert len(result.frames) == 4
        mock_animatediff_pipe.enable_free_noise.assert_called_once()
        mock_animatediff_pipe.vae.enable_slicing.assert_called_once()
        mock_animatediff_pipe.enable_sequential_cpu_offload.assert_called_once()

    def test_render_from_conditioning_high_vram_uses_cuda_without_offload(
        self,
        dummy_conditioning: ConditioningSequence,
        mock_animatediff_pipe: MagicMock,
    ):
        with (
            patch("worldlock.renderer.MotionAdapter.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.ControlNetModel.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.AutoencoderKL.from_pretrained", return_value=MagicMock()),
            patch("worldlock.renderer.DDIMScheduler.from_config", return_value=MagicMock()),
            patch(
                "worldlock.renderer.AnimateDiffControlNetPipeline.from_pretrained",
                return_value=mock_animatediff_pipe,
            ),
            patch("worldlock.renderer.torch.cuda.is_available", return_value=True),
        ):
            renderer = WorldRenderer(low_vram=False)
            result = renderer.render_from_conditioning(
                conditioning=dummy_conditioning,
                prompt="RAW photo, oak wooden crate, 8k",
                num_inference_steps=2,
            )

        assert isinstance(result, RenderedVideo)
        mock_animatediff_pipe.to.assert_called_once_with("cuda")
        mock_animatediff_pipe.enable_sequential_cpu_offload.assert_not_called()

    def test_render_extracts_conditioning_and_renders_video(
        self,
        crate_scene: WorldScene,
        static_camera: CameraPath,
        mock_offscreen_renderer: MagicMock,
        mock_animatediff_pipe: MagicMock,
    ):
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
            result = renderer.render(
                scene=crate_scene,
                camera_path=static_camera,
                prompt="RAW photo, oak wooden crate, 8k",
                width=64,
                height=64,
                num_inference_steps=2,
            )

        assert isinstance(result, RenderedVideo)
        assert len(result.frames) == 4
        mock_offscreen_renderer.delete.assert_called_once()
