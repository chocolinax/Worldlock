from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import imageio
import numpy as np
import torch
from diffusers import (
    AnimateDiffControlNetPipeline,
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    MotionAdapter,
)
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.conditioning import ConditioningExtractor, ConditioningSequence
from worldlock.scene import WorldScene

DEFAULT_NEGATIVE_PROMPT = (
    "wooden walls, wooden pillars, timber beams, burnished wood, "
    "3d render, cgi, blender, untextured, smooth plastic, cartoon, "
    "twisted, wrapped, intertwined, "
    "blurry, distorted, morphing, flickering, barrel, curved, warped, "
    "low quality, low resolution, jpeg artifacts"
)


@dataclass
class RenderedVideo:
    """Container for generated video frames with convenience export methods."""

    frames: List[Image.Image]

    def __len__(self) -> int:
        return len(self.frames)

    def save(self, output_path: str | Path = "worldlock_output.mp4", fps: int = 16) -> Path:
        """Saves the rendered frames to an MP4 or GIF file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames_list: list[Any] = [np.asarray(f, dtype=np.uint8) for f in self.frames]
        imageio.mimsave(str(output_path), frames_list, fps=fps)

        return out


class WorldRenderer:
    """Renders spatially locked 3D animations using AnimateDiff and Dual-ControlNet (Depth + Canny)."""

    def __init__(
        self,
        base_model_id: str = "SG161222/Realistic_Vision_V5.1_noVAE",
        motion_adapter_id: str = "guoyww/animatediff-motion-adapter-v1-5-2",
        depth_controlnet_id: str = "lllyasviel/control_v11f1p_sd15_depth",
        canny_controlnet_id: str = "lllyasviel/control_v11p_sd15_canny",
        vae_id: str = "stabilityai/sd-vae-ft-mse",
        low_vram: bool = True,
        context_length: int = 16,
        context_stride: int = 4,
    ) -> None:
        self.base_model_id = base_model_id
        self.motion_adapter_id = motion_adapter_id
        self.depth_controlnet_id = depth_controlnet_id
        self.canny_controlnet_id = canny_controlnet_id
        self.vae_id = vae_id
        self.low_vram = low_vram
        self.context_length = context_length
        self.context_stride = context_stride

    def render(
        self,
        scene: WorldScene,
        camera_path: CameraPath,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        width: int = 512,
        height: int = 512,
        depth_scale: float = 0.45,
        canny_scale: float = 0.45,
        control_guidance_end: float = 0.85,
        guidance_scale: float = 6.5,
        num_inference_steps: int = 20,
        seed: Optional[int] = 42,
        min_depth: float = 4.5,
        max_depth: float = 9.0,
        save_conditioning_dir: Optional[str | Path] = None,
    ) -> RenderedVideo:
        """Extracts 3D conditioning maps from `scene` and `camera_path`, then generates video frames."""
        extractor = ConditioningExtractor(
            width=width,
            height=height,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        conditioning = extractor.extract(
            scene=scene,
            camera_path=camera_path,
            save_dir=save_conditioning_dir,
        )
        return self.render_from_conditioning(
            conditioning=conditioning,
            prompt=prompt,
            negative_prompt=negative_prompt,
            depth_scale=depth_scale,
            canny_scale=canny_scale,
            control_guidance_end=control_guidance_end,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=seed,
        )

    def render_from_conditioning(
        self,
        conditioning: ConditioningSequence,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        depth_scale: float = 0.45,
        canny_scale: float = 0.45,
        control_guidance_end: float = 0.85,
        guidance_scale: float = 6.5,
        num_inference_steps: int = 20,
        seed: Optional[int] = 42,
    ) -> RenderedVideo:
        """Generates a spatially locked video from a pre-extracted ConditioningSequence."""
        if not conditioning.depth_maps or not conditioning.canny_maps:
            raise ValueError("ConditioningSequence must contain non-empty depth_maps and canny_maps.")

        width, height = conditioning.depth_maps[0].size
        depth_maps = [img.convert("RGB") for img in conditioning.depth_maps]
        canny_maps = [img.convert("RGB") for img in conditioning.canny_maps]

        adapter = MotionAdapter.from_pretrained(self.motion_adapter_id, torch_dtype=torch.float16)
        cn_depth = ControlNetModel.from_pretrained(self.depth_controlnet_id, torch_dtype=torch.float16)
        cn_canny = ControlNetModel.from_pretrained(self.canny_controlnet_id, torch_dtype=torch.float16)
        vae = AutoencoderKL.from_pretrained(self.vae_id, torch_dtype=torch.float16)

        pipe = AnimateDiffControlNetPipeline.from_pretrained(
            self.base_model_id,
            motion_adapter=adapter,
            controlnet=[cn_depth, cn_canny],
            vae=vae,
            torch_dtype=torch.float16,
        )
        pipe.scheduler = DDIMScheduler.from_pretrained(
            self.base_model_id,
            subfolder="scheduler",
            clip_sample=False,
            timestep_spacing="linspace",
            beta_schedule="linear",
            steps_offset=1,
        )

        if self.low_vram:
            pipe.enable_free_noise(
                context_length=self.context_length,
                context_stride=self.context_stride,
            )
            pipe.vae.enable_slicing()
            pipe.enable_sequential_cpu_offload()
        elif torch.cuda.is_available():
            pipe.to("cuda")

        generator = torch.Generator("cpu").manual_seed(seed) if seed is not None else None

        try:
            with torch.inference_mode():
                output = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_frames=len(depth_maps),
                    width=width,
                    height=height,
                    conditioning_frames=[depth_maps, canny_maps],
                    controlnet_conditioning_scale=[depth_scale, canny_scale],
                    control_guidance_end=control_guidance_end,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                )
            frames = list(output.frames[0])
        finally:
            del pipe, adapter, cn_depth, cn_canny, vae
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return RenderedVideo(frames=frames)
