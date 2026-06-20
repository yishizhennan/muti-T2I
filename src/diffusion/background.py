"""
背景扩散生成 — 基于 SDXL 的背景生成
"""

import torch
from typing import Optional
from PIL import Image
from diffusers import StableDiffusionXLPipeline


class BackgroundGenerator:
    """SDXL 背景图像生成器"""

    def __init__(self, pipeline: StableDiffusionXLPipeline):
        self.pipe = pipeline
        self.device = pipeline.device

    def generate_background(
        self,
        prompt: str,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        negative_prompt: str = (
            "low quality, blurry, distorted, ugly, bad anatomy, "
            "multiple panels, collage, split image, diptych, triptych, "
            "grid layout, comic strip, multiple views, frames, borders"
        ),
        seed: Optional[int] = None,
    ) -> Image.Image:
        """生成背景图像"""
        if seed is None:
            seed = torch.randint(0, 2**31 - 1, (1,)).item()

        generator = torch.Generator(device=self.device).manual_seed(seed)

        extra_kwargs = {
            "original_size": (height, width),
            "target_size": (height, width),
        }
        with torch.inference_mode():
            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                num_images_per_prompt=1,
                **extra_kwargs,
            )
        return output.images[0]
