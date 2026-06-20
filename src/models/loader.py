"""
模型加载器 —— 统一加载 SD / SDXL / SDXL-Turbo 等模型
"""

import torch
from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionPipeline,
    AutoencoderKL,
    UNet2DConditionModel,
)
from omegaconf import DictConfig
from typing import Optional


def load_sdxl_pipeline(
    model_name: str = "stabilityai/stable-diffusion-xl-base-1.0",
    variant: str = "fp16",
    enable_vae_tiling: bool = True,
    enable_attention_slicing: bool = True,
    device: Optional[str] = None,
) -> StableDiffusionXLPipeline:
    """加载 SDXL Pipeline 并进行显存优化。"""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if variant == "fp16" and device == "cuda" else torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        variant=variant if device == "cuda" else None,
        use_safetensors=True,
    )
    pipe.to(device)

    # 显存优化
    if enable_vae_tiling:
        pipe.vae.enable_tiling()
    if enable_attention_slicing:
        pipe.enable_attention_slicing()

    return pipe


def load_sd_pipeline(
    model_name: str = "runwayml/stable-diffusion-v1-5",
    device: Optional[str] = None,
) -> StableDiffusionPipeline:
    """加载 Stable Diffusion 1.5 / 2.1 Pipeline。"""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe.to(device)
    pipe.enable_attention_slicing()

    return pipe


def load_from_config(cfg: DictConfig):
    """
    根据配置文件自动选择并加载模型。
    兼容新旧两种配置格式：
    - 旧: cfg.model.name, cfg.model.variant
    - 新: cfg.diffusion.model, cfg.diffusion.variant
    """
    # 兼容新旧配置路径
    if hasattr(cfg, "diffusion") and hasattr(cfg.diffusion, "model"):
        diff_cfg = cfg.diffusion
    elif hasattr(cfg, "model") and hasattr(cfg.model, "name"):
        diff_cfg = cfg.model
    else:
        raise ValueError(
            "Config must have either 'diffusion' or 'model' section")

    model_name = diff_cfg.model if hasattr(
        diff_cfg, "model") else diff_cfg.name
    variant = diff_cfg.get("variant", "fp16")
    enable_vae_tiling = diff_cfg.get("enable_vae_tiling", True)
    enable_attention_slicing = diff_cfg.get("enable_attention_slicing", True)

    # 自动判断模型类型
    name_lower = model_name.lower()

    if "xl" in name_lower or "sdxl" in name_lower:
        return load_sdxl_pipeline(
            model_name=model_name,
            variant=variant,
            enable_vae_tiling=enable_vae_tiling,
            enable_attention_slicing=enable_attention_slicing,
        )
    else:
        return load_sd_pipeline(model_name=model_name)
