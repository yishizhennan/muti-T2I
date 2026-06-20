"""
Motion Diffusion Model Configuration
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class MotionDiffusionConfig:
    """Configuration for the Motion Diffusion Model."""

    # ── Motion Representation ──
    # SMPL-based: global_orient(3) + body_pose(69) + transl(3) = 75
    # 24 joints: 1 global + 23 body, each 3 axis-angle
    num_joints: int = 24  # 1 global + 23 body
    joint_rotation_dim: int = 3  # axis-angle (3) or 6D rotation (6)
    use_translation: bool = True
    # 3 (global_orient) + 69 (body_pose) + 3 (transl)
    motion_dim: int = 75

    # Actual feature dimension per frame (will be computed)
    @property
    def feature_dim(self) -> int:
        d = 3  # global orientation
        d += (self.num_joints - 1) * self.joint_rotation_dim  # body pose
        d += 3  # translation
        return d

    # ── Sequence ──
    max_seq_len: int = 196  # max frames (~6.5s at 30fps)
    min_seq_len: int = 24   # min frames

    # ── Diffusion ──
    num_diffusion_steps: int = 1000
    noise_schedule: str = "cosine"  # "cosine" or "linear"
    # "eps" (predict noise) or "x0" (predict clean)
    diffusion_loss: str = "eps"
    ddim_steps: int = 50            # DDIM sampling steps for inference
    ddim_eta: float = 0.0           # DDIM stochasticity (0 = deterministic)

    # ── Transformer Denoiser ──
    model_dims: int = 512
    num_layers: int = 8
    num_heads: int = 8
    ff_mult: int = 4               # feedforward multiplier
    dropout: float = 0.1
    activation: str = "gelu"

    # ── Text Conditioning ──
    text_encoder: str = "ViT-B/32"  # CLIP model variant
    text_embed_dim: int = 512       # CLIP ViT-B/32 = 512, ViT-L/14 = 768
    max_text_len: int = 77          # CLIP max context length

    # ── Training (for reference) ──
    batch_size: int = 64
    learning_rate: float = 1e-4
    num_epochs: int = 500
    warmup_steps: int = 1000

    # ── Inference ──
    guidance_scale: float = 2.5     # classifier-free guidance scale
    unconditional_prob: float = 0.1  # prob of dropping text during training

    # ── Paths ──
    pretrained_path: Optional[str] = None  # path to pretrained checkpoint
    smpl_model_path: Optional[str] = None  # path to SMPL model (.pkl)

    def __post_init__(self):
        self.motion_dim = self.feature_dim
