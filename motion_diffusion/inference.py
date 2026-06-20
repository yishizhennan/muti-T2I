"""
Text-to-Motion Inference Pipeline

End-to-end pipeline that:
1. Encodes text prompt → CLIP embedding
2. Runs reverse diffusion (DDIM) → generates motion sequence
3. Post-processes motion (smoothing, normalization reversal)
4. Outputs SMPL parameters ready for 3D character driving

Supports classifier-free guidance for better text-motion alignment.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Union
from dataclasses import asdict

from .config import MotionDiffusionConfig
from .model import MotionDenoiser
from .text_encoder import CLIPTextEncoder
from .diffusion_process import GaussianDiffusion
from .motion_representation import SMPLMotionProcessor, smooth_motion, interpolate_motion


class TextToMotionPipeline:
    """
    Text-to-Motion generation pipeline.

    Usage:
        pipeline = TextToMotionPipeline(config)
        pipeline.initialize()  # builds models
        pipeline.load_checkpoint("path/to/checkpoint.pth")  # optional
        motion = pipeline.generate("a person walks forward then jumps")
    """

    def __init__(self, config: MotionDiffusionConfig = None):
        self.config = config or MotionDiffusionConfig()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.text_encoder: Optional[CLIPTextEncoder] = None
        self.denoiser: Optional[MotionDenoiser] = None
        self.diffusion: Optional[GaussianDiffusion] = None
        self.processor: Optional[SMPLMotionProcessor] = None
        self._initialized = False

    def initialize(self):
        """Build all model components."""
        cfg = self.config

        # Text encoder
        self.text_encoder = CLIPTextEncoder(
            clip_model_name=cfg.text_encoder,
            embed_dim=cfg.text_embed_dim,
            max_length=cfg.max_text_len,
            device=self.device,
        ).to(self.device)

        # Motion denoiser
        self.denoiser = MotionDenoiser(
            motion_dim=cfg.motion_dim,
            model_dims=cfg.model_dims,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            text_embed_dim=cfg.text_embed_dim,
            ff_mult=cfg.ff_mult,
            dropout=cfg.dropout,
            max_seq_len=cfg.max_seq_len,
            predict_x0=True,
        ).to(self.device)

        # Diffusion process
        self.diffusion = GaussianDiffusion(
            num_steps=cfg.num_diffusion_steps,
            schedule=cfg.noise_schedule,
            predict_x0=True,
            ddim_steps=cfg.ddim_steps,
            ddim_eta=cfg.ddim_eta,
            device=self.device,
        )

        # Motion processor (with dummy stats; load real stats from checkpoint)
        self.processor = SMPLMotionProcessor()

        self._initialized = True
        print(f"[Pipeline] Initialized. Device: {self.device}")
        print(
            f"[Pipeline] Denoiser params: {sum(p.numel() for p in self.denoiser.parameters()):,}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load pretrained weights.

        Expected checkpoint format:
        {
            'denoiser_state': ...,
            'motion_mean': ...,
            'motion_std': ...,
            'config': {...}
        }
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if 'denoiser_state' in checkpoint:
            self.denoiser.load_state_dict(checkpoint['denoiser_state'])
            print(f"[Pipeline] Loaded denoiser weights from {checkpoint_path}")

        if 'motion_mean' in checkpoint and 'motion_std' in checkpoint:
            self.processor.mean = checkpoint['motion_mean']
            self.processor.std = checkpoint['motion_std']
            print("[Pipeline] Loaded motion statistics")

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'denoiser_state': self.denoiser.state_dict(),
            'motion_mean': self.processor.mean,
            'motion_std': self.processor.std,
            'config': asdict(self.config),
        }, path)
        print(f"[Pipeline] Saved checkpoint to {path}")

    @torch.no_grad()
    def generate(
        self,
        text: Union[str, List[str]],
        seq_len: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        use_ddim: bool = True,
        progress: bool = True,
        smooth: bool = True,
        smooth_window: int = 5,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate motion from text prompt(s).

        Args:
            text: text prompt or list of prompts
            seq_len: desired sequence length (default: config.max_seq_len)
            guidance_scale: classifier-free guidance strength
            use_ddim: use DDIM sampling (faster)
            progress: show progress bar
            smooth: apply temporal smoothing
            smooth_window: smoothing window size

        Returns:
            dict with keys:
                'motion': (B, T, 75) SMPL motion parameters
                'global_orient': (B, T, 3)
                'body_pose': (B, T, 69)
                'transl': (B, T, 3)
        """
        if not self._initialized:
            self.initialize()

        if isinstance(text, str):
            text = [text]

        guidance_scale = guidance_scale or self.config.guidance_scale
        seq_len = seq_len or self.config.max_seq_len

        B = len(text)
        device = self.device

        # 1. Encode text
        text_emb = self.text_encoder.encode_text(text)  # (B, dim)

        # 2. Classifier-free guidance: combine conditional + unconditional
        if guidance_scale > 1.0:
            null_emb = self.text_encoder.get_unconditional_embedding(B)
            # We apply CFG inside the denoising loop
        else:
            null_emb = None

        # 3. Create CFG wrapper for denoiser
        if guidance_scale > 1.0:

            def guided_denoiser(x_t, t, emb, mask=None):
                # Split batch for CFG: [cond, uncond]
                x_t_double = torch.cat([x_t, x_t], dim=0)  # (2B, T, D)
                t_double = torch.cat([t, t], dim=0)
                emb_double = torch.cat([emb, null_emb], dim=0)

                if mask is not None:
                    mask_double = torch.cat([mask, mask], dim=0)
                else:
                    mask_double = None

                out = self.denoiser(x_t_double, t_double,
                                    emb_double, mask_double)
                cond_out, uncond_out = out.chunk(2, dim=0)
                return uncond_out + guidance_scale * (cond_out - uncond_out)
        else:
            guided_denoiser = self.denoiser

        # 4. Reverse diffusion
        shape = (B, seq_len, self.config.motion_dim)
        motion = self.diffusion.p_sample_loop(
            denoiser=guided_denoiser,
            shape=shape,
            text_emb=text_emb,
            progress=progress,
            use_ddim=use_ddim,
        )

        # 5. Post-processing
        if self.processor.mean is not None:
            motion = self.processor.unnormalize(motion)

        if smooth:
            motion = smooth_motion(motion, window_size=smooth_window)

        # 6. Split into SMPL components
        global_orient = motion[..., :3]
        body_pose = motion[..., 3:72]
        transl = motion[..., 72:75]

        return {
            'motion': motion,
            'global_orient': global_orient,
            'body_pose': body_pose,
            'transl': transl,
        }

    def generate_with_motion_script(
        self,
        actions: List[str],
        durations: Optional[List[float]] = None,
        fps: int = 30,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate motion from a structured motion script.

        Args:
            actions: list of action descriptions (e.g., ["walk", "run", "jump"])
            durations: duration in seconds for each action
                       (default: 2s per action)
            fps: frames per second

        Returns:
            Same as generate()
        """
        # Compose text prompt from actions
        if durations is None:
            durations = [2.0] * len(actions)

        total_frames = int(sum(durations) * fps)
        prompt_parts = []
        for action, dur in zip(actions, durations):
            prompt_parts.append(f"{action} for {dur:.1f} seconds")

        full_prompt = "A person " + ", then ".join(prompt_parts) + "."

        result = self.generate(
            text=full_prompt,
            seq_len=total_frames,
            **kwargs,
        )

        result['actions'] = actions
        result['durations'] = durations
        return result

    def to(self, device: str):
        """Move models to device."""
        self.device = device
        if self.text_encoder:
            self.text_encoder = self.text_encoder.to(device)
        if self.denoiser:
            self.denoiser = self.denoiser.to(device)
        if self.diffusion:
            self.diffusion.device = device
            self.diffusion._to_device()
        return self
