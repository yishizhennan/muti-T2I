"""
Diffusion Process: DDPM forward/reverse and DDIM sampling

Implements:
- Cosine noise schedule
- Forward diffusion (adding noise)
- Reverse diffusion (DDPM sampling)
- DDIM accelerated sampling
- Classifier-free guidance
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional


# ──────────────────────────────────────────────────────────────
#  Noise Schedule
# ──────────────────────────────────────────────────────────────

def cosine_schedule(num_steps: int, s: float = 0.008) -> tuple:
    """
    Cosine noise schedule as proposed in "Improved DDPM".

    Args:
        num_steps: number of diffusion steps
        s: small offset for numerical stability

    Returns:
        betas: (T,)
        alphas: (T,)
        alphas_cumprod: (T,)
        sqrt_alphas_cumprod: (T,)
        sqrt_one_minus_alphas_cumprod: (T,)
    """
    steps = num_steps + 1
    t = np.linspace(0, num_steps, steps, dtype=np.float64)
    alphas_cumprod = np.cos((t / num_steps + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = np.clip(betas, 0, 0.999)

    alphas = 1 - betas
    alphas_cumprod = alphas_cumprod[1:]

    # Convert to tensors
    betas = torch.tensor(betas, dtype=torch.float32)
    alphas = torch.tensor(alphas, dtype=torch.float32)
    alphas_cumprod = torch.tensor(alphas_cumprod, dtype=torch.float32)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)

    return betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod


def linear_schedule(num_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> tuple:
    """Linear noise schedule (original DDPM)."""
    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    betas = torch.tensor(betas, dtype=torch.float32)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)
    return betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod


# ──────────────────────────────────────────────────────────────
#  Diffusion Process
# ──────────────────────────────────────────────────────────────

class GaussianDiffusion:
    """
    DDPM diffusion process with DDIM sampling support.
    Manages noise schedule, forward/backward processes.
    """

    def __init__(
        self,
        num_steps: int = 1000,
        schedule: str = "cosine",
        predict_x0: bool = True,
        ddim_steps: int = 50,
        ddim_eta: float = 0.0,
        device: str = "cpu",
    ):
        self.num_steps = num_steps
        self.predict_x0 = predict_x0
        self.ddim_steps = ddim_steps
        self.ddim_eta = ddim_eta
        self.device = device

        # Build noise schedule
        if schedule == "cosine":
            self.betas, self.alphas, self.alphas_cumprod, \
                self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod = cosine_schedule(
                    num_steps)
        else:
            self.betas, self.alphas, self.alphas_cumprod, \
                self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod = linear_schedule(
                    num_steps)

        # Move to device
        self._to_device()

    def _to_device(self):
        """Move schedule tensors to device."""
        tensors = [
            'betas', 'alphas', 'alphas_cumprod',
            'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod'
        ]
        for name in tensors:
            setattr(self, name, getattr(self, name).to(self.device))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple:
        """
        Forward diffusion: x_t = √(ᾱ_t) * x_0 + √(1-ᾱ_t) * ε

        Args:
            x_0: (B, T, D) clean motion
            t: (B,) timesteps
            noise: pre-sampled noise (optional)

        Returns:
            x_t: noisy motion
            noise: the noise added
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].to(x_0.device)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].to(
            x_0.device)

        # Reshape for broadcasting
        while sqrt_alpha.dim() < x_0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)

        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
        return x_t, noise

    def predict_start_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise_pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict x_0 from predicted noise: x_0 = (x_t - √(1-ᾱ_t) * ε_θ) / √ᾱ_t
        """
        sqrt_alpha = self.sqrt_alphas_cumprod[t].to(x_t.device)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].to(
            x_t.device)

        while sqrt_alpha.dim() < x_t.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)

        x_0 = (x_t - sqrt_one_minus_alpha * noise_pred) / sqrt_alpha
        return x_0

    def p_mean_variance(
        self,
        denoiser: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """
        Compute mean and variance for p(x_{t-1} | x_t).
        """
        model_output = denoiser(x_t, t, text_emb, mask)

        if self.predict_x0:
            x_0_pred = model_output
            noise_pred = (x_t - self.sqrt_alphas_cumprod[t].to(x_t.device).unsqueeze(-1).unsqueeze(-1) * x_0_pred) / \
                self.sqrt_one_minus_alphas_cumprod[t].to(
                    x_t.device).unsqueeze(-1).unsqueeze(-1).clamp(min=1e-8)
        else:
            noise_pred = model_output
            x_0_pred = self.predict_start_from_noise(x_t, t, noise_pred)

        # Compute posterior mean
        alpha = self.alphas[t].to(x_t.device)
        alpha_cumprod = self.alphas_cumprod[t].to(x_t.device)
        beta = self.betas[t].to(x_t.device)

        while alpha.dim() < x_t.dim():
            alpha = alpha.unsqueeze(-1)
            alpha_cumprod = alpha_cumprod.unsqueeze(-1)
            beta = beta.unsqueeze(-1)

        coef_x0 = beta * torch.sqrt(alpha_cumprod /
                                    (1 - alpha_cumprod)) / (1 - alpha_cumprod)
        coef_xt = torch.sqrt(alpha) * (1 - alpha_cumprod) / (1 - alpha_cumprod)

        mean = coef_x0 * x_0_pred + coef_xt * x_t

        # Compute variance (fixed for DDPM)
        log_variance = torch.log(beta.clamp(min=1e-20))

        return mean, log_variance, x_0_pred

    @torch.no_grad()
    def p_sample(
        self,
        denoiser: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Single DDPM reverse step.
        """
        mean, log_variance, _ = self.p_mean_variance(
            denoiser, x_t, t, text_emb, mask)

        # Add noise (except at t=0)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t > 0).float()
        while nonzero_mask.dim() < mean.dim():
            nonzero_mask = nonzero_mask.unsqueeze(-1)

        sample = mean + nonzero_mask * torch.exp(0.5 * log_variance) * noise
        return sample

    @torch.no_grad()
    def ddim_sample(
        self,
        denoiser: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        prev_t: torch.Tensor,
        text_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Single DDIM reverse step.

        Args:
            x_t: current sample at timestep t
            t: current timestep
            prev_t: previous timestep
        """
        model_output = denoiser(x_t, t, text_emb, mask)

        if self.predict_x0:
            x_0_pred = model_output
        else:
            x_0_pred = self.predict_start_from_noise(x_t, t, model_output)

        alpha_cumprod_t = self.alphas_cumprod[t].to(x_t.device)
        alpha_cumprod_prev = self.alphas_cumprod[prev_t].to(x_t.device)

        while alpha_cumprod_t.dim() < x_t.dim():
            alpha_cumprod_t = alpha_cumprod_t.unsqueeze(-1)
            alpha_cumprod_prev = alpha_cumprod_prev.unsqueeze(-1)

        # DDIM deterministic direction
        sigma_t = self.ddim_eta * torch.sqrt(
            (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t).clamp(min=1e-8)
        ) * torch.sqrt(1 - alpha_cumprod_t / alpha_cumprod_prev.clamp(min=1e-8))

        pred_dir = torch.sqrt(1 - alpha_cumprod_prev - sigma_t**2)
        x_prev = torch.sqrt(alpha_cumprod_prev) * x_0_pred + pred_dir * (
            (x_t - torch.sqrt(alpha_cumprod_t) * x_0_pred) /
            torch.sqrt(1 - alpha_cumprod_t).clamp(min=1e-8)
        )

        # Add stochastic noise if eta > 0
        if self.ddim_eta > 0:
            noise = torch.randn_like(x_t)
            x_prev = x_prev + sigma_t * noise

        return x_prev

    @torch.no_grad()
    def p_sample_loop(
        self,
        denoiser: nn.Module,
        shape: tuple,
        text_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        progress: bool = True,
        use_ddim: bool = True,
    ) -> torch.Tensor:
        """
        Full reverse diffusion loop (DDPM or DDIM).

        Args:
            denoiser: motion denoiser model
            shape: (B, T, D) shape of motion
            text_emb: (B, text_dim) text embedding
            mask: (B, T) optional mask
            progress: show progress bar
            use_ddim: use DDIM accelerated sampling

        Returns:
            x_0: generated clean motion
        """
        B = shape[0]
        device = text_emb.device

        # Start from pure noise
        x_t = torch.randn(shape, device=device)

        if use_ddim:
            # DDIM: use fewer steps
            indices = torch.linspace(
                self.num_steps - 1, 0, self.ddim_steps, dtype=torch.long, device=device
            )
            iterator = indices if not progress else tqdm(
                indices, desc="DDIM Sampling")

            for i, t_val in enumerate(iterator):
                t = torch.full((B,), t_val, device=device, dtype=torch.long)
                if i < len(indices) - 1:
                    prev_t = torch.full(
                        (B,), indices[i + 1], device=device, dtype=torch.long)
                else:
                    prev_t = torch.zeros(B, device=device, dtype=torch.long)

                x_t = self.ddim_sample(
                    denoiser, x_t, t, prev_t, text_emb, mask)
        else:
            # DDPM: iterate through all steps
            iterator = reversed(range(self.num_steps))
            if progress:
                iterator = tqdm(iterator, desc="DDPM Sampling",
                                total=self.num_steps)

            for t_val in iterator:
                t = torch.full((B,), t_val, device=device, dtype=torch.long)
                x_t = self.p_sample(denoiser, x_t, t, text_emb, mask)

        return x_t
