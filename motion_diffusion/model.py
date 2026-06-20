"""
Transformer-based Motion Denoiser

Architecture inspired by MDM (Motion Diffusion Model):
- Transformer encoder-only architecture
- Adaptive Layer Normalization (AdaLN) conditioned on diffusion timestep
- Cross-attention to text embeddings
- Predicts clean motion or noise at each diffusion step

Input:  noisy motion x_t  (B, T, D)      where D = 75 (SMPL params)
        timestep t        (B,)
        text condition c  (B, text_dim)
Output: predicted x_0 or epsilon  (B, T, D)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────
#  Building Blocks
# ──────────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding (like in Transformers/DDPM)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) integer timesteps
        Returns:
            embedding: (B, dim)
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(-emb * torch.arange(half_dim,
                        device=t.device, dtype=torch.float32))
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLN(nn.Module):
    """
    Adaptive Layer Normalization: modulates normalization by timestep.
    AdaLN(x) = (1 + scale) * LayerNorm(x) + shift
    where scale, shift = MLP(timestep_embedding)
    """

    def __init__(self, dim: int, time_emb_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim, elementwise_affine=False)
        self.scale_shift_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim * 2),
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) input features
            time_emb: (B, time_emb_dim) timestep embedding
        Returns:
            modulated x: (B, T, D)
        """
        scale_shift = self.scale_shift_mlp(time_emb)  # (B, 2*D)
        scale, shift = scale_shift.chunk(2, dim=-1)    # (B, D)
        x = self.ln(x)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return x


class CrossAttention(nn.Module):
    """Cross-attention from motion tokens to text tokens."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)  # combined K and V for text
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,       # (B, T_motion, dim)  query
        text_emb: torch.Tensor,  # (B, T_text, dim) or (B, 1, dim)  key/value
    ) -> torch.Tensor:
        B, T, D = x.shape
        Q = self.q(x).reshape(B, T, self.num_heads,
                              self.head_dim).permute(0, 2, 1, 3)

        kv = self.kv(text_emb)  # (B, T_text, 2*D)
        K, V = kv.chunk(2, dim=-1)
        Tt = K.shape[1]
        K = K.reshape(B, Tt, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.reshape(B, Tt, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).reshape(B, T, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Standard FFN block with GELU activation."""

    def __init__(self, dim: int, hidden_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────
#  Transformer Block
# ──────────────────────────────────────────────────────────────

class MotionTransformerBlock(nn.Module):
    """
    Single transformer block for motion denoising.
    Flow: AdaLN → Self-Attention → AdaLN → Cross-Attention → AdaLN → FFN
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        time_emb_dim: int = 512,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Self-attention with AdaLN
        self.adaln1 = AdaLN(dim, time_emb_dim)
        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

        # Cross-attention with AdaLN
        self.adaln2 = AdaLN(dim, time_emb_dim)
        self.cross_attn = CrossAttention(dim, num_heads, dropout)

        # FFN with AdaLN
        self.adaln3 = AdaLN(dim, time_emb_dim)
        self.ffn = FeedForward(dim, ff_mult, dropout)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        text_emb: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) motion features
            time_emb: (B, time_emb_dim) timestep embedding
            text_emb: (B, 1, D) or (B, T_text, D) text embedding
            key_padding_mask: (B, T) optional padding mask
        Returns:
            x: (B, T, D) updated motion features
        """
        # Self-attention
        x_norm = self.adaln1(x, time_emb)
        attn_out, _ = self.self_attn(
            x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask)
        x = x + attn_out

        # Cross-attention to text
        x_norm = self.adaln2(x, time_emb)
        x = x + self.cross_attn(x_norm, text_emb)

        # FFN
        x_norm = self.adaln3(x, time_emb)
        x = x + self.ffn(x_norm)

        return x


# ──────────────────────────────────────────────────────────────
#  Full Motion Denoiser
# ──────────────────────────────────────────────────────────────

class MotionDenoiser(nn.Module):
    """
    Transformer-based motion denoiser.

    Takes noisy motion, timestep, and text condition,
    predicts the clean motion (x_0) or the noise (epsilon).
    """

    def __init__(
        self,
        motion_dim: int = 75,
        model_dims: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        text_embed_dim: int = 512,
        ff_mult: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 196,
        predict_x0: bool = True,
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.model_dims = model_dims
        self.predict_x0 = predict_x0

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(model_dims),
            nn.Linear(model_dims, model_dims * 2),
            nn.SiLU(),
            nn.Linear(model_dims * 2, model_dims),
        )

        # Motion input projection
        self.input_proj = nn.Linear(motion_dim, model_dims)

        # Learnable positional encoding
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, model_dims) * 0.02)

        # Text embedding projection (if dimensions differ)
        if text_embed_dim != model_dims:
            self.text_proj = nn.Linear(text_embed_dim, model_dims)
        else:
            self.text_proj = nn.Identity()

        # Transformer blocks
        self.blocks = nn.ModuleList([
            MotionTransformerBlock(
                dim=model_dims,
                num_heads=num_heads,
                time_emb_dim=model_dims,
                ff_mult=ff_mult,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        # Output projection: model_dims → motion_dim
        self.output_proj = nn.Sequential(
            AdaLN(model_dims, model_dims),
            nn.Linear(model_dims, model_dims // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dims // 2, motion_dim),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x_t: (B, T, D) noisy motion at timestep t
            t: (B,) integer timesteps
            text_emb: (B, text_dim) text condition embeddings
            mask: (B, T) optional padding mask (True = valid)
        Returns:
            predicted x_0 or epsilon: (B, T, D)
        """
        B, T, D = x_t.shape

        # Time embedding
        time_emb = self.time_mlp(t)  # (B, model_dims)

        # Project motion to model dims
        x = self.input_proj(x_t)  # (B, T, model_dims)

        # Add positional encoding
        x = x + self.pos_encoding[:, :T, :]

        # Project text embedding
        text_emb = self.text_proj(text_emb).unsqueeze(1)  # (B, 1, model_dims)

        # Create attention mask if needed
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask  # True = ignore

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, time_emb, text_emb, key_padding_mask)

        # Output projection (with time conditioning via final AdaLN)
        output = self.output_proj[0](x, time_emb)  # AdaLN
        output = self.output_proj[1:](output)       # MLP heads

        return output


# ──────────────────────────────────────────────────────────────
#  Loss Function
# ──────────────────────────────────────────────────────────────

class MotionDiffusionLoss(nn.Module):
    """Simple MSE loss for diffusion training."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: (B, T, D) predicted output
            target: (B, T, D) ground truth (x_0 or epsilon)
            mask: (B, T) valid frame mask
        Returns:
            loss: scalar
        """
        loss = self.mse(pred, target)
        if mask is not None:
            # Average over valid frames
            loss = (loss * mask.unsqueeze(-1)).sum() / mask.sum().clamp(min=1)
        return loss
