"""
CLIP-based Text Encoder for Motion Diffusion Conditioning

Encodes text prompts into embeddings that condition the diffusion denoiser.
Supports classifier-free guidance by providing both conditional and unconditional embeddings.
"""

import torch
import torch.nn as nn


class CLIPTextEncoder(nn.Module):
    """
    Wrapper around CLIP text encoder for motion conditioning.

    Supports:
    - Encoding text prompts into fixed-size embeddings
    - Classifier-free guidance (returns null embedding for unconditional)
    - Caching of embeddings for repeated prompts
    """

    def __init__(
        self,
        clip_model_name: str = "ViT-B/32",
        embed_dim: int = 512,
        max_length: int = 77,
        device: str = "cpu",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.device = device

        # Try open_clip first, then original clip
        clip_loaded = False
        try:
            import open_clip
            model_name = clip_model_name.replace("/", "-")
            self.clip_model, _, _ = open_clip.create_model_and_transforms(
                model_name, pretrained="laion2b_s34b79k"
            )
            self.clip_model = self.clip_model.to(device).eval()
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._clip_lib = "open_clip"
            clip_loaded = True
            for param in self.clip_model.parameters():
                param.requires_grad = False
            print(f"[TextEncoder] Loaded CLIP via open_clip ({model_name})")
        except Exception as e1:
            try:
                import clip
                self.clip_model, self.clip_preprocess = clip.load(
                    clip_model_name, device=device
                )
                self._tokenizer = None  # use clip.tokenize instead
                self._clip_lib = "clip"
                clip_loaded = True
                for param in self.clip_model.parameters():
                    param.requires_grad = False
                print(
                    f"[TextEncoder] Loaded CLIP via clip ({clip_model_name})")
            except Exception as e2:
                print(
                    f"[Warning] CLIP not available.\n  open_clip: {e1}\n  clip: {e2}")
                print("[Warning] Using random embeddings for demo.")
                self.clip_model = None
                self._clip_lib = None

        self.use_clip = clip_loaded

        # Projection layer: CLIP output → model conditioning dim
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Learnable null (unconditional) embedding for CFG
        self.null_embedding = nn.Parameter(torch.randn(1, embed_dim) * 0.02)

    def tokenize(self, texts):
        """Tokenize text using CLIP tokenizer."""
        if not self.use_clip:
            return None
        if self._clip_lib == "open_clip":
            return self._tokenizer(texts).to(self.device)
        else:
            import clip
            return clip.tokenize(texts, truncate=True).to(self.device)

    def encode_text(self, texts):
        """
        Encode text prompts to embeddings.

        Args:
            texts: list of strings or single string

        Returns:
            embeddings: (batch, embed_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        if self.use_clip:
            tokens = self.tokenize(texts)
            with torch.no_grad():
                embeddings = self.clip_model.encode_text(tokens).float()
        else:
            # Fallback: use random embeddings (for demo/testing)
            embeddings = torch.randn(
                len(texts), self.embed_dim, device=self.device)

        # Project to model dimension
        embeddings = self.projection(embeddings)
        return embeddings

    def get_unconditional_embedding(self, batch_size: int = 1):
        """Get null embedding for classifier-free guidance."""
        return self.null_embedding.expand(batch_size, -1)

    def forward(self, texts, force_unconditional: bool = False):
        """
        Forward pass. Returns null embedding when force_unconditional=True.
        Used during classifier-free guidance training.

        Args:
            texts: text strings or tokenized text
            force_unconditional: if True, return null embedding

        Returns:
            embeddings: (batch, embed_dim)
        """
        if force_unconditional:
            batch_size = len(texts) if isinstance(texts, list) else 1
            return self.get_unconditional_embedding(batch_size)
        return self.encode_text(texts)


class MockTextEncoder(nn.Module):
    """
    Lightweight mock text encoder for testing without CLIP.
    Uses a small learnable embedding + projection.
    """

    def __init__(self, vocab_size: int = 5000, embed_dim: int = 512, max_length: int = 77):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, 256)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=256, nhead=4, batch_first=True),
            num_layers=4,
        )
        self.projection = nn.Linear(256, embed_dim)

    def forward(self, token_ids: torch.Tensor):
        """
        Args:
            token_ids: (batch, seq_len) integer token ids
        Returns:
            embeddings: (batch, embed_dim)
        """
        x = self.token_embedding(token_ids)  # (B, L, 256)
        x = self.encoder(x)
        # Pool: mean over sequence
        x = x.mean(dim=1)  # (B, 256)
        x = self.projection(x)  # (B, embed_dim)
        return x
