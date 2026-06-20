"""
Identity Consistency Metric

Measures how consistently a character's identity is preserved across video frames.
Uses CLIP image embeddings to compute cosine similarity between character regions
in consecutive (and non-consecutive) frames.

Higher score = better identity preservation.

Reference: "Subject Consistency" in T2V evaluation literature.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Union
from collections import defaultdict


class IdentityConsistencyMetric:
    """
    Evaluate character identity consistency using CLIP embeddings.

    For each pair of frames (i, j), the identity consistency is:
        sim(i, j) = cos_sim(CLIP(char_region_i), CLIP(char_region_j))

    Reports:
    - Mean pairwise cosine similarity
    - Minimum pairwise similarity (worst-case drift)
    - Temporal decay curve (similarity vs time gap)
    """

    def __init__(
        self,
        clip_model_name: str = "ViT-B/32",
        device: str = None,
    ):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model_name = clip_model_name

        # Lazy load CLIP
        self._clip_model = None
        self._clip_preprocess = None

    def _ensure_clip_loaded(self):
        """Lazy-load CLIP model. Tries open_clip first, then original clip."""
        if self._clip_model is not None:
            return

        errors = []

        # ── Try open_clip (pip install open-clip-torch) ──
        try:
            import open_clip
            model_name = self.clip_model_name.replace(
                "/", "-")  # ViT-B/32 → ViT-B-32
            self._clip_model, _, self._clip_preprocess = \
                open_clip.create_model_and_transforms(
                    model_name, pretrained="laion2b_s34b79k")
            self._clip_model = self._clip_model.to(self.device).eval()
            self._tokenizer = open_clip.get_tokenizer(model_name)
            for p in self._clip_model.parameters():
                p.requires_grad = False
            print(f"[IdentityMetric] Loaded CLIP via open_clip ({model_name})")
            return
        except Exception as e:
            errors.append(f"open_clip: {e}")

        # ── Try original clip (pip install git+https://github.com/openai/CLIP.git) ──
        try:
            import clip
            self._clip_model, self._clip_preprocess = clip.load(
                self.clip_model_name, device=self.device
            )
            self._clip_model.eval()
            self._tokenizer = None  # use clip.tokenize
            for p in self._clip_model.parameters():
                p.requires_grad = False
            print(
                f"[IdentityMetric] Loaded CLIP via clip ({self.clip_model_name})")
            return
        except Exception as e:
            errors.append(f"clip: {e}")

        raise ImportError(
            f"Failed to load CLIP model '{self.clip_model_name}'.\n"
            f"Install either:\n"
            f"  pip install open-clip-torch\n"
            f"  pip install git+https://github.com/openai/CLIP.git\n"
            f"Errors: {errors}"
        )

    def extract_character_embeddings(
        self,
        frames: torch.Tensor,
        character_masks: Optional[torch.Tensor] = None,
        crop_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> torch.Tensor:
        """
        Extract CLIP image embeddings for character regions.

        Args:
            frames: (N, 3, H, W) or (N, H, W, 3) video frames, values in [0, 1] or [0, 255]
            character_masks: (N, H, W) binary masks for character region
            crop_bboxes: List of (x1, y1, x2, y2) bounding boxes for cropping

        Returns:
            embeddings: (N, embed_dim) CLIP image embeddings
        """
        self._ensure_clip_loaded()

        # Ensure correct format: (N, C, H, W) with C=3
        if frames.dim() == 4:
            if frames.shape[-1] == 3:  # (N, H, W, 3) → (N, 3, H, W)
                frames = frames.permute(0, 3, 1, 2)
            # else: (N, C, H, W) — keep as is
        elif frames.dim() == 3:
            # Single frame: (C, H, W) or (H, W, C)
            if frames.shape[-1] == 3:
                frames = frames.permute(2, 0, 1).unsqueeze(0)
            else:
                frames = frames.unsqueeze(0)
        else:
            raise ValueError(
                f"Expected 3D or 4D frames tensor, got shape {frames.shape}"
            )

        # Normalize to [0, 1] if needed
        if frames.max() > 1.5:
            frames = frames / 255.0

        N = frames.shape[0]
        processed_frames = []

        for i in range(N):
            frame = frames[i]  # (3, H, W)

            if character_masks is not None:
                # Apply mask to isolate character
                mask = character_masks[i].unsqueeze(0).float()  # (1, H, W)
                frame = frame * mask + 0.5 * (1 - mask)  # gray background

            if crop_bboxes is not None:
                x1, y1, x2, y2 = crop_bboxes[i]
                frame = frame[:, y1:y2, x1:x2]

            # CLIP expects 224x224
            H, W = frame.shape[1], frame.shape[2]
            if H != 224 or W != 224:
                frame_resized = F.interpolate(
                    frame.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False
                ).squeeze(0)
            else:
                frame_resized = frame

            # CLIP preprocessing normalization
            # mean = (0.48145466, 0.4578275, 0.40821073)
            # std = (0.26862954, 0.26130258, 0.27577711)
            mean = torch.tensor(
                [0.48145466, 0.4578275, 0.40821073], device=self.device).view(3, 1, 1)
            std = torch.tensor(
                [0.26862954, 0.26130258, 0.27577711], device=self.device).view(3, 1, 1)
            frame_norm = (frame_resized.to(self.device) - mean) / std

            processed_frames.append(frame_norm)

        frames_batch = torch.stack(processed_frames)  # (N, 3, 224, 224)

        # Extract CLIP image embeddings
        with torch.no_grad():
            embeddings = self._clip_model.encode_image(frames_batch)
            embeddings = embeddings.float()
            embeddings = F.normalize(embeddings, dim=-1)

        return embeddings

    def compute_pairwise_similarity(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute all pairwise cosine similarities.

        Args:
            embeddings: (N, D) normalized embeddings

        Returns:
            similarity_matrix: (N, N) pairwise cosine similarities
        """
        return embeddings @ embeddings.T

    def compute_temporal_decay(
        self,
        embeddings: torch.Tensor,
        max_gap: Optional[int] = None,
    ) -> dict:
        """
        Analyze how identity similarity decays with temporal distance.

        Args:
            embeddings: (N, D)
            max_gap: maximum frame gap to analyze

        Returns:
            dict mapping frame_gap → average similarity
        """
        N = embeddings.shape[0]
        similarity = self.compute_pairwise_similarity(embeddings)

        max_gap = max_gap or N
        decay = defaultdict(list)

        for i in range(N):
            for j in range(i + 1, N):
                gap = j - i
                if gap <= max_gap:
                    decay[gap].append(similarity[i, j].item())

        # Average per gap
        decay_avg = {gap: np.mean(vals) for gap, vals in sorted(decay.items())}
        return decay_avg

    def evaluate(
        self,
        frames: torch.Tensor,
        character_masks: Optional[torch.Tensor] = None,
        crop_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
        return_details: bool = False,
    ) -> dict:
        """
        Full identity consistency evaluation.

        Args:
            frames: (N, 3, H, W) video frames
            character_masks: optional character segmentation masks
            crop_bboxes: optional bounding boxes
            return_details: include per-frame-pair details

        Returns:
            dict with:
                - 'identity_consistency': mean pairwise cosine similarity
                - 'min_consistency': minimum pairwise similarity (worst drift)
                - 'std_consistency': standard deviation
                - 'temporal_decay': {gap: avg_similarity} (if return_details=True)
                - 'similarity_matrix': (N, N) (if return_details=True)
        """
        embeddings = self.extract_character_embeddings(
            frames, character_masks, crop_bboxes
        )
        similarity = self.compute_pairwise_similarity(embeddings)

        N = similarity.shape[0]
        # Extract upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones(
            N, N, device=similarity.device), diagonal=1).bool()
        pairwise_sims = similarity[mask]

        result = {
            'identity_consistency': pairwise_sims.mean().item(),
            'min_consistency': pairwise_sims.min().item(),
            'std_consistency': pairwise_sims.std().item(),
            'num_frames': N,
        }

        if return_details:
            result['similarity_matrix'] = similarity.cpu().numpy()
            result['temporal_decay'] = self.compute_temporal_decay(embeddings)

        return result


def compute_subject_consistency(
    frames_a: torch.Tensor,
    frames_b: torch.Tensor,
    clip_model_name: str = "ViT-B/32",
) -> float:
    """
    Quick subject consistency between two sets of frames.
    Used for comparing generated vs reference.

    Args:
        frames_a: (N, 3, H, W) generated frames
        frames_b: (M, 3, H, W) reference frames

    Returns:
        average cosine similarity between sets
    """
    metric = IdentityConsistencyMetric(clip_model_name=clip_model_name)
    emb_a = metric.extract_character_embeddings(frames_a)
    emb_b = metric.extract_character_embeddings(frames_b)

    # Cross-set similarity
    sim = emb_a @ emb_b.T
    return sim.mean().item()
