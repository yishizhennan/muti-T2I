"""
Unified Evaluation Runner

Aggregates all metrics into a single evaluation pipeline.
Designed to be called on the output of the hybrid generation pipeline.

Usage:
    evaluator = MetricsEvaluator()
    results = evaluator.evaluate_all(
        video_frames=...,
        motion_params=...,
        background_frames=...,
        real_background_frames=...,
    )
"""

import json
import time
import torch
import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

from .identity_consistency import IdentityConsistencyMetric
from .temporal_coherence import TemporalCoherenceMetric
from .background_diversity import FIDMetric, LPIPSDiversity


@dataclass
class EvaluationResult:
    """Container for all evaluation results."""
    # Identity
    identity_consistency: float = 0.0
    min_consistency: float = 0.0
    std_consistency: float = 0.0

    # Temporal
    warping_error: Optional[float] = None
    pose_acceleration: Optional[float] = None
    pose_velocity: Optional[float] = None

    # Background
    fid: Optional[float] = None
    lpips_diversity: Optional[float] = None

    # Meta
    num_frames: int = 0
    compute_time: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            'identity': {
                'consistency': self.identity_consistency,
                'min_consistency': self.min_consistency,
                'std_consistency': self.std_consistency,
            },
            'temporal': {
                'warping_error': self.warping_error,
                'pose_acceleration': self.pose_acceleration,
                'pose_velocity': self.pose_velocity,
            },
            'background': {
                'fid': self.fid,
                'lpips_diversity': self.lpips_diversity,
            },
            'meta': {
                'num_frames': self.num_frames,
                'compute_time': self.compute_time,
                'timestamp': self.timestamp,
            },
        }

    def to_json(self, path: str):
        """Save results to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    def summary(self) -> str:
        """Pretty-print summary string."""
        lines = [
            "=" * 50,
            "  MOTION & IMAGE GENERATION EVALUATION",
            "=" * 50,
            "",
            "  ── Identity Consistency ──",
            f"    Mean CLIP Similarity:  {self.identity_consistency:.4f}",
            f"    Min  CLIP Similarity:  {self.min_consistency:.4f}",
            f"    Std  CLIP Similarity:  {self.std_consistency:.4f}",
            "",
            "  ── Temporal Coherence ──",
            f"    Warping Error:         {self.warping_error:.6f}" if self.warping_error else "    Warping Error: N/A",
            f"    Pose Acceleration:     {self.pose_acceleration:.6f}" if self.pose_acceleration else "    Pose Acceleration: N/A",
            f"    Pose Velocity:         {self.pose_velocity:.6f}" if self.pose_velocity else "    Pose Velocity: N/A",
            "",
            "  ── Background Diversity ──",
            f"    FID Score:             {self.fid:.2f}" if self.fid else "    FID Score: N/A",
            f"    LPIPS Diversity:       {self.lpips_diversity:.4f}" if self.lpips_diversity else "    LPIPS Diversity: N/A",
            "",
            f"  Compute Time: {self.compute_time:.2f}s  |  Frames: {self.num_frames}",
            "=" * 50,
        ]
        return "\n".join(lines)


class MetricsEvaluator:
    """
    Unified evaluation runner for the hybrid generation pipeline.

    Combines:
    - Identity Consistency (CLIP cosine similarity)
    - Temporal Coherence (warping error + pose smoothness)
    - Background Diversity (FID + LPIPS diversity)
    """

    def __init__(self, device: str = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")

        # Lazy init metrics
        self._identity_metric = None
        self._temporal_metric = None
        self._fid_metric = None
        self._lpips_metric = None

    @property
    def identity_metric(self):
        if self._identity_metric is None:
            self._identity_metric = IdentityConsistencyMetric(
                device=self.device)
        return self._identity_metric

    @property
    def temporal_metric(self):
        if self._temporal_metric is None:
            self._temporal_metric = TemporalCoherenceMetric(device=self.device)
        return self._temporal_metric

    @property
    def fid_metric(self):
        if self._fid_metric is None:
            self._fid_metric = FIDMetric(device=self.device)
        return self._fid_metric

    @property
    def lpips_metric(self):
        if self._lpips_metric is None:
            self._lpips_metric = LPIPSDiversity(device=self.device)
        return self._lpips_metric

    def evaluate_all(
        self,
        video_frames: Optional[torch.Tensor] = None,
        motion_params: Optional[torch.Tensor] = None,
        character_masks: Optional[torch.Tensor] = None,
        background_frames: Optional[torch.Tensor] = None,
        real_background_frames: Optional[torch.Tensor] = None,
        crop_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> EvaluationResult:
        """
        Run all evaluation metrics.

        Args:
            video_frames: (N, 3, H, W) full video frames (for identity + warping)
            motion_params: (N, 75) SMPL pose parameters (for pose smoothness)
            character_masks: (N, H, W) character masks (for identity + masked warping)
            background_frames: (N, 3, H, W) generated backgrounds (for FID)
            real_background_frames: (M, 3, H, W) real background frames (for FID)
            crop_bboxes: bounding boxes for character cropping

        Returns:
            EvaluationResult with all metrics
        """
        from datetime import datetime

        result = EvaluationResult()
        start_time = time.time()

        if video_frames is not None:
            result.num_frames = video_frames.shape[0]
        elif motion_params is not None:
            result.num_frames = motion_params.shape[0]

        # ── 1. Identity Consistency ──
        if video_frames is not None:
            identity_result = self.identity_metric.evaluate(
                frames=video_frames,
                character_masks=character_masks,
                crop_bboxes=crop_bboxes,
            )
            result.identity_consistency = identity_result['identity_consistency']
            result.min_consistency = identity_result['min_consistency']
            result.std_consistency = identity_result['std_consistency']

        # ── 2. Temporal Coherence ──
        warping_result = None
        smoothness_result = None

        if video_frames is not None:
            warping_result = self.temporal_metric.compute_warping_error(
                video_frames)
            result.warping_error = warping_result['warping_error']

        if motion_params is not None:
            smoothness_result = self.temporal_metric.compute_pose_smoothness(
                motion_params, mode='acceleration'
            )
            result.pose_acceleration = smoothness_result['pose_smoothness_acceleration']
            result.pose_velocity = smoothness_result.get(
                'pose_smoothness_velocity')

        # ── 3. Background Diversity (FID) ──
        if background_frames is not None and real_background_frames is not None:
            fid_result = self.fid_metric.evaluate(
                generated_backgrounds=background_frames,
                real_backgrounds=real_background_frames,
            )
            result.fid = fid_result['fid']

        if background_frames is not None:
            lpips_result = self.lpips_metric.evaluate(background_frames)
            result.lpips_diversity = lpips_result.get('lpips_diversity', -1)

        # Meta
        result.compute_time = time.time() - start_time
        result.timestamp = datetime.now().isoformat()

        return result

    def ablation_study(
        self,
        video_frames_list: List[torch.Tensor],
        labels: List[str],
        flops_list: Optional[List[float]] = None,
    ) -> Dict[str, list]:
        """
        Run evaluation on multiple variants for ablation study.

        Args:
            video_frames_list: list of (N, 3, H, W) tensors for each variant
            labels: names for each variant
            flops_list: computational cost for each variant

        Returns:
            dict with metrics per variant
        """
        results = {
            'labels': labels,
            'identity_consistency': [],
            'warping_error': [],
            'flops': flops_list or [],
        }

        for frames in video_frames_list:
            ident = self.identity_metric.evaluate(frames)
            temp = self.temporal_metric.compute_warping_error(frames)
            results['identity_consistency'].append(
                ident['identity_consistency'])
            results['warping_error'].append(temp['warping_error'])

        return results


# ──────────────────────────────────────────────────────────────
#  Convenience Functions
# ──────────────────────────────────────────────────────────────

def evaluate_generated_video(
    video_path: str = None,
    video_frames: torch.Tensor = None,
    motion_params: torch.Tensor = None,
    output_json: str = None,
    device: str = None,
) -> EvaluationResult:
    """
    Quick evaluation of a generated video.

    Args:
        video_path: path to video file (alternative to frames tensor)
        video_frames: (N, 3, H, W) tensor
        motion_params: (N, 75) SMPL parameters
        output_json: path to save JSON results

    Returns:
        EvaluationResult
    """
    if video_path is not None:
        # Load video frames
        from torchvision.io import read_video
        video_frames, _, _ = read_video(video_path, pts_unit='sec')
        video_frames = video_frames.permute(0, 3, 1, 2).float() / 255.0

    evaluator = MetricsEvaluator(device=device)
    result = evaluator.evaluate_all(
        video_frames=video_frames,
        motion_params=motion_params,
    )

    print(result.summary())

    if output_json:
        result.to_json(output_json)

    return result
