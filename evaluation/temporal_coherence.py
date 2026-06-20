"""
Temporal Coherence Metrics

Evaluates temporal smoothness of generated videos through:
1. Optical Flow Warping Error: measures pixel-level consistency between frames
2. Pose Smoothness: measures smoothness of SMPL pose parameters
3. Motion Jitter: frequency-domain analysis of motion

Lower scores = better temporal coherence.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class TemporalCoherenceMetric:
    """
    Evaluate temporal coherence of generated videos.

    Combines pixel-level (optical flow) and parameter-level (pose) coherence.
    """

    def __init__(self, device: str = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")

    # ── Optical Flow Warping Error ────────────────────────────

    @staticmethod
    def compute_optical_flow(
        frame1: torch.Tensor,
        frame2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute dense optical flow between two frames using Farnebäck method.

        Args:
            frame1: (H, W) or (H, W, 3) grayscale or RGB frame
            frame2: (H, W) or (H, W, 3) second frame

        Returns:
            flow: (H, W, 2) optical flow (dx, dy)
        """
        # Convert to grayscale if needed
        if frame1.dim() == 3:
            if frame1.shape[0] == 3:  # CHW format: (3, H, W)
                gray1 = 0.299 * frame1[0] + 0.587 * \
                    frame1[1] + 0.114 * frame1[2]
                gray2 = 0.299 * frame2[0] + 0.587 * \
                    frame2[1] + 0.114 * frame2[2]
            elif frame1.shape[-1] == 3:  # HWC format: (H, W, 3)
                gray1 = 0.299 * frame1[..., 0] + 0.587 * \
                    frame1[..., 1] + 0.114 * frame1[..., 2]
                gray2 = 0.299 * frame2[..., 0] + 0.587 * \
                    frame2[..., 1] + 0.114 * frame2[..., 2]
            else:
                # Already grayscale (H, W) or (1, H, W)
                gray1 = frame1.squeeze(0) if frame1.shape[0] == 1 else frame1
                gray2 = frame2.squeeze(0) if frame2.shape[0] == 1 else frame2
        elif frame1.dim() == 2:
            gray1, gray2 = frame1, frame2
        else:
            raise ValueError(
                f"Expected 2D (H,W) or 3D (C,H,W) or (H,W,C) frame, "
                f"got shape {frame1.shape}"
            )

        # Simple gradient-based flow estimation (Farnebäck approximation)
        # Use Sobel gradients for a lightweight estimation
        gray1 = gray1.float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        gray2 = gray2.float().unsqueeze(0).unsqueeze(0)

        # Sobel kernels
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.],
                          [-1., 0., 1.]], device=gray1.device).view(1, 1, 3, 3)
        ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.],
                          [1., 2., 1.]], device=gray1.device).view(1, 1, 3, 3)

        # Gradients
        Ix1 = F.conv2d(gray1, kx, padding=1)
        Iy1 = F.conv2d(gray1, ky, padding=1)
        It = gray2 - gray1

        # Lucas-Kanade style flow estimation (simplified)
        # For each pixel, solve A^T A d = A^T b
        # Use local averaging with Gaussian kernel
        window_size = 9
        kernel = torch.ones(1, 1, window_size, window_size,
                            device=gray1.device) / (window_size ** 2)

        A11 = F.conv2d(Ix1 * Ix1, kernel, padding=window_size // 2)
        A12 = F.conv2d(Ix1 * Iy1, kernel, padding=window_size // 2)
        A22 = F.conv2d(Iy1 * Iy1, kernel, padding=window_size // 2)
        b1 = -F.conv2d(Ix1 * It, kernel, padding=window_size // 2)
        b2 = -F.conv2d(Iy1 * It, kernel, padding=window_size // 2)

        # Solve 2x2 system
        det = A11 * A22 - A12 * A12
        det = det.clamp(min=1e-6)

        u = (A22 * b1 - A12 * b2) / det
        v = (A11 * b2 - A12 * b1) / det

        flow = torch.cat([u, v], dim=1).squeeze(
            0).permute(1, 2, 0)  # (H, W, 2)
        return flow

    def warp_frame(
        self,
        frame: torch.Tensor,
        flow: torch.Tensor,
    ) -> torch.Tensor:
        """
        Warp frame using optical flow.

        Args:
            frame: (C, H, W) or (H, W, C)
            flow: (H, W, 2)

        Returns:
            warped: same shape as frame
        """
        H, W = flow.shape[:2]
        flow = flow.permute(2, 0, 1).unsqueeze(0)  # (1, 2, H, W)

        # Create sampling grid
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, device=flow.device, dtype=torch.float32),
            torch.arange(W, device=flow.device, dtype=torch.float32),
            indexing='ij',
        )
        grid = torch.stack([x_coords, y_coords], dim=-
                           1).unsqueeze(0)  # (1, H, W, 2)

        # Normalize to [-1, 1] for grid_sample
        grid[..., 0] = 2.0 * (grid[..., 0] + flow[:, 0]) / (W - 1) - 1.0
        grid[..., 1] = 2.0 * (grid[..., 1] + flow[:, 1]) / (H - 1) - 1.0

        # Prepare frame for grid_sample: (B, C, H, W)
        if frame.dim() == 3:
            if frame.shape[0] in [1, 3]:  # CHW
                frame_batch = frame.unsqueeze(0)
            else:  # HWC
                frame_batch = frame.permute(2, 0, 1).unsqueeze(0)
        else:
            frame_batch = frame.unsqueeze(0)

        warped = F.grid_sample(frame_batch, grid, mode='bilinear',
                               padding_mode='border', align_corners=True)

        if frame.dim() == 3:
            if frame.shape[0] in [1, 3]:
                return warped.squeeze(0)
            else:
                return warped.squeeze(0).permute(1, 2, 0)
        return warped.squeeze(0)

    def compute_warping_error(
        self,
        frames: torch.Tensor,
    ) -> dict:
        """
        Compute optical flow warping error for video.

        Error(t) = ||frame_t - warp(frame_{t-1}, flow(frame_t, frame_{t-1}))||_2

        Args:
            frames: (N, C, H, W) video frames

        Returns:
            dict with:
                - 'warping_error': mean warping error
                - 'per_frame_error': (N-1,) errors per frame transition
        """
        N = frames.shape[0]
        errors = []

        for i in range(1, N):
            frame_prev = frames[i - 1]
            frame_curr = frames[i]

            # Compute optical flow
            flow = self.compute_optical_flow(frame_prev, frame_curr)

            # Warp previous frame
            warped = self.warp_frame(frame_prev, flow)

            # Compute L2 error
            if frame_curr.dim() == 3 and frame_curr.shape[0] in [1, 3]:
                warped = warped.to(frame_curr.device)
                error = torch.norm(frame_curr - warped,
                                   p=2).item() / frame_curr.numel()
            else:
                error = torch.norm(
                    frame_curr.float() - warped.float(), p=2).item() / frame_curr.numel()

            errors.append(error)

        return {
            'warping_error': np.mean(errors),
            'per_frame_error': np.array(errors),
            'std_warping_error': np.std(errors),
        }

    # ── Pose Smoothness ───────────────────────────────────────

    def compute_pose_smoothness(
        self,
        motion_params: torch.Tensor,
        mode: str = 'acceleration',
    ) -> dict:
        """
        Compute smoothness of SMPL motion parameters.

        Args:
            motion_params: (T, D) motion parameters (D=75 for SMPL)
                           or dict with 'global_orient', 'body_pose', 'transl'
            mode: 'velocity' (1st derivative) or 'acceleration' (2nd derivative)

        Returns:
            dict with smoothness scores
        """
        if isinstance(motion_params, dict):
            # Concatenate all parameters
            parts = []
            for key in ['global_orient', 'body_pose', 'transl']:
                if key in motion_params:
                    p = motion_params[key]
                    if p.dim() == 3:
                        p = p.squeeze(0)
                    parts.append(p)
            motion_params = torch.cat(parts, dim=-1)

        if motion_params.dim() == 3:
            motion_params = motion_params.squeeze(0)

        T, D = motion_params.shape

        # First derivative (velocity)
        vel = motion_params[1:] - motion_params[:-1]  # (T-1, D)
        vel_norm = torch.norm(vel, dim=-1)

        if mode == 'velocity':
            smoothness = vel_norm.mean().item()
            return {
                'pose_smoothness_velocity': smoothness,
                'per_frame_velocity': vel_norm.cpu().numpy(),
            }

        # Second derivative (acceleration / jerk)
        acc = vel[1:] - vel[:-1]  # (T-2, D)
        acc_norm = torch.norm(acc, dim=-1)

        return {
            'pose_smoothness_acceleration': acc_norm.mean().item(),
            'pose_jerk': acc_norm.mean().item(),  # same as acceleration norm
            'per_frame_acceleration': acc_norm.cpu().numpy(),
            'pose_smoothness_velocity': vel_norm.mean().item(),  # also report velocity
        }

    # ── Full Evaluation ───────────────────────────────────────

    def evaluate(
        self,
        frames: Optional[torch.Tensor] = None,
        motion_params: Optional[torch.Tensor] = None,
        character_masks: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Full temporal coherence evaluation.

        Args:
            frames: (N, C, H, W) video frames (for warping error)
            motion_params: (T, D) SMPL params (for pose smoothness)
            character_masks: (N, H, W) character masks for masked warping

        Returns:
            dict with all temporal coherence metrics
        """
        results = {}

        if frames is not None:
            warping = self.compute_warping_error(frames)
            results.update(warping)

        if motion_params is not None:
            smoothness = self.compute_pose_smoothness(motion_params)
            results.update(smoothness)

        return results


def compute_frame_difference(
    frames: torch.Tensor,
    metric: str = 'mse',
) -> np.ndarray:
    """
    Simple frame-to-frame difference metric.

    Args:
        frames: (N, C, H, W)
        metric: 'mse' or 'ssim'

    Returns:
        differences: (N-1,) array
    """
    N = frames.shape[0]
    diffs = []

    for i in range(1, N):
        prev = frames[i - 1].float()
        curr = frames[i].float()

        if metric == 'mse':
            diff = F.mse_loss(prev, curr).item()
        elif metric == 'ssim':
            # Simplified SSIM-like metric
            mu1 = prev.mean()
            mu2 = curr.mean()
            sig1 = prev.var()
            sig2 = curr.var()
            C = 0.01 ** 2
            diff = (2 * mu1 * mu2 + C) / (mu1 ** 2 + mu2 ** 2 + C)
            diff = 1 - diff.item()  # convert similarity to dissimilarity
        else:
            diff = torch.norm(prev - curr, p=2).item() / prev.numel()

        diffs.append(diff)

    return np.array(diffs)
