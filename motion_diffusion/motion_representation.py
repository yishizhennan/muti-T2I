"""
SMPL Motion Representation Utilities

Handles conversion between different rotation representations,
motion normalization, and SMPL parameter manipulation.

Representation per frame (75-dim):
  - global_orient:   3  (axis-angle)
  - body_pose:      69  (23 body joints × 3 axis-angle)
  - transl:          3  (global translation)
"""

import numpy as np
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────
#  Rotation Conversions
# ──────────────────────────────────────────────────────────────

def axis_angle_to_rotation_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert axis-angle to rotation matrix using Rodrigues' formula.

    Args:
        axis_angle: (..., 3) tensor of axis-angle vectors

    Returns:
        rotation_matrix: (..., 3, 3) rotation matrices
    """
    shape = axis_angle.shape[:-1]
    axis_angle = axis_angle.reshape(-1, 3)

    angle = torch.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / (angle + 1e-8)

    # Skew-symmetric matrix K
    K = torch.zeros(axis.shape[0], 3, 3,
                    device=axis_angle.device, dtype=axis_angle.dtype)
    K[:, 0, 1] = -axis[:, 2]
    K[:, 0, 2] = axis[:, 1]
    K[:, 1, 0] = axis[:, 2]
    K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]
    K[:, 2, 1] = axis[:, 0]

    # Rodrigues: R = I + sin(θ)K + (1-cos(θ))K²
    I = torch.eye(3, device=axis_angle.device,
                  dtype=axis_angle.dtype).unsqueeze(0)
    sin_angle = torch.sin(angle).unsqueeze(-1)
    cos_angle = torch.cos(angle).unsqueeze(-1)

    R = I + sin_angle * K + (1 - cos_angle) * torch.bmm(K, K)

    return R.reshape(*shape, 3, 3)


def rotation_matrix_to_6d(rotmat: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to 6D rotation representation.
    Takes first two columns of the rotation matrix.

    Args:
        rotmat: (..., 3, 3)

    Returns:
        rot6d: (..., 6)
    """
    return rotmat[..., :2].reshape(*rotmat.shape[:-2], 6)


def rotation_6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation back to rotation matrix (Gram-Schmidt).

    Args:
        rot6d: (..., 6)

    Returns:
        rotmat: (..., 3, 3)
    """
    shape = rot6d.shape[:-1]
    rot6d = rot6d.reshape(-1, 6)

    a1 = rot6d[:, :3]
    a2 = rot6d[:, 3:6]

    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    rotmat = torch.stack([b1, b2, b3], dim=-1)
    return rotmat.reshape(*shape, 3, 3)


def axis_angle_to_6d(axis_angle: torch.Tensor) -> torch.Tensor:
    """axis-angle → rotation matrix → 6D representation."""
    rotmat = axis_angle_to_rotation_matrix(axis_angle)
    return rotation_matrix_to_6d(rotmat)


def rotation_6d_to_axis_angle(rot6d: torch.Tensor) -> torch.Tensor:
    """6D → rotation matrix → axis-angle."""
    rotmat = rotation_6d_to_matrix(rot6d)
    return rotation_matrix_to_axis_angle(rotmat)


def rotation_matrix_to_axis_angle(rotmat: torch.Tensor) -> torch.Tensor:
    """Rotation matrix to axis-angle (inverse Rodrigues)."""
    shape = rotmat.shape[:-2]
    rotmat = rotmat.reshape(-1, 3, 3)

    # cos θ = (trace(R) - 1) / 2
    trace = rotmat[:, 0, 0] + rotmat[:, 1, 1] + rotmat[:, 2, 2]
    cos_theta = torch.clamp((trace - 1) / 2, -1, 1)
    theta = torch.acos(cos_theta)

    # sin θ * axis = skew-symmetric part
    axis = torch.stack([
        rotmat[:, 2, 1] - rotmat[:, 1, 2],
        rotmat[:, 0, 2] - rotmat[:, 2, 0],
        rotmat[:, 1, 0] - rotmat[:, 0, 1],
    ], dim=-1)

    sin_theta = torch.sin(theta)
    # Handle θ ≈ 0 case
    small_angle = theta < 1e-6
    axis = torch.where(
        small_angle.unsqueeze(-1),
        0.5 * axis,
        axis / (2 * sin_theta.unsqueeze(-1) + 1e-8)
    )

    axis_angle = axis * theta.unsqueeze(-1)
    return axis_angle.reshape(*shape, 3)


# ──────────────────────────────────────────────────────────────
#  Motion Processing
# ──────────────────────────────────────────────────────────────

class SMPLMotionProcessor:
    """
    Process SMPL motion sequences: normalization, conversion, statistical tracking.

    Motion tensor shape: (batch, seq_len, 75) where 75 = 3 + 69 + 3
    """

    def __init__(self, mean: np.ndarray = None, std: np.ndarray = None):
        """
        Args:
            mean: (75,) mean of training data
            std: (75,) std of training data
        """
        self.mean = mean
        self.std = std

    def normalize(self, motion: torch.Tensor) -> torch.Tensor:
        """Z-score normalize motion sequence."""
        if self.mean is not None and self.std is not None:
            mean = torch.tensor(
                self.mean, device=motion.device, dtype=motion.dtype)
            std = torch.tensor(
                self.std, device=motion.device, dtype=motion.dtype)
            return (motion - mean) / (std + 1e-8)
        return motion

    def unnormalize(self, motion: torch.Tensor) -> torch.Tensor:
        """Reverse Z-score normalization."""
        if self.mean is not None and self.std is not None:
            mean = torch.tensor(
                self.mean, device=motion.device, dtype=motion.dtype)
            std = torch.tensor(
                self.std, device=motion.device, dtype=motion.dtype)
            return motion * (std + 1e-8) + mean
        return motion

    def compute_statistics(self, motions: np.ndarray):
        """
        Compute mean and std from motion data.

        Args:
            motions: (N, seq_len, 75) numpy array of training motions
        """
        self.mean = motions.mean(axis=(0, 1))
        self.std = motions.std(axis=(0, 1))
        return self.mean, self.std

    def split_parameters(self, motion: torch.Tensor):
        """
        Split motion tensor into components.

        Args:
            motion: (..., 75) motion parameters

        Returns:
            global_orient: (..., 3)
            body_pose: (..., 69)
            transl: (..., 3)
        """
        return motion[..., :3], motion[..., 3:72], motion[..., 72:75]

    def compose_parameters(
        self,
        global_orient: torch.Tensor,
        body_pose: torch.Tensor,
        transl: torch.Tensor
    ) -> torch.Tensor:
        """Compose motion parameters back into single tensor."""
        return torch.cat([global_orient, body_pose, transl], dim=-1)


def smooth_motion(motion: torch.Tensor, window_size: int = 5) -> torch.Tensor:
    """
    Apply temporal smoothing to a motion sequence.

    Args:
        motion: (seq_len, dim) or (batch, seq_len, dim)
        window_size: smoothing window size

    Returns:
        smoothed motion
    """
    was_2d = motion.dim() == 2
    if was_2d:
        motion = motion.unsqueeze(0)

    B, T, D = motion.shape
    # Reflection padding for boundary handling
    pad = window_size // 2
    motion_padded = F.pad(motion.permute(0, 2, 1), (pad, pad), mode='reflect')
    motion_padded = motion_padded.permute(0, 2, 1)

    # Apply average smoothing kernel
    kernel = torch.ones(1, 1, window_size, device=motion.device) / window_size
    # Use 1D convolution along time axis
    motion_flat = motion_padded.reshape(B * D, 1, -1)
    smoothed = F.conv1d(motion_flat, kernel, padding=0)
    smoothed = smoothed.reshape(B, D, -1).permute(0, 2, 1)

    if was_2d:
        smoothed = smoothed.squeeze(0)

    return smoothed


def interpolate_motion(
    motion: torch.Tensor,
    target_length: int,
    mode: str = 'linear'
) -> torch.Tensor:
    """
    Interpolate motion sequence to target length.

    Args:
        motion: (seq_len, dim) or (batch, seq_len, dim)
        target_length: desired sequence length
        mode: interpolation mode

    Returns:
        interpolated motion: (target_length, dim) or (batch, target_length, dim)
    """
    was_2d = motion.dim() == 2
    if was_2d:
        motion = motion.unsqueeze(0)

    result = F.interpolate(
        motion.permute(0, 2, 1),
        size=target_length,
        mode=mode,
        align_corners=True if mode == 'linear' else None
    ).permute(0, 2, 1)

    if was_2d:
        result = result.squeeze(0)
    return result
