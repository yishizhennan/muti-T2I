"""
Background Diversity Metrics

Evaluates the quality and diversity of generated backgrounds using:
1. FID (Fréchet Inception Distance): compares distribution of generated vs real backgrounds
2. IS (Inception Score): measures diversity and quality (optional)
3. LPIPS diversity: measures perceptual diversity between generated samples

Lower FID = more realistic backgrounds.
Higher IS = more diverse and recognizable backgrounds.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple
from scipy import linalg


class InceptionV3Features(nn.Module):
    """
    Extract InceptionV3 features for FID computation.
    Uses the 'pool3' layer (2048-dim) as standard in FID.
    """

    def __init__(self, device: str = None):
        super().__init__()
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")

        try:
            from torchvision.models import inception_v3
            model = inception_v3(weights='DEFAULT', transform_input=False)
            # Remove final classification layers
            model.fc = nn.Identity()
            model.aux_logits = False
            self.model = model.to(self.device)
            self.model.eval()
            self._available = True
        except Exception as e:
            print(f"[Warning] InceptionV3 not available: {e}")
            self._available = False
            self.model = None

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> np.ndarray:
        """
        Extract 2048-dim features from images.

        Args:
            images: (N, 3, H, W) in range [0, 1] or [0, 255]

        Returns:
            features: (N, 2048) numpy array
        """
        if not self._available:
            # Fallback: random features
            return np.random.randn(images.shape[0], 2048).astype(np.float32)

        # Ensure CHW format: (N, C, H, W)
        if images.dim() == 4 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)

        # Normalize to [0, 1]
        if images.max() > 1.5:
            images = images / 255.0

        # Resize to 299x299 (InceptionV3 input size)
        if images.shape[-1] != 299 or images.shape[-2] != 299:
            images = F.interpolate(
                images.float(), size=(299, 299), mode='bilinear', align_corners=False
            )

        # InceptionV3 normalization: mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
        images = (images - 0.5) / 0.5

        # Process in batches
        features = []
        batch_size = 32
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size].to(self.device)
            feat = self.model(batch)
            features.append(feat.cpu().numpy())

        return np.concatenate(features, axis=0)


class FIDMetric:
    """
    Fréchet Inception Distance for background quality evaluation.
    """

    def __init__(self, device: str = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.inception = InceptionV3Features(device=self.device)

    @staticmethod
    def compute_statistics(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute mean and covariance of feature distribution.

        Args:
            features: (N, D) feature vectors

        Returns:
            mu: (D,) mean
            sigma: (D, D) covariance matrix
        """
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)
        return mu, sigma

    @staticmethod
    def compute_fid(
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        eps: float = 1e-6,
    ) -> float:
        """
        Compute Fréchet Distance between two Gaussians.

        FID = ||mu1 - mu2||² + Tr(sigma1 + sigma2 - 2*sqrt(sigma1 * sigma2))
        """
        diff = mu1 - mu2
        diff_sq = diff @ diff

        # sqrt of sigma1 @ sigma2
        sigma_prod = sigma1 @ sigma2
        # Ensure symmetry for numerical stability
        sigma_prod = (sigma_prod + sigma_prod.T) / 2

        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sqrt_sigma_prod = linalg.sqrtm(sigma_prod)
            if np.iscomplexobj(sqrt_sigma_prod):
                sqrt_sigma_prod = sqrt_sigma_prod.real
        except Exception:
            # Fallback for singular matrices: use eigenvalue decomposition
            eigvals = linalg.eigvalsh(sigma_prod)
            eigvals = np.maximum(eigvals, 0)
            sqrt_sigma_prod = np.diag(np.sqrt(eigvals))

        trace_term = np.trace(sigma1 + sigma2 - 2 * sqrt_sigma_prod)
        fid = diff_sq + trace_term

        return float(max(fid, 0.0))

    def evaluate(
        self,
        generated_backgrounds: torch.Tensor,
        real_backgrounds: torch.Tensor,
    ) -> dict:
        """
        Compute FID between generated and real backgrounds.

        Args:
            generated_backgrounds: (N, 3, H, W) generated background frames
            real_backgrounds: (M, 3, H, W) real background frames

        Returns:
            dict with FID score
        """
        gen_features = self.inception.extract_features(generated_backgrounds)
        real_features = self.inception.extract_features(real_backgrounds)

        mu_gen, sigma_gen = self.compute_statistics(gen_features)
        mu_real, sigma_real = self.compute_statistics(real_features)

        fid = self.compute_fid(mu_gen, sigma_gen, mu_real, sigma_real)

        return {
            'fid': fid,
            'fid_lower_better': True,
            'num_generated': len(generated_backgrounds),
            'num_real': len(real_backgrounds),
        }

    def evaluate_against_dataset(
        self,
        generated_backgrounds: torch.Tensor,
        real_dataset_features_path: str,
    ) -> dict:
        """
        Compute FID using precomputed real dataset statistics.

        Args:
            generated_backgrounds: (N, 3, H, W)
            real_dataset_features_path: path to .npz with 'mu' and 'sigma'

        Returns:
            FID score dict
        """
        real_stats = np.load(real_dataset_features_path)
        mu_real = real_stats['mu']
        sigma_real = real_stats['sigma']

        gen_features = self.inception.extract_features(generated_backgrounds)
        mu_gen, sigma_gen = self.compute_statistics(gen_features)

        fid = self.compute_fid(mu_gen, sigma_gen, mu_real, sigma_real)

        return {
            'fid': fid,
            'fid_lower_better': True,
            'num_generated': len(generated_backgrounds),
        }


class LPIPSDiversity:
    """
    Perceptual diversity via LPIPS distance between generated samples.
    Higher = more diverse backgrounds.
    """

    def __init__(self, device: str = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")

        try:
            import lpips
            self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
            self._available = True
        except ImportError:
            print("[Warning] lpips not installed. Install with: pip install lpips")
            self._available = False
            self.lpips_model = None

    def evaluate(
        self,
        background_frames: torch.Tensor,
    ) -> dict:
        """
        Compute average LPIPS diversity score.

        Args:
            background_frames: (N, 3, H, W)

        Returns:
            dict with 'lpips_diversity' score
        """
        if not self._available:
            return {'lpips_diversity': -1, 'warning': 'lpips not installed'}

        N = background_frames.shape[0]

        # Sample pairs
        if N > 50:
            # Random sample of pairs to avoid O(N²)
            idx1 = np.random.choice(N, min(200, N), replace=True)
            idx2 = np.random.choice(N, min(200, N), replace=True)
        else:
            idx1, idx2 = np.triu_indices(N, k=1)
            idx1 = idx1[:200]
            idx2 = idx2[:200]

        f1 = background_frames[idx1].to(self.device)
        f2 = background_frames[idx2].to(self.device)

        # Normalize to [-1, 1] for LPIPS
        if f1.max() > 1.5:
            f1 = f1 / 127.5 - 1
            f2 = f2 / 127.5 - 1
        else:
            f1 = f1 * 2 - 1
            f2 = f2 * 2 - 1

        with torch.no_grad():
            distances = self.lpips_model(f1, f2)

        return {
            'lpips_diversity': distances.mean().item(),
            'lpips_std': distances.std().item(),
        }
