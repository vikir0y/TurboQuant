"""
Step 4: PolarQuant Encoder / Decoder

Combines the three primitives (preconditioning, polar transform, codebook)
into a complete quantization pipeline.

ENCODE PIPELINE:
  raw key k  -->  rotate (R*k)  -->  polar transform  -->  quantize angles
                                                            + store radius as fp16

DECODE PIPELINE:
  angle indices + radius  -->  look up centroids  -->  inverse polar  -->  inverse rotate

The encode output is a compact representation:
  - Per group of 16 coordinates: 46 bits of angle indices + 16 bits radius = 62 bits
  - Effective rate: 62/16 = 3.875 bits per coordinate (vs 16 bits for fp16)

This module also exposes the dequantized vector in the ROTATED space,
which is needed by Step 7 (residual computation) — the residual is computed
in rotated space before PolarQuant's inverse rotation is applied.

Reference: PolarQuant paper, Algorithm 1
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, NamedTuple

from core.random_precondition import RandomPreconditioner
from core.polar_transform import PolarTransform
from core.codebook import AngleCodebook


class PolarQuantEncoded(NamedTuple):
    """
    The compact representation produced by PolarQuant encoding.

    Fields:
        angle_indices: List of L integer tensors, one per level.
                       angle_indices[ell] has shape [..., d / 2^(ell+1)]
                       and contains indices into the level-ell codebook.
        radius:        Float tensor of shape [..., d / group_size].
                       The L2 norm of each coordinate group, stored in fp16.
    """
    angle_indices: List[torch.Tensor]
    radius: torch.Tensor


class PolarQuantizer(nn.Module):
    """
    Full PolarQuant quantize / dequantize module.

    This is the first stage of our cascade. It provides high-quality
    MSE-optimal compression but introduces bias in inner product estimation.
    The bias will be corrected by QJL on the residual (Steps 5+7).

    Usage:
        pq = PolarQuantizer(head_dim=128)

        # Encode: returns compact representation
        encoded = pq.encode(key_vectors)

        # Decode: returns approximate vectors in original space
        key_approx = pq.decode(encoded)

        # Decode in rotated space (needed for residual computation)
        key_approx_rotated = pq.decode_rotated(encoded)
    """

    def __init__(
        self,
        dim: int,
        num_levels: int = 4,
        bits_per_level: Optional[List[int]] = None,
        use_preconditioning: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            dim: Embedding dimension (= head_dim).
            num_levels: Polar transform recursion depth.
            bits_per_level: Quantization bits per level.
            use_preconditioning: Whether to apply random rotation.
            seed: Random seed for rotation matrix and codebooks.
        """
        super().__init__()
        self.dim = dim
        self.num_levels = num_levels
        self.bits_per_level = bits_per_level or [4, 2, 2, 2]
        self.use_preconditioning = use_preconditioning

        # Sub-modules
        self.polar = PolarTransform(num_levels=num_levels)

        if use_preconditioning:
            self.preconditioner = RandomPreconditioner(dim=dim, seed=seed)
        else:
            self.preconditioner = None

        # Codebook is not an nn.Module — it's a utility with torch tensors.
        # We build it at init and move it to device as needed.
        self.codebook = AngleCodebook(
            num_levels=num_levels,
            bits_per_level=self.bits_per_level,
            seed=seed + 1000,  # different seed from rotation matrix
        )

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        """Apply preconditioning rotation if enabled."""
        if self.preconditioner is not None:
            return self.preconditioner.forward(x)
        return x

    def _unrotate(self, y: torch.Tensor) -> torch.Tensor:
        """Apply inverse rotation if preconditioning is enabled."""
        if self.preconditioner is not None:
            return self.preconditioner.inverse(y)
        return y

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> PolarQuantEncoded:
        """
        Quantize vectors into the compact polar representation.

        Args:
            x: Input vectors, shape [..., dim]. Typically [seq_len, dim]
               or [batch, num_heads, seq_len, dim].

        Returns:
            PolarQuantEncoded containing angle indices and radius.
        """
        # Move codebook to the right device (lazy)
        self.codebook.to(x.device)

        # Step 1: Rotate into quantization-friendly space
        x_rot = self._rotate(x)

        # Step 2: Convert to polar coordinates
        radius, angles = self.polar.to_polar(x_rot)

        # Step 3: Quantize each angle to its nearest codebook centroid
        angle_indices = []
        for level in range(self.num_levels):
            idx = self.codebook.quantize(angles[level], level=level)
            angle_indices.append(idx)

        # Store radius in fp16 to save memory
        radius_fp16 = radius.half()

        return PolarQuantEncoded(
            angle_indices=angle_indices,
            radius=radius_fp16,
        )

    @torch.no_grad()
    def decode(self, encoded: PolarQuantEncoded) -> torch.Tensor:
        """
        Reconstruct approximate vectors in the ORIGINAL coordinate space.

        Args:
            encoded: Output of encode().

        Returns:
            Approximate vectors, shape [..., dim], in original space.
        """
        x_rot_approx = self.decode_rotated(encoded)
        return self._unrotate(x_rot_approx)

    @torch.no_grad()
    def decode_rotated(self, encoded: PolarQuantEncoded) -> torch.Tensor:
        """
        Reconstruct approximate vectors in the ROTATED coordinate space.

        This is needed by the cascade: the residual r = x_rot - x_rot_approx
        must be computed in rotated space so that QJL can operate on it
        before the inverse rotation is applied.

        Args:
            encoded: Output of encode().

        Returns:
            Approximate vectors in rotated space, shape [..., dim].
        """
        # Look up centroid values for each quantized angle
        angles_approx = []
        for level in range(self.num_levels):
            angle_vals = self.codebook.dequantize(
                encoded.angle_indices[level], level=level
            )
            angles_approx.append(angle_vals)

        # Convert radius back to float32 for the inverse transform
        radius = encoded.radius.float()

        # Inverse polar transform: angles + radius -> Cartesian (in rotated space)
        x_rot_approx = self.polar.to_cartesian(radius, angles_approx)
        return x_rot_approx

    @torch.no_grad()
    def compute_mse(self, x: torch.Tensor) -> float:
        """
        Measure end-to-end MSE: ||x - decode(encode(x))||^2 / num_elements.

        Args:
            x: Test vectors, shape [..., dim].

        Returns:
            Per-element MSE.
        """
        encoded = self.encode(x)
        x_hat = self.decode(encoded)
        mse = ((x - x_hat) ** 2).sum() / x.numel()
        return mse.item()

    @property
    def bits_per_coord(self) -> float:
        """Effective bits per coordinate including radius overhead."""
        gs = self.polar.group_size
        angle_bits = sum(
            (gs // (2 ** ell)) * b
            for ell, b in enumerate(self.bits_per_level, start=1)
        )
        return (16 + angle_bits) / gs

    def to(self, *args, **kwargs):
        """Override to also move codebook tensors."""
        result = super().to(*args, **kwargs)
        # Infer device from the rotation matrix if it exists
        if self.preconditioner is not None:
            device = self.preconditioner.R.device
            self.codebook.to(device)
        return result
