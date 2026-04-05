"""
Step 2: Recursive Polar Transform

Converts vectors from Cartesian coordinates to polar coordinates and back.
This is the mathematical heart of PolarQuant.

HOW IT WORKS (Definition 1, PolarQuant paper):

Given a d-dimensional vector x, the transform works in log2(d) levels:

  Level 1: Take pairs (x1,x2), (x3,x4), ..., (x_{d-1}, x_d)
           Each pair -> (radius, angle) via atan2
           Produces d/2 angles in [0, 2*pi) and d/2 radii

  Level 2: Take the d/2 radii, pair them up
           Each pair -> (radius, angle) via atan2
           Produces d/4 angles in [0, pi/2] and d/4 radii

  Level 3: Same on d/4 radii -> d/8 angles + d/8 radii
  ...
  Level L: Final level -> 1 angle + 1 radius (the global norm)

In practice we stop at L=4 levels, processing groups of 16 coordinates.
Each group of 16 produces:
  - 8 angles at level 1  (range [0, 2*pi))
  - 4 angles at level 2  (range [0, pi/2])
  - 2 angles at level 3  (range [0, pi/2])
  - 1 angle  at level 4  (range [0, pi/2])
  - 1 radius             (stored as fp16)
  Total: 15 angles + 1 radius per 16 coordinates

CRITICAL DETAIL — ANGLE RANGES:
  Level 1 uses full atan2 on raw coordinates that can be negative -> [0, 2*pi)
  Levels 2+ use atan2 on RADII which are always non-negative    -> [0, pi/2]
  Getting this wrong is the #1 implementation bug.

Reference: PolarQuant paper, Definition 1 and Figure 1
Reference: Algorithm 1, "Procedure Polar" and "Procedure DeQuant"
"""

import torch
import math
from typing import List, Tuple


class PolarTransform:
    """
    Recursive Cartesian <-> Polar coordinate transform.

    This is implemented as a pure function class (no nn.Module, no parameters).
    It's purely mathematical — no learned or random components.

    The transform is applied independently to non-overlapping groups of
    `group_size` coordinates within each vector. For group_size=16 and
    head_dim=128, there are 8 independent groups per head.
    """

    def __init__(self, num_levels: int = 4):
        """
        Args:
            num_levels: Number of recursive levels (L). group_size = 2^L.
                        Paper uses L=4 (group_size=16).
        """
        self.num_levels = num_levels
        self.group_size = 2 ** num_levels

    def to_polar(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Convert Cartesian coordinates to polar (radius + angles).

        This implements "Procedure Polar" from Algorithm 1 in the paper.

        Args:
            x: Input tensor, shape [..., d] where d is divisible by group_size.
               The last dimension is the coordinate dimension.

        Returns:
            radius: The final radius per group, shape [..., d / group_size].
                    This is the L2 norm of each group of coordinates.
            angles: List of L tensors, one per level:
                    angles[0]: shape [..., d/2]   — level 1, range [0, 2*pi)
                    angles[1]: shape [..., d/4]   — level 2, range [0, pi/2]
                    angles[2]: shape [..., d/8]   — level 3, range [0, pi/2]
                    angles[3]: shape [..., d/16]  — level 4, range [0, pi/2]
        """
        # ---- Validate input ----
        d = x.shape[-1]
        assert d % self.group_size == 0, (
            f"Last dimension {d} must be divisible by group_size {self.group_size}"
        )

        angles = []

        # r^(0) = x  (the initial "radii" are just the raw coordinates)
        r = x

        for level in range(self.num_levels):
            # Current r has shape [..., current_dim]
            # Reshape to pair up adjacent elements: [..., current_dim/2, 2]
            current_dim = r.shape[-1]
            r_pairs = r.reshape(*r.shape[:-1], current_dim // 2, 2)

            # Split into the two elements of each pair
            r_even = r_pairs[..., 0]  # r^(ell-1)_{2j-1} in paper notation
            r_odd = r_pairs[..., 1]   # r^(ell-1)_{2j}   in paper notation

            # ---- Compute angles ----
            if level == 0:
                # Level 1: raw coordinates can be negative.
                # Use atan2 to get angles in [0, 2*pi).
                # atan2 returns [-pi, pi], so we shift negative values by +2*pi.
                psi = torch.atan2(r_odd, r_even)  # shape [..., d/2]
                psi = psi % (2 * math.pi)  # map to [0, 2*pi)
            else:
                # Levels 2+: inputs are radii (non-negative).
                # atan2 of two non-negative values gives [0, pi/2].
                # We add a tiny epsilon to avoid atan2(0,0) = 0 ambiguity.
                psi = torch.atan2(r_odd, r_even + 1e-10)  # shape [..., d/2^level]

            angles.append(psi)

            # ---- Compute new radii ----
            # r^(ell)_j = sqrt(r^(ell-1)_{2j-1}^2 + r^(ell-1)_{2j}^2)
            r_new = torch.sqrt(r_even ** 2 + r_odd ** 2)
            r = r_new

        # After all levels, r has shape [..., d / group_size] — one radius per group
        radius = r
        return radius, angles

    def to_cartesian(
        self,
        radius: torch.Tensor,
        angles: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Convert polar coordinates back to Cartesian.

        This implements "Procedure DeQuant" from Algorithm 1 in the paper.
        It works top-down: starts from the single radius per group and
        recursively expands using cos/sin of the stored angles.

        Args:
            radius: Shape [..., d / group_size]. One radius per group.
            angles: List of L tensors (same structure as to_polar output).

        Returns:
            Reconstructed vector, shape [..., d].
        """
        # Start from the top-level radius
        r = radius  # shape [..., d / group_size]

        # Work backwards from the highest level down to level 1
        for level in range(self.num_levels - 1, -1, -1):
            psi = angles[level]  # shape [..., d / 2^(level+1)]

            # Each radius r_j expands into two values:
            #   r^(ell-1)_{2j-1} = r^(ell)_j * cos(psi^(ell)_j)
            #   r^(ell-1)_{2j}   = r^(ell)_j * sin(psi^(ell)_j)
            r_even = r * torch.cos(psi)
            r_odd = r * torch.sin(psi)

            # Interleave r_even and r_odd to form the expanded r
            # Stack along a new last dimension, then flatten
            r = torch.stack([r_even, r_odd], dim=-1)  # [..., n, 2]
            r = r.reshape(*r.shape[:-2], -1)  # [..., 2*n]

        # After all levels expanded, r has shape [..., d]
        return r

    @torch.no_grad()
    def verify_roundtrip(
        self, x: torch.Tensor, atol: float = 1e-5
    ) -> dict:
        """
        Test that to_polar -> to_cartesian recovers the original vector.

        Args:
            x: Test tensor of shape [..., d].
            atol: Absolute tolerance for the reconstruction error.

        Returns:
            Dict with max_error and whether the test passed.
        """
        radius, angles = self.to_polar(x)
        x_reconstructed = self.to_cartesian(radius, angles)
        max_err = (x - x_reconstructed).abs().max().item()
        return {
            "max_reconstruction_error": max_err,
            "passed": max_err < atol,
        }
