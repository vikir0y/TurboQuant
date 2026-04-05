"""
Step 1: Random Preconditioning

Generates a random orthogonal matrix and applies it as a rotation to embedding
vectors. This is the foundational step that makes everything else work.

WHY THIS IS NEEDED:
Raw KV embeddings have unpredictable, data-dependent distributions with outliers.
After multiplying by a random orthogonal matrix:
  - Each coordinate of a unit vector follows a Beta distribution (Lemma 1, TurboQuant)
  - The angles in polar coordinates become concentrated and analytically known
  - No data-dependent normalization (zero-point, scale) is needed
  - Inner products and norms are preserved EXACTLY (not approximately)

The matrix is generated once and shared across all layers, heads, keys, and values.
It is NOT a learned parameter — it's a fixed random rotation.

Reference: PolarQuant paper, Section 2.2 "Random Preconditioning"
Reference: TurboQuant paper, Section 3.1 (Lemma 1)
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class RandomPreconditioner(nn.Module):
    """
    Generates and applies a random orthogonal (rotation) matrix.

    Mathematical guarantee:
        For orthogonal matrix R (where R^T R = I, R^{-1} = R^T):
        - ||Rx||_2 = ||x||_2           (norm preservation)
        - <Rx, Ry> = <x, y>            (inner product preservation)
        - If x is any unit vector, then Rx is uniformly distributed
          on the unit sphere, so each coordinate of Rx follows a
          Beta distribution that concentrates in high dimensions.

    Usage:
        precond = RandomPreconditioner(dim=128)
        y = precond.forward(x)      # rotate into quantization-friendly space
        x_hat = precond.inverse(y)  # rotate back to original space
    """

    def __init__(self, dim: int, seed: Optional[int] = 42):
        """
        Args:
            dim:  Embedding dimension (= head_dim, e.g. 128 for Llama-3).
                  Must match the last dimension of vectors you'll rotate.
            seed: Random seed for reproducibility. Use the SAME seed across
                  encoder and decoder to ensure the same rotation matrix.
        """
        super().__init__()
        self.dim = dim

        # ------------------------------------------------------------------
        # Generate orthogonal matrix via QR decomposition of Gaussian matrix.
        #
        # Why QR and not just a random Gaussian matrix?
        # - Gaussian matrices approximately preserve inner products (JL lemma)
        # - Orthogonal matrices preserve them EXACTLY
        # - PolarQuant paper footnote p.6: "We use random rotation matrices
        #   (square matrices P satisfying P^T P = I), which preserve the norms
        #   and inner products exactly"
        # ------------------------------------------------------------------
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        # Sample d x d matrix with i.i.d. N(0,1) entries
        gaussian = torch.randn(dim, dim, generator=generator)

        # QR decomposition: gaussian = Q @ R where Q is orthogonal
        # $R (Upper Triangular Matrix): This matrix contains the "leftovers" 
        # (the stretching and scaling factors). we just needed it to extract Q
        Q, R = torch.linalg.qr(gaussian)

        # Resolve sign ambiguity: multiply columns of Q by sign of diagonal of R.
        # This ensures the decomposition is unique (Haar measure on O(d)).
        # Without this, two different seeds could give "equivalent" rotations
        # that differ only by column sign flips.

        #Because it's not unique, different hardware backends 
        # (like an NVIDIA GPU using cuSOLVER vs. a laptop CPU using LAPACK) 
        # will arbitrarily choose different +/- signs for the columns of Q
        diag_sign = torch.sign(torch.diag(R))
        Q = Q * diag_sign.unsqueeze(0)  # broadcast multiply across rows

        # Register as buffer: moves with .to(device), saved in state_dict,
        # but not treated as a trainable parameter.
        self.register_buffer("R", Q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate vectors into the quantization-friendly space.

        Args:
            x: Tensor of shape [..., dim]. The last dimension must equal self.dim.
               Can be any batch shape: [seq_len, dim], [batch, heads, seq, dim], etc.

        Returns:
            Rotated tensor y = x @ R^T, same shape as input.
            Each coordinate of y (for unit-norm x) follows a Beta distribution.
        """
        return x @ self.R.T

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """
        Rotate back to the original embedding space.

        Since R is orthogonal: R^{-1} = R^T, so inverse is y @ R.

        Args:
            y: Tensor in rotated space, shape [..., dim].

        Returns:
            Tensor in original space, x = y @ R.
        """
        return y @ self.R

    @torch.no_grad()
    def verify(self, num_tests: int = 1000) -> dict:
        """
        Sanity checks that the rotation matrix is valid.

        Returns dict with:
            - orthogonality_error: ||R^T R - I||_F  (should be ~1e-6)
            - norm_preservation_error: max |  ||Rx|| - ||x||  | over test vectors
            - ip_preservation_error: max | <Rx,Ry> - <x,y> | over test vector pairs
        """
        device = self.R.device
        I = torch.eye(self.dim, device=device)

        # Check R^T R = I
        ortho_err = torch.norm(self.R.T @ self.R - I).item()

        # Check norm preservation on random vectors
        x = torch.randn(num_tests, self.dim, device=device)
        y = self.forward(x)
        norm_err = (torch.norm(y, dim=-1) - torch.norm(x, dim=-1)).abs().max().item()

        # Check inner product preservation on random vector pairs
        x1 = torch.randn(num_tests, self.dim, device=device)
        x2 = torch.randn(num_tests, self.dim, device=device)
        y1 = self.forward(x1)
        y2 = self.forward(x2)
        ip_orig = (x1 * x2).sum(dim=-1)
        ip_rot = (y1 * y2).sum(dim=-1)
        ip_err = (ip_rot - ip_orig).abs().max().item()

        return {
            "orthogonality_error": ortho_err,
            "norm_preservation_error": norm_err,
            "ip_preservation_error": ip_err,
        }
