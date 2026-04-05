"""
Step 5: QJL (Quantized Johnson-Lindenstrauss) Transform

Provides a 1-bit quantizer with an unbiased inner product estimator.
In our cascade, QJL operates on the RESIDUAL after PolarQuant, not on raw keys.

HOW IT WORKS (Definition 3.1, QJL paper):

  Given a vector r (the residual):
    1. Project:  z = S * r   where S is a random Gaussian matrix (m x d)
    2. Quantize: sign_bits = sign(z)   -- just the sign, 1 bit per entry
    3. Store:    sign_bits (m bits) + ||r||_2 (one fp16 scalar)

  To estimate <q, r> without dequantizing r:
    1. Project query:  Sq = S * q
    2. Estimate:  sqrt(pi/2) / m * ||r||_2 * <Sq, sign_bits>

WHY THIS IS UNBIASED (Lemma 3.2, QJL paper):

  E[estimator] = <q, r>  exactly.

  The proof relies on decomposing q into its projection onto r and its
  orthogonal complement. The orthogonal part contributes zero in expectation
  (independence of Gaussian projections). The parallel part contributes
  exactly <q,r> after correcting for the expected absolute value of a Gaussian.

  The correction factor sqrt(pi/2) comes from E[|x|] = sqrt(2/pi) for x ~ N(0,1).

WHY RESIDUALS MAKE QJL BETTER:

  The variance of QJL's estimator is proportional to ||r||^2 * ||q||^2 / m.
  Since PolarQuant already captured most of the signal, ||r||^2 is small
  (it's the PolarQuant MSE). This makes the QJL correction low-variance.

Reference: QJL paper, Definition 3.1, Lemma 3.2, Lemma 3.5
Reference: TurboQuant paper, Section 3.2, Algorithm 2
"""

import torch
import torch.nn as nn
import math
from typing import Optional, NamedTuple


class QJLEncoded(NamedTuple):
    """
    Compact representation from QJL encoding.

    Fields:
        sign_bits: Binary tensor of shape [..., m] with values in {-1, +1}.
                   In a production implementation these would be packed into
                   uint8 (8 signs per byte). Here we store as int8 for clarity.
        norm:      The L2 norm of the original vector, shape [...].
                   Stored as fp16 scalar per vector.
    """
    sign_bits: torch.Tensor
    norm: torch.Tensor


class QJLQuantizer(nn.Module):
    """
    1-bit Quantized JL transform with unbiased inner product estimator.

    In the cascade architecture:
      - PolarQuant provides the bulk of the compression (biased IP)
      - QJL corrects the bias by operating on the residual

    The QJL projection matrix S is INDEPENDENT from PolarQuant's rotation
    matrix R. They serve different mathematical purposes:
      - R makes angles concentrated for efficient quantization
      - S creates random projections for the sign-bit trick

    Usage:
        qjl = QJLQuantizer(input_dim=128, projection_dim=128)

        # Encode a residual vector
        encoded = qjl.encode(residual)

        # Estimate inner product <query, residual> without dequantizing
        ip_estimate = qjl.estimate_inner_product(query, encoded)
    """

    def __init__(
        self,
        input_dim: int,
        projection_dim: Optional[int] = None,
        orthogonalize: bool = True,
        seed: int = 12345,
    ):
        """
        Args:
            input_dim:      Dimension of input vectors (d).
            projection_dim: Dimension after JL projection (m).
                            Default: same as input_dim (1 bit per original coord).
                            Larger m = lower variance but more storage.
            orthogonalize:  Whether to orthogonalize S's rows via QR.
                            "Always improves performance" — QJL paper.
            seed:           Random seed. Must differ from PolarQuant's seed.
        """
        super().__init__()
        self.input_dim = input_dim
        self.projection_dim = projection_dim or input_dim
        self.orthogonalize = orthogonalize

        # ------------------------------------------------------------------
        # Generate the JL projection matrix S
        # ------------------------------------------------------------------
        generator = torch.Generator()
        generator.manual_seed(seed)

        # Sample m x d matrix with i.i.d. N(0,1) entries
        S = torch.randn(
            self.projection_dim, input_dim, generator=generator
        )

        if orthogonalize and self.projection_dim <= input_dim:
            # Orthogonalize rows via QR decomposition.
            # For m <= d, this gives m orthonormal rows.
            # QJL paper Section 4.1: "orthogonalizing the rows of the JL
            # matrix S almost always improves the performance"
            Q, R = torch.linalg.qr(S.T)  # S^T = [d x m], Q = [d x m]
            diag_sign = torch.sign(torch.diag(R))
            Q = Q * diag_sign.unsqueeze(0)
            S = Q.T  # Back to [m x d] with orthonormal rows
            # Scale rows to have norm sqrt(d) to match expected norm
            # of Gaussian rows (each row of Gaussian S has E[||s||^2] = d)
            S = S * math.sqrt(input_dim)

        # Register as non-trainable buffer
        self.register_buffer("S", S)

        # Precompute the constant factor in the IP estimator
        # sqrt(pi/2) / m
        self.register_buffer(
            "ip_scale",
            torch.tensor(math.sqrt(math.pi / 2) / self.projection_dim),
        )

    @torch.no_grad()
    def encode(self, r: torch.Tensor) -> QJLEncoded:
        """
        Quantize a vector (typically a residual) to sign bits.

        Args:
            r: Input vector, shape [..., input_dim].
               In the cascade, this is the residual r = k_rot - k_rot_approx.

        Returns:
            QJLEncoded with sign_bits and scalar norm.
        """
        # Compute norm before projection (needed for the IP estimator)
        norm = torch.norm(r, dim=-1)  # [...,]

        # Project: z = r @ S^T  (equivalent to S @ r for each vector)
        z = r @ self.S.T  # [..., projection_dim]

        # Quantize to sign bits: +1 or -1
        # For exactly-zero entries (rare), sign(0)=0, which we map to +1
        sign_bits = torch.sign(z)
        sign_bits[sign_bits == 0] = 1.0

        # Store as int8 to save memory (production would pack into uint8)
        sign_bits = sign_bits.to(torch.int8)
        norm = norm.half()  # fp16

        return QJLEncoded(sign_bits=sign_bits, norm=norm)

    @torch.no_grad()
    def estimate_inner_product(
        self,
        q: torch.Tensor,
        encoded: QJLEncoded,
    ) -> torch.Tensor:
        """
        Estimate <q, r> using the asymmetric QJL estimator.

        This is the key formula from Definition 3.1 (Eq. 4) of the QJL paper:
          estimate = sqrt(pi/2) / m * ||r||_2 * <S*q, sign(S*r)>

        The estimator is UNBIASED: E[estimate] = <q, r>  (Lemma 3.2).
        Variance: proportional to ||q||^2 * ||r||^2 / m  (Lemma 3.5).

        IMPORTANT — Asymmetric design:
          The query q is projected (S*q) but NOT quantized.
          Only the key/residual is quantized to sign bits.
          This asymmetry is what makes the estimator unbiased.
          If we quantized both sides to sign bits, we'd get an angle estimator
          (SimHash), not an inner product estimator, which would be biased.

        Args:
            q:       Query vector(s), shape [..., input_dim].
                     NOT quantized — stays in full precision.
            encoded: QJL-encoded residual (sign bits + norm).
                     sign_bits shape: [seq_len, projection_dim] (or batched).

        Returns:
            Inner product estimates, shape determined by broadcasting q and encoded.
            If q is [1, dim] and encoded has [seq_len, m] sign_bits,
            returns [seq_len] estimates.
        """
        # Project query (full precision, no quantization)
        Sq = q @ self.S.T  # [..., projection_dim]

        # Convert sign bits back to float for dot product
        signs_float = encoded.sign_bits.float()  # [seq_len, projection_dim]
        norms = encoded.norm.float()  # [seq_len]

        # Compute <Sq, sign_bits> for all cached tokens
        # Sq: [query_shape..., m], signs_float: [seq_len, m]
        # We need the dot product along the projection dim
        #
        # For attention: q is [1, m] or [dim], signs is [seq_len, m]
        # Result should be [seq_len]
        if Sq.dim() == 1:
            # Single query against all cached tokens
            dot = (Sq.unsqueeze(0) * signs_float).sum(dim=-1)  # [seq_len]
        elif Sq.dim() == 2 and signs_float.dim() == 2:
            # Batched: Sq [batch, m] x signs [seq_len, m]
            # -> [batch, seq_len] via matmul
            dot = Sq @ signs_float.T
        else:
            # General case: element-wise multiply and sum over last dim
            dot = (Sq * signs_float).sum(dim=-1)

        # Apply the estimator formula
        estimate = self.ip_scale * norms * dot

        return estimate

    @torch.no_grad()
    def verify_unbiasedness(
        self, num_trials: int = 10000, dim: int = 128
    ) -> dict:
        """
        Empirically verify that the QJL estimator is unbiased.

        Generates random vector pairs, computes the exact inner product
        and the QJL estimate, checks that the mean error is near zero.

        Returns:
            Dict with mean_error, std_error, max_error, and pass/fail.
        """
        device = self.S.device

        q = torch.randn(num_trials, self.input_dim, device=device)
        r = torch.randn(num_trials, self.input_dim, device=device)
        # Make residuals small (simulating PolarQuant residuals)
        r = r * 0.1

        exact_ip = (q * r).sum(dim=-1)

        encoded = self.encode(r)
        # Estimate IP for each (q_i, r_i) pair
        Sq = q @ self.S.T
        signs_float = encoded.sign_bits.float()
        norms = encoded.norm.float()
        dot = (Sq * signs_float).sum(dim=-1)
        estimated_ip = self.ip_scale * norms * dot

        error = estimated_ip - exact_ip
        return {
            "mean_error": error.mean().item(),
            "std_error": error.std().item(),
            "max_abs_error": error.abs().max().item(),
            "unbiased": abs(error.mean().item()) < 3 * error.std().item() / math.sqrt(num_trials),
        }
