"""
Step 7: Residual Computation — The Cascade Bridge

This module connects PolarQuant (Step 4) and QJL (Step 5) into the cascade
architecture. It computes the residual error that PolarQuant leaves behind,
then hands it to QJL for 1-bit correction.

THE CASCADE IDEA (your insight, formalized as TurboQuant Algorithm 2):

  1. PolarQuant encodes key k  ->  compact representation
  2. PolarQuant decodes it     ->  k_tilde (approximate key)
  3. Residual: r = k - k_tilde  (the error PolarQuant made)
  4. QJL encodes r             ->  sign bits + ||r||_2

  During attention, the inner product is estimated as:
    <q, k> ≈ <q, k_tilde> + QJL_estimate(<q, r>)

  This is unbiased because:
    E[<q, k_tilde> + QJL_estimate] = <q, k_tilde> + <q, r>
                                   = <q, k_tilde + r>
                                   = <q, k>  ✓

COORDINATE SPACE SUBTLETY:

  The residual must be computed in the ROTATED space (after PolarQuant's
  random rotation but before inverse rotation). Here's why:

  PolarQuant's encode-decode cycle operates in rotated space:
    encode:  k -> R*k -> polar -> quantize
    decode:  dequantize -> inverse polar -> R^T * result

  If we computed the residual in original space:
    r_orig = k - decode(encode(k))
           = k - R^T * dequant(quant(R*k))

  This r_orig would NOT have the nice distributional properties that
  QJL benefits from. Instead, we compute in rotated space:
    r_rot = R*k - dequant_rotated(encode(k))

  And QJL operates on r_rot. During attention, we adjust accordingly:
    <q, k> = <q, R^T * k_rot>
           = <R*q, k_rot>                    (inner product preservation)
           = <R*q, k_rot_approx + r_rot>
           = <R*q, k_rot_approx> + <R*q, r_rot>

  So we need to rotate the query too when computing the QJL correction.
  This is handled in the attention module (Step 10).
"""

import torch
import torch.nn as nn
from typing import NamedTuple

from core.polar_quantizer import PolarQuantizer, PolarQuantEncoded
from core.qjl_quantizer import QJLQuantizer, QJLEncoded


class CascadeEncoded(NamedTuple):
    """
    Full cascade encoding of a key vector.

    This is everything stored in the cache for one key token.

    Fields:
        polar:    PolarQuant encoding (angle indices + radius)
        qjl:     QJL encoding of the residual (sign bits + residual norm)
    """
    polar: PolarQuantEncoded
    qjl: QJLEncoded


class CascadeKeyEncoder(nn.Module):
    """
    Cascaded key encoder: PolarQuant + QJL on residual.

    Encoding pipeline for one key vector k:
      1. k_rot = R * k                       (rotate to quantization space)
      2. polar_enc = PolarQuant.encode(k)     (quantize angles, store radius)
      3. k_rot_approx = PolarQuant.decode_rotated(polar_enc)  (dequantize in rotated space)
      4. r = k_rot - k_rot_approx            (residual in rotated space)
      5. qjl_enc = QJL.encode(r)             (1-bit quantize the residual)
      6. Store: (polar_enc, qjl_enc)

    The original key k is discarded after encoding.

    Attention score estimation for query q:
      1. k_approx = PolarQuant.decode(polar_enc)    (full dequantize to original space)
      2. polar_score = <q, k_approx>                (standard dot product)
      3. q_rot = R * q                              (rotate query for QJL correction)
      4. qjl_correction = QJL.estimate_ip(q_rot, qjl_enc)   (unbiased correction)
      5. total_score = polar_score + qjl_correction

    Total storage per key coordinate:
      PolarQuant: 3.875 bits/coord
      QJL: 1 bit/coord (sign) + 16 bits/vector (residual norm)
      Total: ~4.875 + 16/dim bits/coord  (about 5 bits for dim=128)
    """

    def __init__(
        self,
        polar_quantizer: PolarQuantizer,
        qjl_quantizer: QJLQuantizer,
    ):
        """
        Args:
            polar_quantizer: Pre-configured PolarQuantizer instance (Steps 1-4).
            qjl_quantizer:   Pre-configured QJLQuantizer instance (Step 5).
                              Must have a DIFFERENT random seed from PolarQuant.
        """
        super().__init__()
        self.polar = polar_quantizer
        self.qjl = qjl_quantizer

    @torch.no_grad()
    def encode(self, k: torch.Tensor) -> CascadeEncoded:
        """
        Full cascade encoding of key vectors.

        Args:
            k: Key vectors in original space, shape [..., dim].

        Returns:
            CascadeEncoded containing both PolarQuant and QJL encodings.
        """
        # Stage 1: PolarQuant encode
        polar_enc = self.polar.encode(k)

        # Stage 2: Compute residual in rotated space
        # We need k in rotated space and the PolarQuant approximation in rotated space
        k_rot = self.polar._rotate(k)
        k_rot_approx = self.polar.decode_rotated(polar_enc)
        residual = k_rot - k_rot_approx

        # Stage 3: QJL encode the residual
        qjl_enc = self.qjl.encode(residual)

        return CascadeEncoded(polar=polar_enc, qjl=qjl_enc)

    @torch.no_grad()
    def estimate_attention_scores(
        self,
        q: torch.Tensor,
        encoded: CascadeEncoded,
    ) -> torch.Tensor:
        """
        Estimate <q, k> for all cached keys using the cascade.

        This computes:
          score_i = <q, k_tilde_i> + QJL_correction_i

        where k_tilde is the PolarQuant-dequantized key and QJL_correction
        is the unbiased correction from the residual.

        Args:
            q: Query vector(s), shape [dim] or [num_queries, dim].
            encoded: CascadeEncoded for all cached key tokens.

        Returns:
            Attention logits (pre-softmax scores).
            Shape: [num_cached_tokens] or [num_queries, num_cached_tokens].
        """
        # ---- Term 1: PolarQuant dot product ----
        # Dequantize keys to original space and compute standard dot product
        k_approx = self.polar.decode(encoded.polar)  # [..., seq_len, dim]

        if q.dim() == 1:
            # Single query: [dim] dot [seq_len, dim] -> [seq_len]
            polar_scores = (k_approx * q.unsqueeze(0)).sum(dim=-1)
        else:
            # Batch: [num_q, dim] x [seq_len, dim]^T -> [num_q, seq_len]
            polar_scores = q @ k_approx.T

        # ---- Term 2: QJL correction on residual ----
        # The residual was encoded in ROTATED space, so we must also
        # rotate the query before computing the QJL IP estimate.
        q_rot = self.polar._rotate(q)
        qjl_correction = self.qjl.estimate_inner_product(q_rot, encoded.qjl)

        # ---- Combine ----
        total_scores = polar_scores + qjl_correction

        return total_scores

    @torch.no_grad()
    def compute_cascade_stats(self, k: torch.Tensor) -> dict:
        """
        Diagnostic: measure how much work each stage is doing.

        Returns:
            Dict with:
              - original_norm: average ||k||
              - residual_norm: average ||r||
              - compression_ratio: ||r|| / ||k|| (should be small)
              - polar_mse: MSE from PolarQuant alone
              - cascade_ip_bias: mean IP error of cascade estimator (should be ~0)
        """
        # Encode
        encoded = self.encode(k)

        # PolarQuant reconstruction
        k_approx = self.polar.decode(encoded.polar)
        polar_mse = ((k - k_approx) ** 2).mean().item()

        # Residual norms
        k_rot = self.polar._rotate(k)
        k_rot_approx = self.polar.decode_rotated(encoded.polar)
        residual = k_rot - k_rot_approx

        orig_norm = torch.norm(k, dim=-1).mean().item()
        resid_norm = torch.norm(residual, dim=-1).mean().item()

        # IP bias test: use random queries
        q = torch.randn_like(k[:min(100, k.shape[0])])
        k_subset = k[:min(100, k.shape[0])]

        exact_ip = (q * k_subset).sum(dim=-1)
        estimated_ip = self.estimate_attention_scores(q, self.encode(k_subset))
        # For the diagonal (each q_i against its own k_i)
        if estimated_ip.dim() == 2:
            estimated_ip = estimated_ip.diag()
        ip_bias = (estimated_ip - exact_ip).mean().item()

        return {
            "original_norm": orig_norm,
            "residual_norm": resid_norm,
            "compression_ratio": resid_norm / (orig_norm + 1e-8),
            "polar_mse": polar_mse,
            "cascade_ip_bias": ip_bias,
        }
