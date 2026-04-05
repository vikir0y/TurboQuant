"""
Step 6: Value Cache Quantizer

Standard per-token min-max quantization for value embeddings.

This is deliberately simple. Unlike keys (which participate in inner products
that get amplified by softmax), values are combined via a weighted average
over many tokens. Individual value quantization errors get averaged out,
so aggressive quantization works well.

The approach:
  1. For each token's value vector, find (min, max)
  2. Linearly map coordinates to [0, 2^b - 1]
  3. Round to nearest integer
  4. Store: quantized integers + (min, max) per token as fp16

Reference: QJL paper, Section 3.2
"Standard token-wise quantization is highly effective for the value cache
 and results in a minimal accuracy drop."
"""

import torch
import torch.nn as nn
from typing import NamedTuple


class ValueEncoded(NamedTuple):
    """
    Compact representation of quantized values.

    Fields:
        quantized: Integer tensor of shape [..., dim] with values in [0, 2^b - 1].
                   Stored as uint8 (supports up to 8 bits).
        v_min:     Per-token minimum, shape [...]. Stored as fp16.
        v_max:     Per-token maximum, shape [...]. Stored as fp16.
    """
    quantized: torch.Tensor
    v_min: torch.Tensor
    v_max: torch.Tensor


class ValueQuantizer(nn.Module):
    """
    Per-token min-max quantizer for the value cache.

    Each token's value vector is independently normalized and rounded.
    This is a data-dependent method (uses actual min/max), but the overhead
    is tiny: just 2 fp16 scalars per token.

    Usage:
        vq = ValueQuantizer(bits=2)
        encoded = vq.encode(values)          # [seq_len, dim] -> ValueEncoded
        values_hat = vq.decode(encoded)      # ValueEncoded -> [seq_len, dim]
    """

    def __init__(self, bits: int = 2):
        """
        Args:
            bits: Number of bits per coordinate (1-8). Default: 2.
                  2 bits = 4 levels, which is sufficient for values.
        """
        super().__init__()
        assert 1 <= bits <= 8, f"bits must be in [1, 8], got {bits}"
        self.bits = bits
        self.num_levels = 2 ** bits  # Number of quantization levels
        self.max_val = self.num_levels - 1  # Maximum integer value

    @torch.no_grad()
    def encode(self, v: torch.Tensor) -> ValueEncoded:
        """
        Quantize value vectors.

        Args:
            v: Value tensor, shape [..., dim].

        Returns:
            ValueEncoded with quantized integers and per-token (min, max).
        """
        # Compute per-token min and max (along the last / coordinate dimension)
        v_min = v.min(dim=-1).values  # [...]
        v_max = v.max(dim=-1).values  # [...]

        # Handle edge case: all-same values (avoid division by zero)
        # Add small epsilon to the range
        v_range = (v_max - v_min).clamp(min=1e-8)

        # Normalize to [0, 1]
        v_normalized = (v - v_min.unsqueeze(-1)) / v_range.unsqueeze(-1)

        # Scale to [0, max_val] and round to nearest integer
        v_scaled = v_normalized * self.max_val
        v_quantized = v_scaled.round().clamp(0, self.max_val).to(torch.uint8)

        return ValueEncoded(
            quantized=v_quantized,
            v_min=v_min.half(),
            v_max=v_max.half(),
        )

    @torch.no_grad()
    def decode(self, encoded: ValueEncoded) -> torch.Tensor:
        """
        Reconstruct approximate value vectors.

        Args:
            encoded: Output of encode().

        Returns:
            Approximate values, shape [..., dim], in float32.
        """
        v_min = encoded.v_min.float()
        v_max = encoded.v_max.float()
        v_range = (v_max - v_min).clamp(min=1e-8)

        # Reverse the quantization: integer -> [0, 1] -> [min, max]
        v_normalized = encoded.quantized.float() / self.max_val
        v_reconstructed = v_normalized * v_range.unsqueeze(-1) + v_min.unsqueeze(-1)

        return v_reconstructed

    @property
    def bits_per_coord(self) -> float:
        """
        Effective bits per value coordinate including min/max overhead.
        Overhead: 2 * 16 bits (min and max) per token.
        """
        # This depends on dim, so we can't compute exactly without it.
        # For dim=128: (128 * bits + 32) / 128 = bits + 0.25
        return self.bits  # approximate (overhead is negligible for large dim)
