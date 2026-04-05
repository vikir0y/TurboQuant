"""
Step 9: KV Cache Managers

Two cache implementations:
  - ExactKVCache:     Stores full-precision fp16 keys and values (baseline).
  - QuantizedKVCache: Stores cascade-encoded keys + quantized values.

The QuantizedKVCache implements the full cascade encoding pipeline:
  Insert key k:
    1. PolarQuant encode -> angle indices + radius
    2. PolarQuant decode in rotated space -> k_rot_approx
    3. Residual: r = R*k - k_rot_approx
    4. QJL encode residual -> sign bits + ||r||
    5. Value quantize v -> quantized ints + (min, max)

  Read for attention (given query q):
    1. PolarQuant decode all keys -> k_approx (original space)
    2. Compute <q, k_approx_i> for all i
    3. Rotate q: q_rot = R*q
    4. QJL estimate <q_rot, r_i> for all i
    5. Return combined scores + dequantized values

This module manages the growing cache as tokens are generated one at a time.
"""

import torch
from typing import Optional, List, Tuple

from core.polar_quantizer import PolarQuantizer, PolarQuantEncoded
from core.qjl_quantizer import QJLQuantizer, QJLEncoded
from core.value_quantizer import ValueQuantizer, ValueEncoded
from core.cascade import CascadeKeyEncoder, CascadeEncoded


class ExactKVCache:
    """
    Full-precision KV cache. Stores fp16 tensors, grows with each token.

    This is the trivial baseline: no compression, no quantization.
    Memory usage: 2 * batch * heads * seq_len * head_dim * 2 bytes (fp16).
    """

    def __init__(self):
        self.keys: Optional[torch.Tensor] = None    # [B, H, L, D]
        self.values: Optional[torch.Tensor] = None   # [B, H, L, D]

    def append(self, k: torch.Tensor, v: torch.Tensor):
        """
        Add new key-value pairs to the cache.

        Args:
            k: New keys, shape [B, H, new_len, D].
            v: New values, shape [B, H, new_len, D].
        """
        if self.keys is None:
            self.keys = k
            self.values = v
        else:
            self.keys = torch.cat([self.keys, k], dim=2)
            self.values = torch.cat([self.values, v], dim=2)

    def get_keys(self) -> torch.Tensor:
        return self.keys

    def get_values(self) -> torch.Tensor:
        return self.values

    @property
    def seq_len(self) -> int:
        return 0 if self.keys is None else self.keys.shape[2]

    def memory_bytes(self) -> int:
        if self.keys is None:
            return 0
        return (
            self.keys.element_size() * self.keys.nelement()
            + self.values.element_size() * self.values.nelement()
        )

    def reset(self):
        self.keys = None
        self.values = None


class QuantizedKVCache:
    """
    Cascade-quantized KV cache.

    Keys are stored using PolarQuant + QJL cascade encoding.
    Values are stored using per-token min-max quantization.

    The cache stores quantized data per-head. For simplicity in this
    implementation, we process heads independently. A production version
    would batch across heads.

    Architecture:
      Each head has its own growing list of encoded tokens.
      On query, all tokens are decoded/estimated in a single batch.
    """

    def __init__(
        self,
        polar_quantizer: PolarQuantizer,
        qjl_quantizer: QJLQuantizer,
        value_quantizer: ValueQuantizer,
    ):
        """
        Args:
            polar_quantizer: Configured PolarQuantizer (shared across heads).
            qjl_quantizer:   Configured QJLQuantizer (shared across heads).
            value_quantizer:  Configured ValueQuantizer (shared across heads).
        """
        self.cascade_encoder = CascadeKeyEncoder(polar_quantizer, qjl_quantizer)
        self.value_quantizer = value_quantizer
        self.polar = polar_quantizer

        # Storage: lists that grow as tokens are appended.
        # Each element corresponds to a chunk of tokens (from prefill or generation).
        # We'll concatenate on read.
        #
        # For keys, we store CascadeEncoded per chunk.
        # For values, we store ValueEncoded per chunk.
        #
        # Shape convention: we flatten batch and heads into a single dimension
        # during encoding for simplicity, then reshape on output.
        self._key_polar_angle_indices: List[List[torch.Tensor]] = []  # [level][chunk]
        self._key_polar_radius: List[torch.Tensor] = []
        self._key_qjl_signs: List[torch.Tensor] = []
        self._key_qjl_norms: List[torch.Tensor] = []
        self._value_quantized: List[torch.Tensor] = []
        self._value_mins: List[torch.Tensor] = []
        self._value_maxs: List[torch.Tensor] = []

        self._num_levels = polar_quantizer.num_levels
        self._seq_len = 0

        # Initialize per-level index storage
        for _ in range(self._num_levels):
            self._key_polar_angle_indices.append([])

    def append(self, k: torch.Tensor, v: torch.Tensor):
        """
        Encode and append new key-value pairs.

        Args:
            k: New keys, shape [B, H, new_len, D]. Will be cascade-encoded.
            v: New values, shape [B, H, new_len, D]. Will be value-quantized.

        The B and H dimensions are flattened for encoding (each [B*H*new_len, D]
        vector is encoded independently) and tracked for reconstruction.
        """
        B, H, L, D = k.shape
        self._seq_len += L

        # Flatten batch and heads: [B*H*L, D]
        k_flat = k.reshape(-1, D)
        v_flat = v.reshape(-1, D)

        # ---- Encode keys with cascade ----
        cascade_enc = self.cascade_encoder.encode(k_flat)

        # Store PolarQuant components
        for level in range(self._num_levels):
            self._key_polar_angle_indices[level].append(
                cascade_enc.polar.angle_indices[level]
            )
        self._key_polar_radius.append(cascade_enc.polar.radius)

        # Store QJL components
        self._key_qjl_signs.append(cascade_enc.qjl.sign_bits)
        self._key_qjl_norms.append(cascade_enc.qjl.norm)

        # ---- Encode values ----
        v_enc = self.value_quantizer.encode(v_flat)
        self._value_quantized.append(v_enc.quantized)
        self._value_mins.append(v_enc.v_min)
        self._value_maxs.append(v_enc.v_max)

    def get_attention_scores(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute cascade attention scores for query against all cached keys.

        This is the core of Step 10's attention forward pass.
        Computes: score_i = <q, k_tilde_i> + QJL_correction_i

        Args:
            q: Query vectors, shape [total_queries, D]
               where total_queries = B * H * Lq (flattened).

        Returns:
            Attention logits, shape [total_queries, cached_seq_len].
        """
        # Reassemble full cached encodings by concatenating chunks
        all_angle_indices = []
        for level in range(self._num_levels):
            all_angle_indices.append(
                torch.cat(self._key_polar_angle_indices[level], dim=0)
            )
        all_radius = torch.cat(self._key_polar_radius, dim=0)
        all_signs = torch.cat(self._key_qjl_signs, dim=0)
        all_norms = torch.cat(self._key_qjl_norms, dim=0)

        polar_enc = PolarQuantEncoded(
            angle_indices=all_angle_indices,
            radius=all_radius,
        )
        qjl_enc = QJLEncoded(sign_bits=all_signs, norm=all_norms)
        cascade_enc = CascadeEncoded(polar=polar_enc, qjl=qjl_enc)

        # Use the cascade encoder's score estimation
        scores = self.cascade_encoder.estimate_attention_scores(q, cascade_enc)
        return scores

    def get_values(self) -> torch.Tensor:
        """
        Dequantize and return all cached value vectors.

        Returns:
            Value tensor, shape [total_cached_tokens, D].
        """
        all_quantized = torch.cat(self._value_quantized, dim=0)
        all_mins = torch.cat(self._value_mins, dim=0)
        all_maxs = torch.cat(self._value_maxs, dim=0)

        v_enc = ValueEncoded(
            quantized=all_quantized,
            v_min=all_mins,
            v_max=all_maxs,
        )
        return self.value_quantizer.decode(v_enc)

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def memory_bytes(self) -> int:
        """
        Estimate actual memory used by the quantized cache.

        Counts bytes for:
          Keys: angle indices (packed) + radius (fp16) + QJL signs (int8) + norms (fp16)
          Values: quantized (uint8) + mins (fp16) + maxs (fp16)
        """
        total = 0
        for level in range(self._num_levels):
            for chunk in self._key_polar_angle_indices[level]:
                total += chunk.element_size() * chunk.nelement()
        for chunk in self._key_polar_radius:
            total += chunk.element_size() * chunk.nelement()
        for chunk in self._key_qjl_signs:
            total += chunk.element_size() * chunk.nelement()
        for chunk in self._key_qjl_norms:
            total += chunk.element_size() * chunk.nelement()
        for chunk in self._value_quantized:
            total += chunk.element_size() * chunk.nelement()
        for chunk in self._value_mins:
            total += chunk.element_size() * chunk.nelement()
        for chunk in self._value_maxs:
            total += chunk.element_size() * chunk.nelement()
        return total

    def reset(self):
        """Clear all cached data."""
        for level in range(self._num_levels):
            self._key_polar_angle_indices[level].clear()
        self._key_polar_radius.clear()
        self._key_qjl_signs.clear()
        self._key_qjl_norms.clear()
        self._value_quantized.clear()
        self._value_mins.clear()
        self._value_maxs.clear()
        self._seq_len = 0
