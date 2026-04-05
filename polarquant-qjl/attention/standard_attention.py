"""
Step 8: Standard Multi-Head Attention with KV Cache (Baseline)

This is a clean, self-contained implementation of multi-head attention
with incremental KV caching. It serves as the exact-precision baseline
that all quantized variants are benchmarked against.

Two modes of operation:
  - Prefill:    Process all prompt tokens at once, populate the KV cache.
  - Generation: Process one new token, append to cache, attend over full cache.

This implementation:
  - Supports multi-head attention (MHA) where num_kv_heads = num_heads
  - Does NOT include RoPE, layer norm, or projections (those are model-specific)
  - Takes raw Q, K, V tensors as input (pre-projection)
  - Returns attention output and the updated cache

Reference: "Attention Is All You Need" (Vaswani et al., 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class StandardAttention(nn.Module):
    """
    Exact-precision multi-head attention with KV caching.

    This computes:
      scores = softmax(Q @ K^T / sqrt(head_dim))
      output = scores @ V

    With causal masking for autoregressive generation.

    Usage:
        attn = StandardAttention(head_dim=128, num_heads=8)

        # Prefill: process full prompt
        output, cache = attn(q, k, v, cache=None)

        # Generation: one token at a time
        output, cache = attn(q_new, k_new, v_new, cache=cache)
    """

    def __init__(self, head_dim: int, num_heads: int):
        """
        Args:
            head_dim:  Dimension per attention head.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        causal: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Compute multi-head attention with optional caching.

        Args:
            q: Query tensor, shape [batch, num_heads, seq_len_q, head_dim].
            k: Key tensor,   shape [batch, num_heads, seq_len_k, head_dim].
               During generation, seq_len_k = 1 (just the new token).
            v: Value tensor, shape [batch, num_heads, seq_len_k, head_dim].
            cache: Optional tuple of (cached_keys, cached_values), each with
                   shape [batch, num_heads, cached_len, head_dim].
                   None during prefill.
            causal: Whether to apply causal (lower-triangular) masking.

        Returns:
            output: Attention output, shape [batch, num_heads, seq_len_q, head_dim].
            new_cache: Updated (keys, values) cache.
        """
        # ---- Append to cache ----
        if cache is not None:
            cached_k, cached_v = cache
            # Concatenate new keys/values with cached ones
            k = torch.cat([cached_k, k], dim=2)  # along seq_len dimension
            v = torch.cat([cached_v, v], dim=2)

        # Save updated cache
        new_cache = (k, v)

        # ---- Compute attention scores ----
        # q: [B, H, Lq, D], k: [B, H, Lk, D]
        # scores: [B, H, Lq, Lk]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # ---- Apply causal mask ----
        if causal:
            Lq = q.shape[2]
            Lk = k.shape[2]
            # Create causal mask: position i can attend to positions <= i
            # For generation (Lq=1): no masking needed (attend to all cached)
            if Lq > 1:
                mask = torch.triu(
                    torch.ones(Lq, Lk, device=q.device, dtype=torch.bool),
                    diagonal=Lk - Lq + 1,
                )
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # ---- Softmax and weighted sum ----
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)

        return output, new_cache

    @torch.no_grad()
    def compute_memory_bytes(
        self, cache: Tuple[torch.Tensor, torch.Tensor]
    ) -> int:
        """
        Compute exact memory usage of the KV cache in bytes.

        Args:
            cache: The (keys, values) cache tuple.

        Returns:
            Total bytes used by the cached tensors.
        """
        k, v = cache
        return k.element_size() * k.nelement() + v.element_size() * v.nelement()
