# PolarQuant + QJL: KV Cache Quantization from Scratch

A PyTorch implementation of **PolarQuant** (polar-coordinate quantization with random preconditioning) combined with **QJL** (1-bit Quantized Johnson-Lindenstrauss transform) for KV cache compression in Transformer attention.

## What this project does

This project compresses the Key-Value cache used during autoregressive text generation. Instead of storing keys and values in full 16-bit precision, we quantize them to ~3-4 bits per coordinate using two complementary techniques:

1. **PolarQuant** — converts vectors to polar coordinates, exploits the concentrated angle distribution after random rotation, and quantizes the angles with precomputed codebooks.
2. **QJL** — provides an unbiased 1-bit inner product estimator via sign-bit quantization of a JL-projected vector, used here for key cache quantization.

The combination achieves >4x memory compression with minimal accuracy loss.

---

## Project structure

```
polarquant-qjl/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── config.py                    # All hyperparameters in one place
│
├── core/
│   ├── __init__.py
│   ├── random_precondition.py   # Random rotation matrix generation
│   ├── polar_transform.py       # Cartesian ↔ Polar recursive transform
│   ├── codebook.py              # Angle codebook construction (k-means on angle distributions)
│   ├── polar_quantizer.py       # Full PolarQuant: precondition → polar → quantize → dequantize
│   ├── qjl_quantizer.py         # QJL: JL projection → sign bit → asymmetric IP estimator
│   └── value_quantizer.py       # Standard per-token quantization for the value cache
│
├── attention/
│   ├── __init__.py
│   ├── standard_attention.py    # Vanilla multi-head attention (baseline)
│   ├── quantized_attention.py   # Attention with PolarQuant keys + quantized values
│   └── kv_cache.py              # Cache manager: stores quantized KV, handles encode/decode
│
├── benchmark/
│   ├── __init__.py
│   ├── inner_product_error.py   # Measure IP distortion at the vector level
│   ├── attention_error.py       # Measure attention score / output distortion
│   ├── memory_profiler.py       # Compare memory footprints
│   ├── speed_profiler.py        # Measure encode/decode/generation throughput
│   └── needle_haystack.py       # Simplified needle-in-a-haystack retrieval test
│
├── tests/
│   ├── test_polar_transform.py  # Verify Cartesian→Polar→Cartesian roundtrip
│   ├── test_qjl_unbiased.py     # Verify QJL estimator is unbiased
│   └── test_quantizer.py        # End-to-end quantize/dequantize error bounds
│
└── run_benchmark.py             # Main entry point: runs all benchmarks, prints report
```

---

## Implementation plan (step by step)

### Phase 1: Core math primitives

**Step 1: Random preconditioning** (`core/random_precondition.py`)
- Generate a random orthogonal matrix via QR decomposition of a Gaussian matrix
- This matrix is shared across all layers, heads, keys, and values
- The rotation preserves norms and inner products exactly
- After rotation, each coordinate of a unit vector follows a Beta distribution

**Step 2: Recursive polar transform** (`core/polar_transform.py`)
- Implement Definition 1 from PolarQuant paper
- Pair adjacent coordinates → compute (radius, angle) via atan2
- Collect radii → repeat for L=4 levels
- Output: 1 final radius (per group of 16) + 15 angles
- Implement the inverse transform for dequantization
- Key detail: level-1 angles are in [0, 2π), levels 2+ are in [0, π/2]

**Step 3: Codebook construction** (`core/codebook.py`)
- For each quantization level ℓ, the angle distribution is known analytically:
  f(ψ) ∝ sin^(2^(ℓ-1) - 1)(2ψ)
- Use 1-D k-means++ on samples from this distribution to find optimal centroids
- Offline approach: precompute codebooks once, reuse everywhere
- Online approach: cluster actual angles from each input (better quality, slower)
- Store: interval boundaries + centroids for each level

**Step 4: PolarQuant quantizer** (`core/polar_quantizer.py`)
- Encode: rotate → polar transform → quantize angles using codebook → pack indices
- Decode: unpack indices → look up centroids → inverse polar → inverse rotation
- Bit allocation: 4 bits for level 1, 2 bits for levels 2-4
- Store radius in fp16 (one per 16-coord block)
- Effective bit rate: (16 + 32 + 8 + 4 + 2) / 16 = 3.875 bits/coord

**Step 5: QJL quantizer** (`core/qjl_quantizer.py`)
- Generate random Gaussian matrix S, orthogonalize rows via QR
- Quantize: sign(S · k), store as packed bits + store ‖k‖₂ as fp16 scalar
- Inner product estimator: √(π/2)/m · ‖k‖₂ · ⟨S·q, sign(S·k)⟩
- Handle outlier channels: identify top-c channels by magnitude, quantize separately with more bits
- The estimator is provably unbiased (Lemma 3.2 from QJL paper)

**Step 6: Value quantizer** (`core/value_quantizer.py`)
- Standard per-token min-max quantization to b bits
- Compute min/max per token, normalize to [0, 2^b - 1], round
- Store quantized values + (min, max) per token in fp16
- This is the simple part — value quantization is well-understood

### Phase 2: Attention integration

**Step 7: Standard attention baseline** (`attention/standard_attention.py`)
- Clean multi-head attention with KV caching
- Supports incremental decoding (append one token at a time)
- Returns attention output + stores full-precision KV cache

**Step 8: KV cache manager** (`attention/kv_cache.py`)
- Manages the quantized cache: quantize on insert, dequantize on read
- Key cache: PolarQuant (for value-cache-style usage) or QJL (for attention score computation)
- Value cache: per-token quantization
- Tracks memory usage for benchmarking

**Step 9: Quantized attention** (`attention/quantized_attention.py`)
- Drop-in replacement for standard attention
- During prefill: quantize all keys and values into cache
- During generation: quantize new k,v; compute attention scores using QJL estimator on keys;
  multiply scores with dequantized values
- Key insight from QJL: for attention scores, use the asymmetric estimator directly
  (don't dequantize keys to full vectors, compute the IP estimate instead)

---

## Dependencies

- PyTorch >= 2.0
- NumPy
- scikit-learn (for k-means in codebook construction)
- matplotlib (for benchmark plots)
- tqdm (progress bars)
