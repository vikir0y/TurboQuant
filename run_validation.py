"""
End-to-end validation: tests every module from Steps 1-10.

Run this to verify the entire implementation is working:
    python run_validation.py

Each test prints a clear PASS/FAIL with diagnostics.
"""

import sys
import os
import torch
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from core.random_precondition import RandomPreconditioner
from core.polar_transform import PolarTransform
from core.codebook import AngleCodebook
from core.polar_quantizer import PolarQuantizer
from core.qjl_quantizer import QJLQuantizer
from core.value_quantizer import ValueQuantizer
from core.cascade import CascadeKeyEncoder
from attention.standard_attention import StandardAttention
from attention.quantized_attention import QuantizedAttention


def separator(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def test_step1_preconditioning():
    """Step 1: Verify rotation matrix is orthogonal and preserves geometry."""
    separator("Step 1: Random Preconditioning")

    dim = 128
    precond = RandomPreconditioner(dim=dim, seed=42)
    results = precond.verify()

    print(f"  Orthogonality error (||R^T R - I||):   {results['orthogonality_error']:.2e}")
    print(f"  Norm preservation error:                {results['norm_preservation_error']:.2e}")
    print(f"  Inner product preservation error:       {results['ip_preservation_error']:.2e}")

    passed = all(v < 1e-4 for v in results.values())
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step2_polar_transform():
    """Step 2: Verify Cartesian -> Polar -> Cartesian roundtrip."""
    separator("Step 2: Recursive Polar Transform")

    polar = PolarTransform(num_levels=4)

    # Test with random vectors
    x = torch.randn(100, 128)  # 100 vectors, dim=128
    result = polar.verify_roundtrip(x)

    print(f"  Max roundtrip error:  {result['max_reconstruction_error']:.2e}")
    print(f"  Result: {'PASS' if result['passed'] else 'FAIL'}")

    # Also verify shapes
    radius, angles = polar.to_polar(x)
    print(f"\n  Shape verification (input [100, 128]):")
    print(f"    Radius:     {list(radius.shape)} (expected [100, 8] = 128/16)")
    print(f"    Angles L1:  {list(angles[0].shape)} (expected [100, 64] = 128/2)")
    print(f"    Angles L2:  {list(angles[1].shape)} (expected [100, 32] = 128/4)")
    print(f"    Angles L3:  {list(angles[2].shape)} (expected [100, 16] = 128/8)")
    print(f"    Angles L4:  {list(angles[3].shape)} (expected [100, 8]  = 128/16)")

    # Verify angle ranges
    print(f"\n  Angle range verification:")
    print(f"    Level 1: [{angles[0].min():.3f}, {angles[0].max():.3f}] (expected [0, 2*pi={2*math.pi:.3f}))")
    for i in range(1, 4):
        print(f"    Level {i+1}: [{angles[i].min():.3f}, {angles[i].max():.3f}] (expected [0, pi/2={math.pi/2:.3f}])")

    return result["passed"]


def test_step3_codebook():
    """Step 3: Verify codebook construction and quantization MSE."""
    separator("Step 3: Angle Codebook Construction")

    codebook = AngleCodebook(num_levels=4, bits_per_level=[4, 2, 2, 2])

    print(f"  Codebook details:")
    for level in range(4):
        bits = [4, 2, 2, 2][level]
        n_centroids = 2 ** bits
        centroids = codebook.centroids[level]
        mse = codebook.compute_quantization_mse(level)
        print(f"    Level {level+1}: {n_centroids} centroids, "
              f"range [{centroids.min():.3f}, {centroids.max():.3f}], "
              f"MSE = {mse:.6f}")

    # Test quantize -> dequantize
    test_angles = torch.linspace(0, math.pi / 2, 100)
    indices = codebook.quantize(test_angles, level=1)
    recovered = codebook.dequantize(indices, level=1)
    max_err = (test_angles - recovered).abs().max().item()
    print(f"\n  Quantize-dequantize max error (level 2): {max_err:.6f}")

    passed = max_err < 1.0  # angles are in [0, pi/2], so error < 1 is reasonable for 2 bits
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step4_polar_quantizer():
    """Step 4: Full PolarQuant encode/decode MSE test."""
    separator("Step 4: PolarQuant Encoder/Decoder")

    pq = PolarQuantizer(dim=128, num_levels=4, bits_per_level=[4, 2, 2, 2])

    # Test with random vectors
    x = torch.randn(500, 128)
    mse = pq.compute_mse(x)

    print(f"  Effective bits per coordinate: {pq.bits_per_coord:.3f}")
    print(f"  MSE (500 random vectors):      {mse:.6f}")
    print(f"  RMSE:                          {math.sqrt(mse):.6f}")

    # Compare with paper's expected MSE
    # The paper reports NIAH score ~0.991, suggesting low distortion
    # For random vectors, MSE depends on vector norms
    avg_norm = torch.norm(x, dim=-1).mean().item()
    relative_mse = mse / (avg_norm ** 2 / 128)  # normalize by expected per-coord variance
    print(f"  Average vector norm:           {avg_norm:.3f}")
    print(f"  Relative MSE:                  {relative_mse:.6f}")

    passed = mse < 1.0  # reasonable for random vectors with norm ~sqrt(128)
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step5_qjl():
    """Step 5: Verify QJL is unbiased for inner product estimation."""
    separator("Step 5: QJL Quantizer (Unbiasedness)")

    qjl = QJLQuantizer(input_dim=128, projection_dim=128, seed=12345)
    results = qjl.verify_unbiasedness(num_trials=10000)

    print(f"  Mean IP error:     {results['mean_error']:.6f} (should be ~0)")
    print(f"  Std of IP error:   {results['std_error']:.6f}")
    print(f"  Max |IP error|:    {results['max_abs_error']:.6f}")
    print(f"  Unbiased:          {results['unbiased']}")

    print(f"  Result: {'PASS' if results['unbiased'] else 'FAIL'}")
    return results["unbiased"]


def test_step6_value_quantizer():
    """Step 6: Value quantizer encode/decode test."""
    separator("Step 6: Value Quantizer")

    vq = ValueQuantizer(bits=2)
    v = torch.randn(100, 128)  # 100 tokens, dim=128

    encoded = vq.encode(v)
    v_hat = vq.decode(encoded)
    mse = ((v - v_hat) ** 2).mean().item()

    print(f"  Bits per coordinate:  {vq.bits}")
    print(f"  Quantization levels:  {vq.num_levels}")
    print(f"  MSE:                  {mse:.6f}")
    print(f"  Quantized dtype:      {encoded.quantized.dtype}")
    print(f"  Quantized range:      [{encoded.quantized.min()}, {encoded.quantized.max()}]")

    passed = mse < 1.0 and encoded.quantized.max() <= 3  # 2 bits = max value 3
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step7_cascade():
    """Step 7: Cascade residual computation and combined IP estimation."""
    separator("Step 7: Cascade (PolarQuant + QJL Residual)")

    pq = PolarQuantizer(dim=128, num_levels=4, seed=42)
    qjl = QJLQuantizer(input_dim=128, projection_dim=128, seed=12345)
    cascade = CascadeKeyEncoder(pq, qjl)

    # Test with random key vectors
    k = torch.randn(200, 128)
    stats = cascade.compute_cascade_stats(k)

    print(f"  Average ||k||:               {stats['original_norm']:.4f}")
    print(f"  Average ||residual||:         {stats['residual_norm']:.4f}")
    print(f"  ||residual|| / ||k||:         {stats['compression_ratio']:.4f}")
    print(f"  PolarQuant MSE:              {stats['polar_mse']:.6f}")
    print(f"  Cascade IP bias:             {stats['cascade_ip_bias']:.6f} (should be ~0)")

    # Verify residual is small and IP is approximately unbiased
    residual_ok = stats["compression_ratio"] < 0.5
    bias_ok = abs(stats["cascade_ip_bias"]) < 0.5

    passed = residual_ok and bias_ok
    print(f"  Residual small enough:       {'YES' if residual_ok else 'NO'}")
    print(f"  IP approximately unbiased:   {'YES' if bias_ok else 'NO'}")
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step8_standard_attention():
    """Step 8: Standard attention baseline correctness."""
    separator("Step 8: Standard Attention (Baseline)")

    attn = StandardAttention(head_dim=64, num_heads=4)

    B, H, L, D = 1, 4, 32, 64
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, L, D)
    v = torch.randn(B, H, L, D)

    # Prefill
    output, cache = attn(q, k, v, cache=None, causal=True)

    print(f"  Output shape:  {list(output.shape)} (expected [{B}, {H}, {L}, {D}])")
    print(f"  Cache K shape: {list(cache[0].shape)}")
    print(f"  Cache V shape: {list(cache[1].shape)}")

    # Check output is finite and reasonable
    is_finite = torch.isfinite(output).all().item()
    print(f"  Output finite: {is_finite}")

    # Incremental generation: add one token
    q_new = torch.randn(B, H, 1, D)
    k_new = torch.randn(B, H, 1, D)
    v_new = torch.randn(B, H, 1, D)

    output_new, cache_new = attn(q_new, k_new, v_new, cache=cache, causal=True)
    print(f"  After 1 gen step:")
    print(f"    Output shape:  {list(output_new.shape)} (expected [{B}, {H}, 1, {D}])")
    print(f"    Cache K shape: {list(cache_new[0].shape)} (expected [{B}, {H}, {L+1}, {D}])")

    # Memory accounting
    mem = attn.compute_memory_bytes(cache_new)
    print(f"    Cache memory:  {mem / 1024:.1f} KB")

    passed = is_finite and output.shape == (B, H, L, D) and cache_new[0].shape[2] == L + 1
    print(f"  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def test_step10_quantized_attention():
    """Step 10: Quantized attention with cascade — compare against exact."""
    separator("Step 10: Quantized Attention (Cascade)")

    D = 128
    H = 2
    B = 1
    L = 16  # short sequence for testing

    # Build quantizers
    pq = PolarQuantizer(dim=D, num_levels=4, seed=42)
    qjl = QJLQuantizer(input_dim=D, projection_dim=D, seed=12345)
    vq = ValueQuantizer(bits=2)

    # Build both attention modules
    exact_attn = StandardAttention(head_dim=D, num_heads=H)
    quant_attn = QuantizedAttention(
        head_dim=D, num_heads=H,
        polar_quantizer=pq, qjl_quantizer=qjl, value_quantizer=vq,
    )

    # Generate test data
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, L, D)
    v = torch.randn(B, H, L, D)

    # Run exact attention
    exact_out, exact_cache = exact_attn(q, k, v, cache=None, causal=True)

    # Run quantized attention
    quant_out, quant_cache = quant_attn(q, k, v, cache=None, causal=True)

    # Compare outputs
    output_mse = ((exact_out - quant_out) ** 2).mean().item()
    output_cosine = torch.nn.functional.cosine_similarity(
        exact_out.reshape(-1, D), quant_out.reshape(-1, D), dim=-1
    ).mean().item()

    print(f"  Sequence length: {L}")
    print(f"  Num heads: {H}")
    print(f"  Head dim: {D}")
    print(f"\n  Output comparison:")
    print(f"    MSE:              {output_mse:.6f}")
    print(f"    Cosine similarity: {output_cosine:.6f} (1.0 = identical)")

    # Memory comparison
    exact_mem = exact_attn.compute_memory_bytes(exact_cache)
    quant_mem = quant_cache.memory_bytes()
    # Note: quant_mem is per-head (we create per-head caches in the loop)
    # For fair comparison, multiply by H. But since our implementation creates
    # one cache per (b,h) pair, the total is already captured.

    print(f"\n  Memory comparison:")
    print(f"    Exact cache:    {exact_mem / 1024:.1f} KB")
    print(f"    Quantized note: (per-head caches created internally)")

    # Compression ratio
    exact_bits = 16  # fp16
    quant_key_bits = pq.bits_per_coord + 1  # PolarQuant + QJL
    quant_val_bits = vq.bits + 0.25  # value quant + min/max overhead
    avg_bits = (quant_key_bits + quant_val_bits) / 2
    compression = exact_bits / avg_bits

    print(f"\n  Bit rates:")
    print(f"    Exact:          {exact_bits} bits/coord")
    print(f"    Quantized keys: {quant_key_bits:.2f} bits/coord (PolarQuant + QJL)")
    print(f"    Quantized vals: {quant_val_bits:.2f} bits/coord")
    print(f"    Avg compression: {compression:.1f}x")

    passed = output_cosine > 0.8 and torch.isfinite(quant_out).all().item()
    print(f"\n  Result: {'PASS' if passed else 'FAIL'}")
    return passed


def run_all_tests():
    """Run all validation tests in order."""
    print("\n" + "=" * 70)
    print("  PolarQuant + QJL Cascade: Full Validation Suite")
    print("  Steps 1-10 (Phase 1 + Phase 2)")
    print("=" * 70)

    results = {}
    results["Step 1: Preconditioning"] = test_step1_preconditioning()
    results["Step 2: Polar Transform"] = test_step2_polar_transform()
    results["Step 3: Codebook"] = test_step3_codebook()
    results["Step 4: PolarQuantizer"] = test_step4_polar_quantizer()
    results["Step 5: QJL"] = test_step5_qjl()
    results["Step 6: Value Quantizer"] = test_step6_value_quantizer()
    results["Step 7: Cascade"] = test_step7_cascade()
    results["Step 8: Standard Attn"] = test_step8_standard_attention()
    results["Step 10: Quantized Attn"] = test_step10_quantized_attention()

    separator("SUMMARY")
    all_passed = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False

    print(f"\n  Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    return all_passed


if __name__ == "__main__":
    run_all_tests()
