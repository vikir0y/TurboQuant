import torch
from core.random_precondition import RandomPreconditioner
from core.polar_transform import PolarTransform

# Assuming the RandomPreconditioner class is defined above...

if __name__ == "__main__":
    # 1. Choose your device (testing on GPU is best if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running math verification on: {device.upper()}")

    # 2. Initialize the preconditioner (using 128 as a standard head dimension)
    precond = RandomPreconditioner(dim=128, seed=42)
    
    x_raw = torch.randn(100, 128)
    x_preconditioned = precond.forward(x_raw)   # rotated into quantization-friendly space
    precond = precond.to(device)

    # 3. Run the built-in verify function
    # This automatically generates thousands of random vectors and checks the math
    results = precond.verify(num_tests=1000)

    # 4. Print the results clearly
    # Inner product error accumulates float32 rounding across two matrix multiplies,
    # so it gets a slightly looser budget than single-vector operations.
    thresholds = {
        "orthogonality_error":      1e-5,
        "norm_preservation_error":  1e-5,
        "ip_preservation_error":    1e-4,
    }

    print("\n--- Verification Results ---")
    for metric, error_val in results.items():
        # Print using scientific notation (e.g., 1.23e-07)
        print(f"{metric}: {error_val:.2e}")

        tol = thresholds.get(metric, 1e-5)
        assert error_val < tol, f"FAILED: {metric} error is too high! ({error_val})"

    print("\nSUCCESS: All math checks passed! The rotation matrix is flawless.")



    # Step 2: roundtrip test on preconditioned data
    polar = PolarTransform(num_levels=4)
    result = polar.verify_roundtrip(x_preconditioned)
    print("\n--- Polar Transform Roundtrip Test --- results:")
    print(f"max_reconstruction_error: {result['max_reconstruction_error']:.2e}")
    print(f"passed: {result['passed']}")

    # Mock LLM Tensor test:
    # --- 4D Pipeline Test: [batch=2, heads=8, seq=1024, dim=128] ---
    print("\n--- 4D Pipeline Test ---")
    B, H, S, D = 2, 8, 1024, 128

    precond_4d = RandomPreconditioner(dim=D, seed=42).to(device)

    # verify rotation matrix is valid
    verify_results = precond_4d.verify(num_tests=1000)
    print("\nPreconditioner verify (rotation matrix sanity):")
    for metric, error_val in verify_results.items():
        print(f"  {metric}: {error_val:.2e}")

    # simulate raw KV embeddings and precondition
    kv_raw = torch.randn(B, H, S, D, device=device)
    kv_preconditioned = precond_4d.forward(kv_raw)
    print(f"\nRaw KV shape:            {list(kv_raw.shape)}")
    print(f"Preconditioned KV shape: {list(kv_preconditioned.shape)}")

    # verify_roundtrip on 4D preconditioned tensor
    polar_4d = PolarTransform(num_levels=4)
    result_4d = polar_4d.verify_roundtrip(kv_preconditioned)
    print(f"\nPolar roundtrip on 4D preconditioned tensor:")
    print(f"  max_reconstruction_error: {result_4d['max_reconstruction_error']:.2e}")
    print(f"  passed: {result_4d['passed']}")

    # intermediate shapes
    radius, angles = polar_4d.to_polar(kv_preconditioned)
    print(f"\nIntermediate shapes:")
    print(f"  input:     {list(kv_preconditioned.shape)}")
    print(f"  radius:    {list(radius.shape)}    (1 per group of 16)")
    print(f"  angles[0]: {list(angles[0].shape)}  (level 1: d/2  per token)")
    print(f"  angles[1]: {list(angles[1].shape)}   (level 2: d/4  per token)")
    print(f"  angles[2]: {list(angles[2].shape)}    (level 3: d/8  per token)")
    print(f"  angles[3]: {list(angles[3].shape)}     (level 4: d/16 per token)")
