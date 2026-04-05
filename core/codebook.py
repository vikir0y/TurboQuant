"""
Step 3: Angle Codebook Construction

Builds optimal quantization codebooks for each level of the polar transform.
This is where the analytical insight pays off: because we know the exact
distribution of angles after random preconditioning, we can precompute
optimal codebooks without ever seeing any data.

ANGLE DISTRIBUTIONS (Lemma 2, PolarQuant paper):

After random preconditioning, angles at each level follow:
  Level 1: Uniform over [0, 2*pi)
  Level ell (ell >= 2): f(psi) proportional to sin^(2^(ell-1) - 1)(2*psi)
                         over [0, pi/2]

As ell increases, this distribution becomes increasingly concentrated
around pi/4. This is why deeper levels need fewer bits — the angles
are more predictable.

CODEBOOK CONSTRUCTION:
We solve a 1D k-means problem: partition the angle range into 2^b intervals
and find centroids that minimize mean squared quantization error under the
known distribution. This is done by:
  1. Sampling many points from the analytical distribution
  2. Running k-means++ to find optimal centroids
  3. Computing interval boundaries as midpoints between consecutive centroids

The codebooks are computed ONCE offline and reused for all inputs.

Reference: PolarQuant paper, Section 3.3 and Eq. (4)
"""

import torch
import numpy as np
import math
from typing import List, Tuple, Optional
from sklearn.cluster import KMeans


class AngleCodebook:
    """
    Manages quantization codebooks for each polar transform level.

    Each codebook consists of:
      - centroids: the representative angle values (2^b of them)
      - boundaries: the decision boundaries between adjacent centroids

    Given an angle, quantization finds the nearest centroid.
    Dequantization replaces the angle with its centroid value.
    """

    def __init__(
        self,
        num_levels: int = 4,
        bits_per_level: Optional[List[int]] = None,
        num_samples: int = 100_000,
        seed: int = 42,
    ):
        """
        Args:
            num_levels: Number of polar transform levels (L).
            bits_per_level: Bits for each level. Default: [4, 2, 2, 2].
            num_samples: Number of samples from the analytical distribution
                         used to find optimal centroids via k-means.
            seed: Random seed for reproducible codebook construction.
        """
        self.num_levels = num_levels
        self.bits_per_level = bits_per_level or [4, 2, 2, 2]
        self.num_samples = num_samples

        # Build codebooks for each level
        self.centroids: List[torch.Tensor] = []
        self.boundaries: List[torch.Tensor] = []

        rng = np.random.RandomState(seed)

        for level in range(num_levels):
            bits = self.bits_per_level[level]
            n_centroids = 2 ** bits

            if level == 0:
                # Level 1: uniform distribution over [0, 2*pi)
                # Optimal uniform quantizer: evenly spaced centroids
                # (k-means on uniform = uniform grid, but we run k-means anyway
                #  for generality and to handle non-uniform cases cleanly)
                samples = rng.uniform(0, 2 * math.pi, size=num_samples)
            else:
                # Level ell >= 2: distribution f(psi) ∝ sin^(2^(ell-1)-1)(2*psi)
                # on [0, pi/2].
                # We use rejection sampling from this known density.
                samples = self._sample_angle_distribution(
                    level=level + 1,  # 1-indexed level (level 0 in code = level 1 in paper)
                    num_samples=num_samples,
                    rng=rng,
                )

            # Run k-means to find optimal centroids
            # k-means on 1D data is the optimal solution to the continuous
            # k-means problem (Eq. 4 in the paper) when approximated by samples.
            samples_2d = samples.reshape(-1, 1)  # sklearn needs 2D input
            kmeans = KMeans(
                n_clusters=n_centroids,
                init="k-means++",
                n_init=10,
                random_state=seed,
            )
            kmeans.fit(samples_2d)

            # Sort centroids (they represent ordered angle values)
            centroids = np.sort(kmeans.cluster_centers_.flatten())

            # Compute decision boundaries as midpoints between consecutive centroids
            boundaries = (centroids[:-1] + centroids[1:]) / 2.0

            self.centroids.append(torch.tensor(centroids, dtype=torch.float32))
            self.boundaries.append(torch.tensor(boundaries, dtype=torch.float32))

    def _sample_angle_distribution(
        self, level: int, num_samples: int, rng: np.random.RandomState
    ) -> np.ndarray:
        """
        Sample from f(psi) ∝ sin^(2^(level-1) - 1)(2*psi) on [0, pi/2].

        Uses rejection sampling:
          1. Propose psi ~ Uniform[0, pi/2]
          2. Accept with probability f(psi) / f_max
          3. Repeat until we have enough samples

        The density peaks at psi = pi/4 where sin(2*psi) = sin(pi/2) = 1.
        So f_max = 1 (since sin^k(pi/2) = 1 for any k).

        Args:
            level: The level index (1-indexed, so level=2 means the paper's ell=2)
            num_samples: How many samples to generate
            rng: Numpy random state
        """
        exponent = 2 ** (level - 1) - 1  # 2^(ell-1) - 1

        if exponent == 0:
            # sin^0 = 1, so uniform on [0, pi/2]
            return rng.uniform(0, math.pi / 2, size=num_samples)

        # Rejection sampling
        samples = []
        batch_size = num_samples * 4  # oversample to account for rejections

        while len(samples) < num_samples:
            # Propose from uniform
            proposals = rng.uniform(0, math.pi / 2, size=batch_size)

            # Acceptance probability: sin^exponent(2*psi)
            # Max value is 1 (at psi=pi/4), so no normalization needed
            accept_prob = np.sin(2 * proposals) ** exponent

            # Accept/reject
            u = rng.uniform(0, 1, size=batch_size)
            accepted = proposals[u < accept_prob]
            samples.extend(accepted.tolist())

        return np.array(samples[:num_samples])

    def quantize(
        self, angles: torch.Tensor, level: int
    ) -> torch.Tensor:
        """
        Quantize angle values to their nearest centroid index.

        Args:
            angles: Angle tensor of any shape.
            level: Which level's codebook to use (0-indexed).

        Returns:
            Integer tensor of same shape, containing centroid indices
            in range [0, 2^bits - 1].
        """
        centroids = self.centroids[level].to(angles.device)

        # Compute distance from each angle to each centroid
        # angles: [...], centroids: [K] -> distances: [..., K]
        distances = (angles.unsqueeze(-1) - centroids).abs()

        # Find nearest centroid
        indices = distances.argmin(dim=-1)
        return indices

    def dequantize(
        self, indices: torch.Tensor, level: int
    ) -> torch.Tensor:
        """
        Replace centroid indices with their angle values.

        Args:
            indices: Integer tensor of centroid indices.
            level: Which level's codebook to use (0-indexed).

        Returns:
            Angle tensor of same shape with centroid values.
        """
        centroids = self.centroids[level].to(indices.device)
        return centroids[indices.long()]

    def compute_quantization_mse(self, level: int, num_test: int = 50_000) -> float:
        """
        Estimate the MSE of quantizing angles at a given level.

        Draws fresh samples from the analytical distribution and measures
        the average squared error after quantize -> dequantize.

        Returns:
            Mean squared quantization error.
        """
        rng = np.random.RandomState(123)

        if level == 0:
            samples = np.random.uniform(0, 2 * math.pi, size=num_test)
        else:
            samples = self._sample_angle_distribution(level + 1, num_test, rng)

        angles = torch.tensor(samples, dtype=torch.float32)
        indices = self.quantize(angles, level)
        reconstructed = self.dequantize(indices, level)
        mse = ((angles - reconstructed) ** 2).mean().item()
        return mse

    def to(self, device: torch.device) -> "AngleCodebook":
        """Move all codebook tensors to a device."""
        self.centroids = [c.to(device) for c in self.centroids]
        self.boundaries = [b.to(device) for b in self.boundaries]
        return self
