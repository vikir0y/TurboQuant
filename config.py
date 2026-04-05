"""
Centralized configuration for the PolarQuant + QJL cascade.

Every hyperparameter is documented with its paper reference and rationale.
Changing values here propagates everywhere — no magic numbers in other files.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PolarQuantConfig:
    """
    PolarQuant hyperparameters.

    Reference: PolarQuant paper, Section 4.1 "Practical Implementation"

    The polar transform groups coordinates into blocks of 2^num_levels.
    Within each block, it recursively converts Cartesian -> Polar coordinates,
    producing angles that get quantized and one radius stored in fp16.
    """

    # Number of recursive levels in the polar transform.
    # L=4 means groups of 16 coordinates -> 15 angles + 1 radius.
    num_levels: int = 4

    # Bits allocated to each quantization level.
    # Level 1 angles range over [0, 2pi) — 4x wider than levels 2+.
    # Levels 2+ angles range over [0, pi/2] — concentrated near pi/4.
    bits_per_level: List[int] = field(default_factory=lambda: [4, 2, 2, 2])

    # Use offline (precomputed) or online (per-input k-means) codebooks.
    use_online_codebook: bool = False

    # Samples for offline codebook construction from analytical distribution.
    offline_codebook_samples: int = 100_000

    # Apply random rotation before polar transform.
    use_preconditioning: bool = True

    @property
    def group_size(self) -> int:
        return 2 ** self.num_levels

    @property
    def bits_per_coord(self) -> float:
        """Effective bits per coordinate including fp16 radius overhead."""
        angle_bits = sum(
            (self.group_size // (2 ** ell)) * b
            for ell, b in enumerate(self.bits_per_level, start=1)
        )
        return (16 + angle_bits) / self.group_size


@dataclass
class QJLConfig:
    """
    QJL (Quantized Johnson-Lindenstrauss) hyperparameters.

    In the cascade, QJL operates on the RESIDUAL after PolarQuant.
    Reference: QJL paper, Definition 3.1 and Algorithm 1
    """

    # Projection dimension. sign(S*r) produces m bits per residual vector.
    # m = head_dim gives 1 bit per original coordinate for the residual.
    projection_dim: Optional[int] = None  # Set to head_dim at runtime

    # Number of key channels treated as outliers (quantized separately).
    num_outlier_channels: int = 0

    # Orthogonalize JL matrix rows via QR. Always improves performance.
    orthogonalize: bool = True


@dataclass
class ValueQuantConfig:
    """Value cache quantization — standard per-token min-max."""

    bits: int = 2
    group_size: int = 0  # 0 = per-token


@dataclass
class AttentionConfig:
    """Model-level attention geometry."""

    head_dim: int = 128
    num_heads: int = 8
    num_kv_heads: int = 8


@dataclass
class Config:
    """Master config that wires sub-configs together."""

    polar: PolarQuantConfig = field(default_factory=PolarQuantConfig)
    qjl: QJLConfig = field(default_factory=QJLConfig)
    value: ValueQuantConfig = field(default_factory=ValueQuantConfig)
    attn: AttentionConfig = field(default_factory=AttentionConfig)

    def __post_init__(self):
        if self.qjl.projection_dim is None:
            self.qjl.projection_dim = self.attn.head_dim

        assert self.attn.head_dim % self.polar.group_size == 0, (
            f"head_dim={self.attn.head_dim} must be divisible by "
            f"polar group_size={self.polar.group_size}"
        )
        assert len(self.polar.bits_per_level) == self.polar.num_levels
        assert self.attn.num_heads % self.attn.num_kv_heads == 0
