"""Pure-Python configuration dataclasses for WeavePace (3D Push-T & Simulated Pouring)."""

from __future__ import annotations

import dataclasses
from typing import Literal

from weavepace.models.gemma_config import Variant


@dataclasses.dataclass(frozen=True)
class WeavePaceConfig:
    """Configuration for WeavePace (Multiscale Wavelet Flow on pretrained pi0.5)."""

    task: Literal["pusht_3d", "sim_pour"] = "pusht_3d"

    # Backbone architecture (pretrained pi0.5: PaliGemma-2B + Gemma-300M Action Expert)
    paligemma_variant: Variant = "gemma_2b"
    action_expert_variant: Variant = "gemma_300m"
    dtype: Literal["bfloat16", "float32"] = "float32"

    # Action chunk & tokenization geometry
    action_dim: int = 32
    action_horizon: int = 16
    max_token_len: int = 200
    state_dim: int = 14

    # Dual-order orthonormal wavelet subspaces: Order-2 Alpert (actions) + Order-1 Haar (pace)
    motor_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    pace_indices: tuple[int, ...] = (7,)
    motor_transform: Literal["alpert2", "haar"] = "alpert2"
    pace_transform: Literal["haar"] = "haar"
    low_bins: int = 4
    adapter_width: int = 128

    # Asymmetric Pace-First flow schedule: sigma_A(s) = s, sigma_p(s) = (1 - mu) s + mu s^pace_power
    pace_power: float = 2.0
    sync_steps: int = 250
    ramp_steps: int = 500
    cross_band: bool = True

    # Speed scaling conditioning bounds
    alpha_min: float = 1.0
    alpha_max: float = 2.5

    @property
    def valid_channels(self) -> int:
        return len(self.motor_indices) + len(self.pace_indices)

    def validate(self) -> None:
        if self.action_horizon < 4 or (self.action_horizon & (self.action_horizon - 1)):
            raise ValueError(f"action_horizon must be a power of two >= 4, got {self.action_horizon}")
        if not 0 < self.low_bins < self.action_horizon:
            raise ValueError(f"low_bins must be in (0, {self.action_horizon}), got {self.low_bins}")
        if self.low_bins < 2 or (self.low_bins & (self.low_bins - 1)):
            raise ValueError(f"low_bins must be a power of two >= 2 for Alpert-2/Haar, got {self.low_bins}")
        if not self.motor_indices or not self.pace_indices:
            raise ValueError("motor_indices and pace_indices must both be non-empty")
        if set(self.motor_indices) & set(self.pace_indices):
            raise ValueError("motor_indices and pace_indices must be disjoint")
        if max(max(self.motor_indices), max(self.pace_indices)) >= self.action_dim:
            raise ValueError("active channel indices exceed action_dim")
        if not 1.0 <= self.pace_power <= 4.0:
            raise ValueError(f"pace_power must be in [1.0, 4.0], got {self.pace_power}")
        if self.sync_steps < 0 or self.ramp_steps < 0:
            raise ValueError("sync_steps and ramp_steps must be non-negative")


def pusht_3d_config(**overrides) -> WeavePaceConfig:
    """WeavePace configuration for ManiSkill3 3D Push-T (7-DoF joints + 1 pace channel)."""
    cfg = WeavePaceConfig(
        task="pusht_3d",
        state_dim=14,
        motor_indices=(0, 1, 2, 3, 4, 5, 6),
        pace_indices=(7,),
        motor_transform="alpert2",
        pace_transform="haar",
        low_bins=4,
        adapter_width=128,
        pace_power=2.0,
        sync_steps=250,
        ramp_steps=500,
        cross_band=True,
        alpha_min=1.0,
        alpha_max=2.5,
    )
    cfg = dataclasses.replace(cfg, **overrides)
    cfg.validate()
    return cfg


def sim_pour_config(**overrides) -> WeavePaceConfig:
    """WeavePace configuration for MuJoCo Simulated Fluid Pouring (7 joints + jaw + 1 pace channel)."""
    cfg = WeavePaceConfig(
        task="sim_pour",
        state_dim=8,
        motor_indices=(0, 1, 2, 3, 4, 5, 6, 7),
        pace_indices=(8,),
        motor_transform="alpert2",
        pace_transform="haar",
        low_bins=4,
        adapter_width=128,
        pace_power=2.0,
        sync_steps=500,
        ramp_steps=500,
        cross_band=True,
        alpha_min=1.0,
        alpha_max=2.5,
    )
    cfg = dataclasses.replace(cfg, **overrides)
    cfg.validate()
    return cfg
