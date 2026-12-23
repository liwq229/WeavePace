"""Orthonormal wavelet bases (Order-1 Haar, Order-2 Alpert) and Pace-First probability paths."""

from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch import Tensor
from torch import nn


def make_haar_matrix(n: int) -> np.ndarray:
    """Orthonormal Order-1 Haar analysis matrix ``[n, n]``, ordered coarse to fine."""
    if n < 2 or n & (n - 1):
        raise ValueError(f"Haar requires a power-of-two horizon >= 2, got {n}")
    matrix = np.ones((1, 1), dtype=np.float64)
    while len(matrix) < n:
        width = len(matrix)
        matrix = np.concatenate(
            [np.kron(matrix, [1.0, 1.0]), np.kron(np.eye(width), [1.0, -1.0])],
            axis=0,
        ) / np.sqrt(2.0)
    return matrix.astype(np.float32)


def make_alpert2_matrix(n: int) -> np.ndarray:
    """Orthonormal Order-2 Alpert multiwavelet analysis matrix ``[n, n]``, ordered coarse to fine.

    For power-of-two ``n >= 4``:
    - Rows ``0..1`` span global constant + linear ramp on ``[0..n-1]``.
    - Rows ``0..2*B-1`` (for any power-of-two ``2*B <= n``) span all piecewise-linear
      functions on ``B`` dyadic blocks of length ``n / B`` (exact vanishing moments 0 and 1).
    """
    if n < 4 or n & (n - 1):
        raise ValueError(f"Alpert-2 requires a power-of-two horizon >= 4, got {n}")

    def block_scaling(m: int) -> np.ndarray:
        x = np.arange(m, dtype=np.float64)
        x = x - x.mean()
        v0 = np.ones(m, dtype=np.float64) / np.sqrt(m)
        v1 = x / np.linalg.norm(x)
        return np.stack([v0, v1], axis=0)

    rows = [block_scaling(n)]
    n_blocks = 1
    while n // (2 * n_blocks) >= 2:
        m = n // n_blocks
        half = m // 2
        parent = block_scaling(m)
        children = np.zeros((4, m), dtype=np.float64)
        children[:2, :half] = block_scaling(half)
        children[2:, half:] = block_scaling(half)
        # Symmetric V-wavelet (orthogonal to both constant and linear parent rows).
        w_even = (children[1] - children[3]) / np.sqrt(2.0)
        # Antisymmetric detail orthogonalized against parent linear row.
        o1 = (children[1] + children[3]) / np.sqrt(2.0)
        w_odd = o1 - float(o1 @ parent[1]) * parent[1]
        w_odd = w_odd / np.linalg.norm(w_odd)
        w_block = np.stack([w_even, w_odd], axis=0)
        rows.append(np.kron(np.eye(n_blocks, dtype=np.float64), w_block))
        n_blocks *= 2
    return np.concatenate(rows, axis=0).astype(np.float32)


@contextlib.contextmanager
def exact_transform(device_type: str):
    """Force full FP32 precision for orthonormal wavelet projections (immune to bf16 autocast)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


def band_clock(time: Tensor, power: float, mix: Tensor) -> tuple[Tensor, Tensor]:
    """Blend synchronous clock ``s`` into ``s**power``: ``sigma(s) = (1 - mu)*s + mu*s**power``."""
    sigma = time + mix * (time**power - time)
    d_sigma = 1.0 + mix * (power * time ** (power - 1.0) - 1.0)
    return sigma, d_sigma


def band_clock_increment(time: Tensor, dt: Tensor, power: float, mix: Tensor) -> Tensor:
    """Exact telescoping clock step ``sigma(s + dt) - sigma(s)`` for Euler ODE integration."""
    if power == 1.0:
        return torch.ones_like(time) * dt
    next_time = (time + dt).clamp_min(0.0)
    return dt + mix * (next_time**power - time**power - dt)


class DualOrderTemporalBands(nn.Module):
    """Physics-matched dual-order orthonormal wavelet subspaces:
    Order-2 Alpert multiwavelets for actions + Order-1 Haar wavelets for pace.

    Motor actions follow the linear clock ``sigma_A(s) = s`` while pace follows the
    leading Pace-First clock ``sigma_p(s) = (1 - mu) s + mu s^2`` with exact telescoping integration.
    """

    def __init__(
        self,
        horizon: int,
        motor_indices: tuple[int, ...],
        pace_indices: tuple[int, ...],
        low_bins: int,
        motor_transform: str = "alpert2",
        pace_transform: str = "haar",
    ):
        super().__init__()
        if not 0 < low_bins < horizon:
            raise ValueError("low_bins must leave both coarse and fine bands nonempty")
        if not motor_indices or not pace_indices:
            raise ValueError("DualOrderTemporalBands requires nonempty motor and pace index sets")
        if set(motor_indices) & set(pace_indices):
            raise ValueError("motor_indices and pace_indices must be disjoint")

        if motor_transform == "alpert2":
            if low_bins < 2 or (low_bins & (low_bins - 1)):
                raise ValueError("Alpert-2 low_bins must be a power of two >= 2")
            motor_matrix = make_alpert2_matrix(horizon)
        elif motor_transform == "haar":
            if low_bins & (low_bins - 1):
                raise ValueError("Haar low_bins must be a power of two")
            motor_matrix = make_haar_matrix(horizon)
        else:
            raise ValueError(f"Unsupported motor transform: {motor_transform!r}")

        if pace_transform != "haar":
            raise ValueError(f"Unsupported pace transform: {pace_transform!r}")
        if low_bins & (low_bins - 1):
            raise ValueError("Pace Haar low_bins must be a power of two")
        pace_matrix = make_haar_matrix(horizon)

        self.horizon = horizon
        self.low_bins = low_bins
        self.motor_dim = len(motor_indices)
        self.pace_dim = len(pace_indices)
        self._motor_matrix = motor_matrix
        self._pace_matrix = pace_matrix
        self._required_action_dim = max(max(motor_indices), max(pace_indices)) + 1

        self.register_buffer("motor_basis", torch.from_numpy(motor_matrix.copy()), persistent=False)
        self.register_buffer("pace_basis", torch.from_numpy(pace_matrix.copy()), persistent=False)
        self.register_buffer("motor_indices", torch.tensor(motor_indices, dtype=torch.long), persistent=False)
        self.register_buffer("pace_indices", torch.tensor(pace_indices, dtype=torch.long), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        # Preserve exact FP32 orthonormal geometry across .to(bfloat16) and device moves.
        self.motor_basis = torch.as_tensor(self._motor_matrix, device=self.motor_basis.device, dtype=torch.float32)
        self.pace_basis = torch.as_tensor(self._pace_matrix, device=self.pace_basis.device, dtype=torch.float32)
        return result

    def gather_motor(self, actions: Tensor) -> Tensor:
        if actions.shape[-1] < self._required_action_dim:
            raise ValueError("Action width does not contain all motor indices")
        return actions.index_select(-1, self.motor_indices).float()

    def gather_pace(self, actions: Tensor) -> Tensor:
        if actions.shape[-1] < self._required_action_dim:
            raise ValueError("Action width does not contain all pace indices")
        return actions.index_select(-1, self.pace_indices).float()

    def scatter_joint(self, motor: Tensor, pace: Tensor, reference: Tensor) -> Tensor:
        out = torch.zeros_like(reference, dtype=torch.float32)
        out = out.index_copy(-1, self.motor_indices, motor.float())
        out = out.index_copy(-1, self.pace_indices, pace.float())
        return out

    def encode_motor(self, motor: Tensor) -> Tensor:
        with exact_transform(motor.device.type):
            return torch.einsum("kh,...hd->...kd", self.motor_basis, motor.float())

    def decode_motor(self, coeffs: Tensor) -> Tensor:
        with exact_transform(coeffs.device.type):
            return torch.einsum("kh,...kd->...hd", self.motor_basis, coeffs.float())

    def encode_pace(self, pace: Tensor) -> Tensor:
        with exact_transform(pace.device.type):
            return torch.einsum("kh,...hd->...kd", self.pace_basis, pace.float())

    def decode_pace(self, coeffs: Tensor) -> Tensor:
        with exact_transform(coeffs.device.type):
            return torch.einsum("kh,...kd->...hd", self.pace_basis, coeffs.float())

    def proj_motor_low(self, motor: Tensor) -> Tensor:
        if motor.shape[-2] != self.horizon:
            raise ValueError("Motor tensor horizon mismatch")
        with exact_transform(motor.device.type):
            basis = self.motor_basis[: self.low_bins]
            coeffs = torch.einsum("kh,...hd->...kd", basis, motor.float())
            return torch.einsum("kh,...kd->...hd", basis, coeffs)

    def proj_motor_high(self, motor: Tensor) -> Tensor:
        return motor.float() - self.proj_motor_low(motor)

    def split_motor_direct(self, motor: Tensor) -> tuple[Tensor, Tensor]:
        low = self.proj_motor_low(motor)
        return low, motor.float() - low

    def proj_pace_low(self, pace: Tensor) -> Tensor:
        if pace.shape[-2] != self.horizon:
            raise ValueError("Pace tensor horizon mismatch")
        with exact_transform(pace.device.type):
            basis = self.pace_basis[: self.low_bins]
            coeffs = torch.einsum("kh,...hd->...kd", basis, pace.float())
            return torch.einsum("kh,...kd->...hd", basis, coeffs)

    def proj_pace_high(self, pace: Tensor) -> Tensor:
        return pace.float() - self.proj_pace_low(pace)

    def split_pace_direct(self, pace: Tensor) -> tuple[Tensor, Tensor]:
        low = self.proj_pace_low(pace)
        return low, pace.float() - low

    def path_sample_pace_first(
        self,
        actions: Tensor,
        noise: Tensor,
        time: Tensor,
        pace_time: Tensor,
    ) -> Tensor:
        """Linear flow interpolation for actions (sigma_A = s) and leading clock for pace (sigma_p)."""
        t = time[..., None, None].float()
        x = (1.0 - t) * actions.float() + t * noise.float()
        tp = pace_time[..., None, None].float()
        pace_a = self.gather_pace(actions)
        pace_n = self.gather_pace(noise)
        pace_x = (1.0 - tp) * pace_a + tp * pace_n
        return x.index_copy(-1, self.pace_indices, pace_x)

    def integrate_pace_first(
        self,
        actions: Tensor,
        per_clock_velocity: Tensor,
        time: Tensor,
        dt: float | Tensor,
        pace_power: float,
        mix: Tensor,
    ) -> Tensor:
        """Exact telescoping Euler update for both action and pace channels."""
        dt_t = torch.as_tensor(dt, dtype=torch.float32, device=time.device)
        if dt_t.ndim == 0:
            dt_t = dt_t.expand_as(time)
        delta_pace = band_clock_increment(time.float(), dt_t, pace_power, mix.float())
        out = actions.float() + dt_t[..., None, None] * per_clock_velocity.float()
        pace_x = self.gather_pace(actions) + delta_pace[..., None, None] * self.gather_pace(per_clock_velocity)
        return out.index_copy(-1, self.pace_indices, pace_x)
