"""Pace-Guided Multi-Scale Wavelet Refinement Branch for WeavePace."""

from __future__ import annotations

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from weavepace.models.wavelets import DualOrderTemporalBands


class CausalPaceWaveletCross(nn.Module):
    """Two-stage Pace -> Action multiscale wavelet refinement with FiLM and orthogonal band gates.

    Stage 1 (Pace Refinement):
        Decomposes pace via Order-1 Haar wavelets into coarse clean estimate and fine noisy
        details, predicts projected coarse/fine velocity residuals ``r_p``, and forms the
        refined clean pace estimate ``p_hat_0``.

    Stage 2 (Pace-Guided Action Refinement):
        Extracts per-step pace features (local block mean ``p_L`` over ``horizon // low_bins``
        steps, fine deviation ``p_H``, ``|p_H|``, forward/backward neighboring block mean
        differences ``dp_fwd, dp_bwd``, and noise levels ``sigma_A, sigma_p``), applies FiLM
        modulation to the fused action states, and gates coarse/fine Order-2 Alpert action
        residuals ``g_c, g_f in (0, 2)`` BEFORE orthogonal projection so time-varying gates never
        leak high frequencies into the coarse band.

    All residual output projections are zero-initialized so training starts identically from the
    base (unrefined) velocity field.
    """

    def __init__(
        self,
        hidden_width: int,
        adapter_width: int,
        motor_dim: int,
        pace_dim: int,
        horizon: int,
        low_bins: int,
    ):
        super().__init__()
        self.motor_dim = motor_dim
        self.pace_dim = pace_dim
        self.horizon = horizon
        self.low_bins = low_bins

        stride = max(1, horizon // low_bins)
        steps = torch.arange(horizon, dtype=torch.long)
        self.register_buffer("fwd_idx", (steps + stride).clamp_max(horizon - 1), persistent=False)
        self.register_buffer("bwd_idx", (steps - stride).clamp_min(0), persistent=False)

        # Stage 1: Order-1 Haar pace refinement
        self.pace_hidden = nn.Linear(hidden_width, adapter_width)
        self.pace_in = nn.Linear(2 * pace_dim, adapter_width, bias=False)
        self.pace_out = nn.Linear(adapter_width, 2 * pace_dim)
        nn.init.zeros_(self.pace_out.weight)
        nn.init.zeros_(self.pace_out.bias)

        # Stage 2: Order-2 Alpert motor refinement modulated by pace features + noise levels
        ctx_dim = 5 * pace_dim + 2
        self.motor_hidden = nn.Linear(hidden_width, adapter_width)
        self.motor_in = nn.Linear(2 * motor_dim, adapter_width, bias=False)
        self.film_mlp = nn.Sequential(
            nn.Linear(ctx_dim, adapter_width),
            nn.SiLU(),
            nn.Linear(adapter_width, 2 * adapter_width),
        )
        nn.init.normal_(self.film_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.film_mlp[-1].bias)

        gate_hidden = max(32, adapter_width // 2)
        self.gate_mlp = nn.Sequential(
            nn.Linear(ctx_dim, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, 2),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        self.motor_out = nn.Linear(adapter_width, 2 * motor_dim)
        nn.init.zeros_(self.motor_out.weight)
        nn.init.zeros_(self.motor_out.bias)

        self.last_gate_L_mean: Tensor | None = None
        self.last_gate_H_mean: Tensor | None = None

    def forward(
        self,
        suffix_out: Tensor,
        noisy_actions: Tensor,
        base_velocity: Tensor,
        action_time: Tensor,
        pace_time: Tensor,
        bands: DualOrderTemporalBands,
        *,
        intervention: dict | None = None,
    ) -> tuple[Tensor, Tensor]:
        noisy_m = bands.gather_motor(noisy_actions)
        noisy_p = bands.gather_pace(noisy_actions)
        vbase_m = bands.gather_motor(base_velocity)
        vbase_p = bands.gather_pace(base_velocity)

        t_a = action_time.float()[:, None, None]
        t_p = pace_time.float()[:, None, None]

        # Detached one-step clean estimates under each channel's noise schedule
        clean_m = (noisy_m - t_a * vbase_m).detach()
        clean_p = (noisy_p - t_p * vbase_p).detach()

        # Stage 1: Order-1 Haar pace refinement
        w_dtype = self.pace_hidden.weight.dtype
        h_in = suffix_out.to(w_dtype)
        z_p_low = bands.proj_pace_low(clean_p)
        z_p_high = bands.proj_pace_high(noisy_p)
        h_p = F.silu(
            self.pace_hidden(h_in)
            + self.pace_in(torch.cat((z_p_low, z_p_high), dim=-1).to(w_dtype))
        )
        dv_p_low, dv_p_high = self.pace_out(h_p).float().split(self.pace_dim, dim=-1)
        dv_p = bands.proj_pace_low(dv_p_low) + bands.proj_pace_high(dv_p_high)

        # Refined clean pace estimate -> per-step pace features c_pace
        v_p_refined = vbase_p + dv_p
        clean_p_refined = (noisy_p - t_p * v_p_refined).detach()
        p_low, p_high = bands.split_pace_direct(clean_p_refined)

        if intervention is not None:
            if "p_low" in intervention:
                p_low = torch.as_tensor(intervention["p_low"], device=p_low.device, dtype=p_low.dtype).expand_as(p_low)
            if "p_high" in intervention:
                p_high = torch.as_tensor(intervention["p_high"], device=p_high.device, dtype=p_high.dtype).expand_as(p_high)

        dp_fwd = p_low.index_select(1, self.fwd_idx) - p_low
        dp_bwd = p_low - p_low.index_select(1, self.bwd_idx)
        t_a_feat = t_a.expand(suffix_out.shape[0], self.horizon, 1)
        t_p_feat = t_p.expand(suffix_out.shape[0], self.horizon, 1)
        c_pace = torch.cat((p_low, p_high, p_high.abs(), dp_fwd, dp_bwd, t_a_feat, t_p_feat), dim=-1)
        c_pace_dtype = c_pace.to(w_dtype)

        # Stage 2: Order-2 Alpert motor refinement under Pace-Time FiLM + pre-projection band gates
        z_m_low = bands.proj_motor_low(clean_m)
        z_m_high = bands.proj_motor_high(noisy_m)
        u_m = self.motor_hidden(h_in) + self.motor_in(
            torch.cat((z_m_low, z_m_high), dim=-1).to(w_dtype)
        )
        gamma, beta = self.film_mlp(c_pace_dtype).chunk(2, dim=-1)
        h_m = F.silu((1.0 + torch.tanh(gamma)) * u_m + beta)

        dv_m_low, dv_m_high = self.motor_out(h_m).float().split(self.motor_dim, dim=-1)
        eta_low, eta_high = self.gate_mlp(c_pace_dtype).float().chunk(2, dim=-1)
        g_low = 2.0 * torch.sigmoid(eta_low)
        g_high = 2.0 * torch.sigmoid(eta_high)

        if intervention is not None:
            if "g_low" in intervention:
                g_low = torch.as_tensor(intervention["g_low"], device=g_low.device, dtype=g_low.dtype).expand_as(g_low)
            if "g_high" in intervention:
                g_high = torch.as_tensor(intervention["g_high"], device=g_high.device, dtype=g_high.dtype).expand_as(g_high)

        self.last_gate_L_mean = g_low.detach().mean()
        self.last_gate_H_mean = g_high.detach().mean()

        dv_m = bands.proj_motor_low(g_low * dv_m_low) + bands.proj_motor_high(g_high * dv_m_high)
        return dv_m, dv_p
