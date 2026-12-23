"""Standalone CPU unit & integration test suite for WeavePace."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import safetensors.torch
import torch

if not torch.cuda.is_available():
    sys.modules.setdefault("triton", None)

from weavepace.models.config import pusht_3d_config, sim_pour_config
from weavepace.models.wavelets import DualOrderTemporalBands, band_clock, make_alpert2_matrix, make_haar_matrix
from weavepace.models.weavepace_pytorch import PushT3DWeavePacePytorch, SimPourWeavePacePytorch
from weavepace.training.checkpoint import convert_checkpoint_to_bf16, load_inference_checkpoint


def test_wavelet_orthonormality_and_vanishing_moments() -> None:
    for n in (4, 8, 16, 32):
        W_a = make_alpert2_matrix(n).astype(np.float64)
        W_h = make_haar_matrix(n).astype(np.float64)
        assert np.max(np.abs(W_a @ W_a.T - np.eye(n))) < 1e-6
        assert np.max(np.abs(W_a.T @ W_a - np.eye(n))) < 1e-6
        assert np.max(np.abs(W_h @ W_h.T - np.eye(n))) < 1e-6

    bands = DualOrderTemporalBands(
        horizon=16,
        motor_indices=(0, 1, 2, 3, 4, 5, 6),
        pace_indices=(7,),
        low_bins=4,
        motor_transform="alpert2",
        pace_transform="haar",
    )

    # Order-2 Alpert annihilates global linear ramps and piecewise-linear signals on [0:8] and [8:16]
    t = torch.arange(16, dtype=torch.float32)
    ramp = (0.3 + 0.7 * t)[:, None].expand(16, 7).unsqueeze(0)
    pieces = torch.zeros(1, 16, 7)
    pieces[0, :8] = (1.0 + 0.5 * torch.arange(8))[:, None]
    pieces[0, 8:] = (-2.0 - 0.25 * torch.arange(8))[:, None]
    assert float(bands.proj_motor_high(ramp).abs().max()) < 1e-5
    assert float(bands.proj_motor_high(pieces).abs().max()) < 1e-5

    # Haar retains nonzero detail on linear ramp but annihilates 4-step piecewise-constant plateaus
    pace_ramp = (0.3 + 0.7 * t).view(1, 16, 1)
    assert float(bands.proj_pace_high(pace_ramp).abs().max()) > 1e-2
    plateau = torch.tensor([1.0] * 4 + [2.5] * 4 + [1.0] * 4 + [1.5] * 4).view(1, 16, 1)
    assert float(bands.proj_pace_high(plateau).abs().max()) < 1e-6

    # FP32 basis survives .to(bfloat16)
    bands.to(dtype=torch.bfloat16)
    assert bands.motor_basis.dtype == torch.float32
    assert bands.pace_basis.dtype == torch.float32


def test_pace_first_clock_and_exact_telescoping_euler() -> None:
    bands = DualOrderTemporalBands(16, tuple(range(7)), (7,), 4, "alpert2", "haar")
    mix = torch.tensor(1.0, dtype=torch.float32)
    s = torch.tensor([0.5])
    sigma_p, _ = band_clock(s, 2.0, mix)
    assert abs(float(sigma_p.item()) - 0.25) < 1e-6

    # Constant true velocity u = eps - X0 must be recovered exactly in 10 Euler steps
    torch.manual_seed(0)
    x0 = torch.randn(2, 16, 32)
    x0[..., 8:] = 0.0
    eps = torch.randn(2, 16, 32)
    eps[..., 8:] = 0.0
    u_true = eps - x0
    x = eps.clone()
    for step in range(10):
        t = torch.full((2,), 1.0 - step / 10.0)
        x = bands.integrate_pace_first(x, u_true, t, -0.1, 2.0, mix)
    assert float((x[..., :8] - x0[..., :8]).abs().max()) < 1e-5


def test_pusht_3d_model_forward_backward_inference_and_bf16_roundtrip() -> None:
    torch.manual_seed(42)
    cfg = pusht_3d_config(paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    model = PushT3DWeavePacePytorch(cfg)

    # The time, pace, and motor output weights start at zero.
    assert float(model.spectral_time_out.weight.abs().max()) == 0.0
    assert float(model.spectral_cross_causal.pace_out.weight.abs().max()) == 0.0
    assert float(model.spectral_cross_causal.motor_out.weight.abs().max()) == 0.0

    # Verify pace-clock ramp schedule
    model.set_training_step(0)
    assert float(model.spectral_path_mix.item()) == 0.0
    model.set_training_step(250 + 250)
    assert abs(float(model.spectral_path_mix.item()) - 0.5) < 1e-6
    model.set_training_step(750)
    assert float(model.spectral_path_mix.item()) == 1.0

    B = 2
    obs = SimpleNamespace(
        images={
            "base_camera": torch.randint(0, 255, (B, 224, 224, 3), dtype=torch.uint8),
            "hand_camera": torch.randint(0, 255, (B, 224, 224, 3), dtype=torch.uint8),
        },
        state=torch.randn(B, 14),
        tokenized_prompt=torch.randint(1, 100, (B, 16), dtype=torch.long),
        tokenized_prompt_mask=torch.ones(B, 16, dtype=torch.bool),
        alpha_condition=torch.tensor([1.0, 2.5], dtype=torch.float32),
        action_target_mask=torch.ones(B, 16, dtype=torch.bool),
    )
    actions = torch.zeros(B, 16, 32)
    actions[..., :8] = torch.randn(B, 16, 8)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        loss, metrics = model(obs, actions)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    # Both refinement heads should have moved away from zero after training.
    assert model.spectral_cross_causal.motor_out.weight.abs().sum() > 0
    assert model.spectral_cross_causal.pace_out.weight.abs().sum() > 0

    # Check causal p_low intervention changes motor output
    h = torch.randn(1, 16, 64)
    noisy = torch.randn(1, 16, 32)
    vbase = torch.randn(1, 16, 32)
    t_a = torch.tensor([0.5])
    t_p = torch.tensor([0.25])
    dv_a, _ = model.spectral_cross_causal(h, noisy, vbase, t_a, t_p, model.spectral_dual_bands, intervention={"p_low": -0.5})
    dv_b, _ = model.spectral_cross_causal(h, noisy, vbase, t_a, t_p, model.spectral_dual_bands, intervention={"p_low": 1.0})
    assert float((dv_a - dv_b).abs().max()) > 0.0

    # Check sample_actions & BF16 conversion + reload round-trip
    model.eval()
    noise = torch.randn(B, 16, 32)
    out = model.sample_actions("cpu", obs, noise=noise, num_steps=10)
    assert out.shape == (B, 16, 32) and torch.isfinite(out).all()
    assert float(out[..., 8:].abs().max()) == 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fp32_path = tmp_dir / "fp32.safetensors"
        safetensors.torch.save_model(model, str(fp32_path))
        ckpt_dir = tmp_dir / "bf16_ckpt"
        info = convert_checkpoint_to_bf16(fp32_path, ckpt_dir / "model.safetensors")
        (ckpt_dir / "normalization.json").write_text('{"state_mean":[0],"state_std":[1],"joint_mean":[0],"joint_std":[1]}\n')
        (ckpt_dir / "config.json").write_text(
            '{"task":"pusht_3d","step":10,"model_sha256":"' + info["sha256"] + '","model_config":'
            '{"task":"pusht_3d","paligemma_variant":"dummy","action_expert_variant":"dummy","dtype":"float32",'
            '"state_dim":14,"motor_indices":[0,1,2,3,4,5,6],"pace_indices":[7]}}\n'
        )
        reloaded, _, _ = load_inference_checkpoint(ckpt_dir, device="cpu")
        out2 = reloaded.sample_actions("cpu", obs, noise=noise, num_steps=10)
        assert float((out - out2).abs().max()) < 0.05


def test_sim_pour_model_forward_and_inference() -> None:
    torch.manual_seed(7)
    cfg = sim_pour_config(paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    model = SimPourWeavePacePytorch(cfg)
    model.set_training_step(2000)
    assert float(model.spectral_path_mix.item()) == 1.0

    B = 2
    obs = SimpleNamespace(
        images={
            "external": torch.randint(0, 255, (B, 384, 384, 3), dtype=torch.uint8),
            "cup_close": torch.randint(0, 255, (B, 384, 384, 3), dtype=torch.uint8),
            "wrist": torch.randint(0, 255, (B, 384, 384, 3), dtype=torch.uint8),
        },
        state=torch.randn(B, 8),
        tokenized_prompt=torch.randint(1, 100, (B, 16), dtype=torch.long),
        tokenized_prompt_mask=torch.ones(B, 16, dtype=torch.bool),
        alpha_condition=torch.tensor([1.0, 2.5], dtype=torch.float32),
        action_target_mask=torch.ones(B, 16, dtype=torch.bool),
    )
    actions = torch.zeros(B, 16, 32)
    actions[..., :9] = torch.randn(B, 16, 9)

    loss, metrics = model(obs, actions)
    assert torch.isfinite(loss) and "robot_fm" in metrics and "nu_fm" in metrics
    loss.backward()

    model.eval()
    noise = torch.randn(B, 16, 32)
    out = model.sample_actions("cpu", obs, noise=noise, num_steps=10)
    assert out.shape == (B, 16, 32) and torch.isfinite(out).all()
    assert float(out[..., 9:].abs().max()) == 0.0
    assert float(out[..., 8].abs().max()) <= 1.0 + 1e-6


if __name__ == "__main__":
    test_wavelet_orthonormality_and_vanishing_moments()
    print("PASS: test_wavelet_orthonormality_and_vanishing_moments")
    test_pace_first_clock_and_exact_telescoping_euler()
    print("PASS: test_pace_first_clock_and_exact_telescoping_euler")
    test_pusht_3d_model_forward_backward_inference_and_bf16_roundtrip()
    print("PASS: test_pusht_3d_model_forward_backward_inference_and_bf16_roundtrip")
    test_sim_pour_model_forward_and_inference()
    print("PASS: test_sim_pour_model_forward_and_inference")
    print("ALL TESTS PASSED")
