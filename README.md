# WeavePace: Multiscale Wavelet Flow for Adaptive Action Pacing in VLAs

PyTorch implementation of **WeavePace** built atop pretrained $\pi_{0.5}$ (PaliGemma-2B VLM + Gemma-300M Action Expert) for:
1. **3D Push-T** (ManiSkill3 `PushT-v1` far-start, 20 Hz, 7-DoF PandaStick)
2. **Simulated Fluid Pouring** (MuJoCo two-way coupled rigid-body + particle-fluid pouring with Franka Panda and ManiSkill2 `Pour-v0` assets, 20 Hz, 7-DoF + gripper)

## Core Method Components

1. **Pace-Action Joint Denoising (`src/weavepace/models/wavelets.py`, `weavepace_pytorch.py`)**
   - Jointly predicts an $H = 16$ chunk of absolute robot actions $A \in \mathbb{R}^{H \times d_a}$ and per-step execution paces $p \in \mathbb{R}^{H}$ conditioned on the speed scaling factor $\alpha \in [1, \bar{\alpha}]$ ($\bar{\alpha} = 2.5$).
   - Uses asymmetric Pace-First noise schedules: linear $\sigma_A(s) = s$ for actions and leading $\sigma_p(s) = (1 - \mu)s + \mu s^2$ for pace ($\mu: 0 \to 1$ after warmup), with exact telescoping 10-step Euler integration at inference.

2. **Dual-Order Orthonormal Wavelet Subspaces (`DualOrderTemporalBands`)**
   - **Order-1 Haar wavelets** for pace ($H = 16, H_c = 4$), capturing piecewise-constant pace plateaus and phase transitions.
   - **Order-2 Alpert multiwavelets** for robot actions ($H = 16, H_c = 4$), capturing locally linear motion on each eight-step half without boundary artifacts.
   - All orthonormal projections execute in strict FP32 (`exact_transform`), preserved across BF16 autocast and checkpoint casts.

3. **Pace-Guided Multiscale Wavelet Refinement (`CausalPaceWaveletCross`, `src/weavepace/models/refinement.py`)**
   - **Stage 1 (Pace Refinement)**: Refines pace residuals in Haar coarse/fine subspaces to obtain $\hat{p}_0$.
   - **Stage 2 (Pace-Guided Action Refinement)**: Extracts local block means, fine deviations, neighboring block transitions, and noise levels $(\sigma_A, \sigma_p)$ to apply FiLM modulation and per-step band gates $g_c, g_f \in (0, 2)$ *before* Alpert-2 orthogonal projection.
   - Zero-initialized residual projections guarantee exact step-0 identity with the base (unrefined) velocity field.

## Repository Structure

```text
WeavePace/
├── assets/
│   ├── pusht_3d/normalization.json         # Precomputed 3D Push-T normalization statistics
│   └── sim_pour/                           # Precomputed Simulated Pouring schema & norm stats
├── simulators/
│   └── mujoco_pour/                        # Self-contained MuJoCo particle-fluid pouring simulator & meshes
├── src/weavepace/
│   ├── models/
│   │   ├── config.py                       # WeavePaceConfig, pusht_3d_config, sim_pour_config
│   │   ├── gemma_config.py                 # GemmaConfig specs
│   │   ├── gemma_pytorch.py                # PaliGemma-2B + Gemma-300M Action Expert
│   │   ├── pi05_pytorch.py                 # pi0.5 PyTorch backbone
│   │   ├── wavelets.py                     # Haar, Alpert-2, DualOrderTemporalBands, Pace-First clocks
│   │   ├── refinement.py                   # CausalPaceWaveletCross (FiLM + pre-projection band gates)
│   │   ├── weavepace_pytorch.py            # PushT3DWeavePacePytorch & SimPourWeavePacePytorch
│   │   └── transformers_replace/           # transformers==4.53.2 adaRMSNorm patches
│   ├── data/                               # PushT3DDataset, SimPourDataset, TaskTokenizer, image_tools
│   ├── envs/                               # ManiSkill3 far-start 3D Push-T wrapper & metrics
│   ├── policies/                           # PushT3DPolicy, SimPourPolicy
│   └── training/                           # ZeRO-1 optimization, hashing, BF16 checkpointing
├── scripts/
│   ├── train_pusht_3d.py                   # Distributed DDP (+ ZeRO-1) training for 3D Push-T
│   ├── eval_pusht_3d.py                    # Closed-loop ManiSkill3 evaluation
│   ├── train_sim_pour.py                   # Distributed DDP (+ ZeRO-1) training for Simulated Pouring
│   ├── eval_sim_pour.py                    # Single-alpha MuJoCo pouring evaluation
│   ├── eval_sim_pour_paired.py             # Paired alpha=1.0 / 2.5 MuJoCo pouring evaluation
│   ├── sim_pour_fluid_worker.py            # Isolated MuJoCo particle-fluid worker
│   ├── convert_checkpoint_bf16.py          # FP32 -> inference-precision BF16 converter
│   └── launch/                             # Ready-to-run train & eval launch scripts
└── tests/
    └── test_weavepace.py                   # Standalone CPU unit & integration test suite
```

## Installation

1. Install core dependencies (Python $\ge 3.10$, PyTorch $\ge 2.5$, `transformers==4.53.2`):
   ```bash
   pip install -e .
   ```
   For task simulators, install optional extras:
   ```bash
   pip install -e ".[pusht-3d]"    # ManiSkill3 + SAPIEN
   pip install -e ".[sim-pour]"    # MuJoCo >= 3.3.7 + Numba + scikit-image
   ```
2. Apply the `transformers==4.53.2` adaRMSNorm patches:
   ```bash
   SITE_PKGS=$(python -c "import transformers, pathlib; print(pathlib.Path(transformers.__file__).parent)")
   cp -r ./src/weavepace/models/transformers_replace/* "${SITE_PKGS}/"
   ```

## Checkpoints & Datasets

Pretrained inference-precision BF16 checkpoints (`bfloat16` backbone + `float32` vision embeddings, RMSNorm/adaRMSNorm, and WeavePace heads/buffers; ~7.48 GB each) and datasets are hosted on Hugging Face:

- **Checkpoints, 3D Push-T dataset & Sim Pour eval initial states (17.0 GB)**: [`liwq229/weavepace`](https://huggingface.co/liwq229/weavepace)
- **Full Simulated Fluid Pouring training dataset (43.8 GB, 380 lossless trajectories)**: [`liwq229/weavepace-sim-pour`](https://huggingface.co/datasets/liwq229/weavepace-sim-pour)

```bash
# 1. Download checkpoints, tokenizer, 3D Push-T dataset, and Sim Pour eval initial states
#    (sufficient for full evaluation of both tasks AND training 3D Push-T)
huggingface-cli download liwq229/weavepace --local-dir .

# 2. Optional: download full Simulated Fluid Pouring training dataset (43.8 GB)
huggingface-cli download --repo-type dataset liwq229/weavepace-sim-pour --local-dir ./datasets/sim_pour
```

| Task | Checkpoint | Dataset | Eval Summary ($\alpha = 2.5$) |
|---|---|---|---|
| **3D Push-T** (`pusht_3d`) | `checkpoints/pusht_3d/` (step 10,000, BF16, 7.48 GB) | `datasets/pusht_3d/` (1.69 GB, 100 train $\times$ 2 $\alpha \in \{1.0, 2.5\}$ + 20 holdout) | **51.7%** SR@600 (31/60), 0.686 coverage |
| **Simulated Fluid Pouring** (`sim_pour`) | `checkpoints/sim_pour/` (step 15,000, BF16, 7.48 GB) | `datasets/sim_pour/{assets,episodes/alpha_1.0,episodes/alpha_2.5}` (43.8 GB full / 350 MB eval-only) | **75.0%** strict success (15/20), 1.59 mL MAE, 0.00 mL spill |

## Training

All training starts from pretrained $\pi_{0.5}$ PyTorch base weights (`PI05_WEIGHT_PATH=/path/to/pi05_base_pytorch`) with AdamW + ZeRO-1 (global batch 512, microbatch 16, peak LR $5 \times 10^{-5}$).

**3D Push-T** (4 nodes $\times$ 8 GPUs, 10,000 steps, warmup 250, cosine end 5,000):
```bash
NNODES=4 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=<ip> \
PI05_WEIGHT_PATH=/path/to/pi05_base_pytorch \
DATA_DIR=./datasets/pusht_3d \
TOKENIZER_PATH=./checkpoints/paligemma_tokenizer.model \
bash scripts/launch/train_pusht_3d.sh
```

**Simulated Fluid Pouring** (4 nodes $\times$ 8 GPUs, 15,000 steps, warmup 500, cosine end 15,000):
```bash
NNODES=4 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=<ip> \
PI05_WEIGHT_PATH=/path/to/pi05_base_pytorch \
ASSETS_DIR=./datasets/sim_pour/assets \
TOKENIZER_PATH=./checkpoints/paligemma_tokenizer.model \
bash scripts/launch/train_sim_pour.sh
```

## Evaluation / Inference

**3D Push-T** (ManiSkill3 `PushT-v1` far-start, 20 holdout scenes $\times$ 3 seeds $\times$ 2 $\alpha \in \{1.0, 2.5\}$, 600 steps):
```bash
DATA_DIR=./datasets/pusht_3d \
CKPT_DIR=./checkpoints/pusht_3d \
TOKENIZER_PATH=./checkpoints/paligemma_tokenizer.model \
bash scripts/launch/eval_pusht_3d.sh
```

**Simulated Fluid Pouring** (MuJoCo coupled particle-fluid simulator, 20 validation scenes, paired $\alpha \in \{1.0, 2.5\}$):
```bash
ASSETS_DIR=./datasets/sim_pour/assets \
CKPT_DIR=./checkpoints/sim_pour \
TOKENIZER_PATH=./checkpoints/paligemma_tokenizer.model \
bash scripts/launch/eval_sim_pour.sh
# If MuJoCo runs in a separate Python environment, also pass FLUID_PYTHON=/path/to/venv/bin/python.
```

## Verification

Run the standalone CPU test suite:
```bash
PYTHONPATH=src python tests/test_weavepace.py
```
