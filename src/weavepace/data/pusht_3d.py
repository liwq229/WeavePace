"""Dataset, normalization, and batch sampler for ManiSkill3 3D Push-T (WeavePace)."""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from weavepace.training.hashing import file_sha256

PUSHT_3D_ALPHAS = (1.0, 2.5)
PUSHT_3D_MIXTURE = (0.5, 0.5)
PUSHT_3D_CAMERAS = ("base_camera", "hand_camera")
PUSHT_3D_TASK_TEXT = "Push the T-shaped block onto the matching target."


def extract_pusht_3d_window(actions: np.ndarray, nu: np.ndarray, origin: int, horizon: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Extract an ``[H, 8]`` action+pace window starting at ``origin`` with last-action tail padding."""
    actions = np.asarray(actions)
    nu = np.asarray(nu)
    if actions.shape != (len(nu), 7) or not 0 <= origin < len(nu):
        raise ValueError(f"Invalid 3D Push-T trajectory window: actions={actions.shape}, nu={nu.shape}, origin={origin}")
    count = min(horizon, len(nu) - origin)
    raw = np.zeros((horizon, 8), dtype=np.float32)
    raw[:, :7] = actions[-1]
    raw[:, 7] = 1.0
    raw[:count, :7] = actions[origin : origin + count]
    raw[:count, 7] = nu[origin : origin + count]
    return raw, np.arange(horizon) < count


def normalize_pusht_3d_action(raw: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize ``[..., 8]`` (7 joints + pace) into zero-padded ``[..., 32]`` model coordinates."""
    raw = np.asarray(raw)
    if raw.shape[-1] != 8 or not np.isfinite(raw).all():
        raise ValueError("Expected finite [..., 8] 7-DoF joint + pace targets")
    out = np.zeros((*raw.shape[:-1], 32), dtype=np.float32)
    out[..., :7] = (raw[..., :7] - np.asarray(stats["joint_mean"])) / np.asarray(stats["joint_std"])
    out[..., 7] = raw[..., 7] - 1.5
    return out


def denormalize_pusht_3d_action(value: np.ndarray, stats: dict) -> np.ndarray:
    """Invert model ``[..., 32]`` output back to physical ``[..., 8]`` (7 joint rad targets + pace)."""
    value = np.asarray(value)
    if value.shape[-1] != 32 or not np.isfinite(value).all():
        raise ValueError("Expected finite [..., 32] model action tensor")
    raw = value[..., :8].copy()
    raw[..., :7] = raw[..., :7] * np.asarray(stats["joint_std"]) + np.asarray(stats["joint_mean"])
    raw[..., 7] += 1.5
    return raw


def normalize_pusht_3d_state(state: np.ndarray, stats: dict) -> np.ndarray:
    return ((np.asarray(state) - np.asarray(stats["state_mean"])) / np.asarray(stats["state_std"])).astype(np.float32)


class PushT3DDataset:
    """ManiSkill3 3D Push-T far-start speed-conditioned dataset (100 train seeds x 2 alphas: 1.0, 2.5)."""

    def __init__(self, directory: str | Path, *, split: str = "train", alpha: float | None = None, verify: bool = True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        complete = json.loads((self.directory / "complete.json").read_text())
        self.manifest_sha256 = file_sha256(self.directory / "manifest.json")
        if self.manifest_sha256 != complete["manifest_sha256"] or complete["status"] != "pass":
            raise ValueError("Incomplete or corrupted 3D Push-T dataset manifest")
        # manifest["semantics"] is informational only; the action convention is not enforced here.
        if split not in ("train", "holdout"):
            raise ValueError(f"Unexpected split ({split})")
        if alpha is not None and alpha not in PUSHT_3D_ALPHAS:
            raise ValueError(f"Unsupported alpha={alpha}; expected one of {PUSHT_3D_ALPHAS}")
        if verify:
            for name, digest in self.manifest["files"].items():
                path = Path(name)
                if path.is_absolute() or ".." in path.parts or file_sha256(self.directory / path) != digest:
                    raise ValueError(f"Dataset file SHA-256 mismatch: {name}")

        self.index = np.load(self.directory / f"{split}_origins.npy", allow_pickle=False, mmap_mode="r")
        if alpha is not None:
            self.index = self.index[self.index[:, 1] == round(alpha * 100)]
        self.records = {(row["seed"], round(row["alpha"] * 100)): row for row in self.manifest["episodes"]}
        self.stats = json.loads((self.directory / "normalization.json").read_text())
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()
        self._cache: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._pid: int | None = None
        self.split = split
        self.alpha = alpha

    def __len__(self) -> int:
        return len(self.index)

    def close(self) -> None:
        self._cache.clear()
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_handles=OrderedDict(), _cache=OrderedDict(), _pid=None)
        return state

    def _episode(self, key: tuple[int, int]):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        row = self.records[key]
        name = row["file"]
        if name not in self._handles:
            self._handles[name] = h5py.File(self.directory / name, "r", rdcc_nbytes=2 * 1024 * 1024)
        group = self._handles[name][row["group"]]
        if key not in self._cache:
            self._cache[key] = (group["actions"][:], group["nu"][:])
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return group, self._cache[key]

    def __getitem__(self, index: int) -> dict:
        seed, cap, origin = map(int, self.index[index])
        group, (actions, nu) = self._episode((seed, cap))
        images = {cam: group[f"obs/sensor_data/{cam}/rgb"][origin] for cam in PUSHT_3D_CAMERAS}
        if any(img.shape != (224, 224, 3) or img.dtype != np.uint8 for img in images.values()):
            raise ValueError("Expected two 224x224x3 uint8 RGB frames")
        state = np.r_[group["obs/agent/qpos"][origin], group["obs/agent/qvel"][origin]]
        raw, valid = extract_pusht_3d_window(actions, nu, origin)
        return {
            **images,
            "state": normalize_pusht_3d_state(state, self.stats),
            "actions": normalize_pusht_3d_action(raw, self.stats),
            "action_target_mask": valid,
            "alpha_condition": np.float32(cap / 100.0),
            "task_text": PUSHT_3D_TASK_TEXT,
        }

    def sampling_weights(self) -> np.ndarray:
        """Per-origin weights implementing speed-factor mixture -> uniform seed -> uniform origin."""
        weights = {round(a * 100): w for a, w in zip(PUSHT_3D_ALPHAS, PUSHT_3D_MIXTURE, strict=True)}
        return np.asarray(
            [weights[int(cap)] / self.records[(int(seed), int(cap))]["controls"] for seed, cap, _ in self.index],
            dtype=np.float64,
        )


class BudgetBatchSampler:
    """Stateless per-step weighted sampler so distributed ranks and resume stay bit-aligned."""

    def __init__(
        self,
        weights: np.ndarray,
        *,
        seed: int,
        rank: int,
        world_size: int,
        microbatch: int,
        global_batch: int,
        start_step: int,
        end_step: int,
    ):
        weights = np.asarray(weights, dtype=np.float64)
        if not len(weights) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Invalid sampling weights")
        if global_batch % (world_size * microbatch) or not 0 <= rank < world_size:
            raise ValueError("global_batch must be divisible by world_size * microbatch")
        self.cdf = np.cumsum(weights / weights.sum())
        self.cdf[-1] = 1.0
        self.seed = seed
        self.rank = rank
        self.world = world_size
        self.microbatch = microbatch
        self.global_batch = global_batch
        self.start = start_step
        self.end = end_step

    def __iter__(self):
        accum = self.global_batch // (self.world * self.microbatch)
        for step in range(self.start, self.end):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            indices = np.searchsorted(self.cdf, rng.random(self.global_batch), side="right")
            for micro in range(accum):
                start = (micro * self.world + self.rank) * self.microbatch
                yield indices[start : start + self.microbatch].tolist()

    def __len__(self) -> int:
        return (self.end - self.start) * (self.global_batch // (self.world * self.microbatch))


def make_pusht_3d_observation(batch: dict, tokenizer, device: torch.device | str) -> SimpleNamespace:
    """Construct the exact model observation object shared by training and evaluation."""
    tokenized = [tokenizer.tokenize(text) for text in batch["task_text"]]
    return SimpleNamespace(
        images={key: torch.as_tensor(batch[key], device=device) for key in PUSHT_3D_CAMERAS},
        state=torch.as_tensor(batch["state"], device=device).float(),
        tokenized_prompt=torch.as_tensor(np.stack([x[0] for x in tokenized]), device=device).long(),
        tokenized_prompt_mask=torch.as_tensor(np.stack([x[1] for x in tokenized]), device=device).bool(),
        alpha_condition=torch.as_tensor(batch["alpha_condition"], device=device).float(),
        action_target_mask=torch.as_tensor(batch["action_target_mask"], device=device).bool()
        if "action_target_mask" in batch
        else None,
    )
