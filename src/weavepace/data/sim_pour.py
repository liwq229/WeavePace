"""Dataset, normalization, and batch samplers for MuJoCo Simulated Fluid Pouring (WeavePace)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from weavepace.training.hashing import file_sha256, sha256_json

SIM_POUR_CAMERAS = ("external", "cup_close", "wrist")


def normalize_sim_pour_action(raw: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize ``[..., 9]`` (7 joints + jaw + pace) into zero-padded ``[..., 32]`` coordinates."""
    raw = np.asarray(raw)
    out = np.zeros((*raw.shape[:-1], 32), dtype=np.float32)
    out[..., :8] = (raw[..., :8] - np.asarray(stats["center"])) / np.asarray(stats["scale"])
    out[..., 8] = raw[..., 8] - 1.5
    return out


def denormalize_sim_pour_action(value: np.ndarray, stats: dict) -> np.ndarray:
    """Invert model ``[..., 32]`` output back to physical ``[..., 9]`` (7 joints + jaw + pace)."""
    value = np.asarray(value)
    robot = value[..., :8] * np.asarray(stats["scale"]) + np.asarray(stats["center"])
    nu = value[..., 8:9] + 1.5
    return np.concatenate([robot, nu], axis=-1)


def normalize_sim_pour_state(state: np.ndarray, stats: dict) -> np.ndarray:
    return ((np.asarray(state) - np.asarray(stats["center"])) / np.asarray(stats["scale"])).astype(np.float32)


class SimPourDataset:
    """MuJoCo Simulated Fluid Pouring dataset (160 train / 20 val / 20 test scenes)."""

    def __init__(self, directory: str | Path, *, split: str = "train", verify: bool = True):
        self.directory = Path(directory)
        self.root = self.directory.parent
        self.record = json.loads((self.directory / "manifest.json").read_text())
        # record["semantics"] is informational only; the action convention is not enforced here.
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unexpected pouring split ({split})")
        if not self.record.get("calibrated", False):
            raise ValueError("Dataset manifest is not marked ready for training/evaluation")
        self.schema = json.loads((self.directory / "schema.json").read_text())
        self.stats = json.loads((self.directory / "normalization.json").read_text())
        if self.stats["fit_split"] != "train" or sha256_json(self.schema) != self.record["schema_sha256"]:
            raise ValueError("Pouring schema/normalization mismatch")

        self.alphas = np.asarray(self.record["alphas"], dtype=np.float64)
        self.probabilities = np.asarray(self.record["probabilities"], dtype=np.float64)
        self.index = np.load(self.directory / f"{split}_origins.npy", mmap_mode="r", allow_pickle=False)
        self.slots = np.load(self.directory / f"{split}_sampling_slots.npy", mmap_mode="r", allow_pickle=False)
        self.targets = np.load(self.directory / f"{split}_targets.npy", mmap_mode="r", allow_pickle=False)
        self.valid = np.load(self.directory / f"{split}_valid.npy", mmap_mode="r", allow_pickle=False)
        self.trajectories = {int(r["id"]): r for r in self.record["trajectories"] if r["split"] == split}

        if self.targets.shape != (len(self.index), len(self.alphas), 16, 9) or self.valid.shape != self.targets.shape[:3]:
            raise ValueError("Pouring target tensor dimensions mismatch")
        if self.valid.dtype != bool or set(self.index[:, 0]) - set(self.trajectories):
            raise ValueError("Split leakage or invalid mask dtype")

        first_slots = np.full(len(self.index), -1, dtype=np.int64)
        for slot, row in enumerate(self.slots):
            if first_slots[row] < 0:
                first_slots[row] = slot
        if np.any(first_slots < 0):
            raise ValueError("Origin missing from sampling slots")

        parents = np.array([self.trajectories[int(t)]["parent_seed"] for t in self.index[:, 0]], dtype=np.int64)
        self.slot_parents = parents[self.slots]
        self.parent_origin_slots = {int(parent): first_slots[parents == parent] for parent in np.unique(parents)}

        if verify:
            for name, digest in self.record["files"].items():
                if Path(name).is_absolute() or ".." in Path(name).parts or file_sha256(self.directory / name) != digest:
                    raise ValueError(f"Pouring asset hash mismatch: {name}")
            for row in self.trajectories.values():
                if file_sha256(self.root / row["hdf5"]) != row["sha256"]:
                    raise ValueError(f"Pouring observation HDF5 hash mismatch: {row['hdf5']}")

    def __len__(self) -> int:
        return len(self.slots)

    def __getitem__(self, index) -> dict:
        if isinstance(index, tuple):
            slot_idx, component = index
            alpha = float(self.alphas[component])
        else:
            slot_idx = index
            alpha = float(np.random.choice(self.alphas, p=self.probabilities))
        return self.at(slot_idx, alpha)

    def at(self, slot_idx: int, alpha: float) -> dict:
        components = np.flatnonzero(self.alphas == alpha)
        if len(components) != 1:
            raise ValueError(f"Unsupported pouring speed scaling factor alpha={alpha}")
        row = int(self.slots[slot_idx])
        component = int(components[0])
        trajectory, frame = map(int, self.index[row])
        record = self.trajectories[trajectory]
        with h5py.File(self.root / record["hdf5"], "r", rdcc_nbytes=2**20) as f:
            images = {k: f[f"observations/images/{k}"][frame] for k in SIM_POUR_CAMERAS}
            state = np.r_[f["observations/proprio_qpos"][frame], f["observations/gripper_width"][frame]]
            text = str(f.attrs["task_instruction"])
        valid = np.array(self.valid[row, component])
        raw = np.array(self.targets[row, component])
        if not valid.any() or np.any(valid[1:] & ~valid[:-1]):
            raise ValueError("Invalid pouring target validity mask")
        actions = normalize_sim_pour_action(raw, self.stats)
        actions[~valid] = 0.0
        return {
            "images": images,
            "state": normalize_sim_pour_state(state, self.stats),
            "task_text": text,
            "alpha_condition": np.float32(alpha),
            "actions": actions,
            "action_target_mask": valid,
        }


class OriginBatchSampler:
    """Deterministic epoch-permuted sampler sliced by distributed rank."""

    def __init__(
        self,
        size: int,
        *,
        seed: int,
        rank: int,
        world_size: int,
        microbatch: int,
        global_batch: int,
        start_step: int,
        end_step: int,
    ):
        if size <= 0:
            raise ValueError("Dataset size must be positive")
        if global_batch % (world_size * microbatch):
            raise ValueError("global_batch must be divisible by world_size * microbatch")
        self.size = size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.microbatch = microbatch
        self.global_batch = global_batch
        self.start_step = start_step
        self.end_step = end_step

    def __iter__(self):
        epoch_cache: dict[int, np.ndarray] = {}

        def index(position: int) -> int:
            epoch, offset = divmod(position, self.size)
            if epoch not in epoch_cache:
                epoch_cache.clear()
                epoch_cache[epoch] = np.random.default_rng(
                    np.random.SeedSequence([self.seed, epoch])
                ).permutation(self.size)
            return int(epoch_cache[epoch][offset])

        accum = self.global_batch // (self.world_size * self.microbatch)
        for step in range(self.start_step, self.end_step):
            for micro in range(accum):
                start = step * self.global_batch + (micro * self.world_size + self.rank) * self.microbatch
                yield [index(start + i) for i in range(self.microbatch)]

    def __len__(self) -> int:
        return (self.end_step - self.start_step) * (self.global_batch // (self.world_size * self.microbatch))


class SimPourBudgetSampler:
    """Uniform parent scene -> uniform unique origin -> alpha ~ probabilities (resume-invariant)."""

    def __init__(self, base: OriginBatchSampler, probabilities: np.ndarray, dataset: SimPourDataset):
        self.base = base
        self.probabilities = probabilities
        self.dataset = dataset

    def __iter__(self):
        b = self.base
        accum = b.global_batch // (b.world_size * b.microbatch)
        for j, indices in enumerate(b):
            step = b.start_step + j // accum
            micro = j % accum
            rng = np.random.default_rng(np.random.SeedSequence([b.seed, step, micro, b.rank, 91827]))
            origins = np.random.default_rng(np.random.SeedSequence([b.seed, step, micro, b.rank, 57123]))
            chosen_indices = [
                int(origins.choice(self.dataset.parent_origin_slots[int(self.dataset.slot_parents[i])]))
                for i in indices
            ]
            choices = rng.choice(len(self.probabilities), size=len(chosen_indices), p=self.probabilities)
            yield [(i, int(c)) for i, c in zip(chosen_indices, choices, strict=True)]

    def __len__(self) -> int:
        return len(self.base)


def make_sim_pour_observation(batch: dict, tokenizer, device: torch.device | str) -> SimpleNamespace:
    """Construct the exact single-frame pouring observation object shared by training and evaluation."""
    expected = {"images", "state", "task_text", "alpha_condition", "actions", "action_target_mask"}
    if set(batch) != expected:
        raise ValueError(f"Unexpected pouring batch fields: {sorted(set(batch) ^ expected)}")
    tokenized = [tokenizer.tokenize(text) for text in batch["task_text"]]
    return SimpleNamespace(
        images={k: torch.as_tensor(v, device=device) for k, v in batch["images"].items()},
        state=torch.as_tensor(batch["state"], device=device).float(),
        tokenized_prompt=torch.as_tensor(np.stack([x[0] for x in tokenized]), device=device).long(),
        tokenized_prompt_mask=torch.as_tensor(np.stack([x[1] for x in tokenized]), device=device).bool(),
        alpha_condition=torch.as_tensor(batch["alpha_condition"], device=device).float(),
        action_target_mask=torch.as_tensor(batch["action_target_mask"], device=device).bool(),
    )
