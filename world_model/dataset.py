"""Dataset loading, integrity validation, episode-level splitting, and normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from configs import PathConfig
from world_model.action_encoder import ACTION_DIM, ActionFeatureNormalizer
from world_model.schemas import WORLD_MODEL_SCHEMA_VERSION
from world_model.state_encoder import STATE_DIM, StateFeatureNormalizer


@dataclass(frozen=True)
class TransitionSplit:
    """Single dataset split (train, val, or test) containing unnormalized and masked tensors."""

    name: str
    state_t: np.ndarray  # (N, 71)
    action_t: np.ndarray  # (N, 27)
    state_next: np.ndarray  # (N, 71)
    cube_pos_t: np.ndarray  # (N, 4, 3)
    cube_vel_t: np.ndarray  # (N, 4, 3)
    cube_vis_t: np.ndarray  # (N, 4)
    cube_pos_next: np.ndarray  # (N, 4, 3)
    cube_vel_next: np.ndarray  # (N, 4, 3)
    cube_vis_next: np.ndarray  # (N, 4)
    episode_ids: np.ndarray  # (N,)
    episode_categories: np.ndarray  # (N,)
    action_categories: np.ndarray  # (N,)
    contact_flags: np.ndarray  # (N,)
    timestamps_t: np.ndarray  # (N,)
    timestamps_next: np.ndarray  # (N,)

    @property
    def num_transitions(self) -> int:
        return int(self.state_t.shape[0])

    @property
    def unique_episodes(self) -> list[int]:
        return sorted(int(e) for e in np.unique(self.episode_ids))

    @property
    def target_delta_pos(self) -> np.ndarray:
        """Ground-truth displacement ``cube_pos_next - cube_pos_t`` shape ``(N, 4, 3)``."""
        return (self.cube_pos_next - self.cube_pos_t).astype(np.float32)

    @property
    def target_next_vel(self) -> np.ndarray:
        """Ground-truth next linear velocities ``cube_vel_next`` shape ``(N, 4, 3)``."""
        return self.cube_vel_next.astype(np.float32)

    @property
    def valid_mask(self) -> np.ndarray:
        """Joint visibility mask across current and next step shape ``(N, 4)``."""
        return (self.cube_vis_t * self.cube_vis_next).astype(np.float32)


@dataclass(frozen=True)
class PreparedWorldModelDataset:
    """Complete validated, episode-split, normalized dataset bundle."""

    schema_version: str
    train: TransitionSplit
    val: TransitionSplit
    test: TransitionSplit
    state_normalizer: StateFeatureNormalizer
    action_normalizer: ActionFeatureNormalizer
    metadata: dict[str, Any]

    def save_split_manifest(self, output_path: Path | str) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "train_episodes": self.train.unique_episodes,
            "val_episodes": self.val.unique_episodes,
            "test_episodes": self.test.unique_episodes,
            "train_transitions": self.train.num_transitions,
            "val_transitions": self.val.num_transitions,
            "test_transitions": self.test.num_transitions,
            "state_normalizer": self.state_normalizer.to_dict(),
            "action_normalizer": self.action_normalizer.to_dict(),
            "source_metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target


def validate_transition_arrays(arrays: dict[str, np.ndarray]) -> None:
    """Validate shapes, row counts, and reject NaN / Inf values across transition arrays."""
    required = [
        "state_t",
        "action_t",
        "state_next",
        "cube_pos_t",
        "cube_vel_t",
        "cube_vis_t",
        "cube_pos_next",
        "cube_vel_next",
        "cube_vis_next",
        "episode_ids",
        "action_categories",
    ]
    for key in required:
        if key not in arrays:
            raise ValueError(f"Dataset missing required array {key!r}")

    n = int(arrays["state_t"].shape[0])
    if n <= 0:
        raise ValueError("Dataset contains zero transitions")

    if arrays["state_t"].shape != (n, STATE_DIM):
        raise ValueError(f"Expected state_t shape ({n}, {STATE_DIM}), got {arrays['state_t'].shape}")
    if arrays["state_next"].shape != (n, STATE_DIM):
        raise ValueError(f"Expected state_next shape ({n}, {STATE_DIM}), got {arrays['state_next'].shape}")
    if arrays["action_t"].shape != (n, ACTION_DIM):
        raise ValueError(f"Expected action_t shape ({n}, {ACTION_DIM}), got {arrays['action_t'].shape}")

    for k in (
        "state_t",
        "action_t",
        "state_next",
        "cube_pos_t",
        "cube_vel_t",
        "cube_vis_t",
        "cube_pos_next",
        "cube_vel_next",
        "cube_vis_next",
    ):
        arr = arrays[k]
        if not np.isfinite(arr).all():
            raise ValueError(f"Array {k!r} contains NaN or Inf values")


def _slice_split(name: str, arrays: dict[str, np.ndarray], mask: np.ndarray) -> TransitionSplit:
    n = int(arrays["state_t"].shape[0])
    ep_cats = (
        arrays["episode_categories"][mask]
        if "episode_categories" in arrays
        else np.array(["unknown"] * int(mask.sum()))
    )
    contacts = (
        arrays["contact_flags"][mask]
        if "contact_flags" in arrays
        else np.zeros(int(mask.sum()), dtype=bool)
    )
    ts_t = (
        arrays["timestamps_t"][mask]
        if "timestamps_t" in arrays
        else np.zeros(int(mask.sum()), dtype=np.float64)
    )
    ts_n = (
        arrays["timestamps_next"][mask]
        if "timestamps_next" in arrays
        else np.full(int(mask.sum()), 0.10, dtype=np.float64)
    )
    return TransitionSplit(
        name=name,
        state_t=arrays["state_t"][mask].astype(np.float32),
        action_t=arrays["action_t"][mask].astype(np.float32),
        state_next=arrays["state_next"][mask].astype(np.float32),
        cube_pos_t=arrays["cube_pos_t"][mask].astype(np.float32),
        cube_vel_t=arrays["cube_vel_t"][mask].astype(np.float32),
        cube_vis_t=arrays["cube_vis_t"][mask].astype(np.float32),
        cube_pos_next=arrays["cube_pos_next"][mask].astype(np.float32),
        cube_vel_next=arrays["cube_vel_next"][mask].astype(np.float32),
        cube_vis_next=arrays["cube_vis_next"][mask].astype(np.float32),
        episode_ids=arrays["episode_ids"][mask].astype(np.int32),
        episode_categories=ep_cats,
        action_categories=arrays["action_categories"][mask],
        contact_flags=contacts,
        timestamps_t=ts_t,
        timestamps_next=ts_n,
    )


def prepare_episode_splits(
    arrays: dict[str, np.ndarray],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    split_seed: int = 42,
    metadata: dict[str, Any] | None = None,
) -> PreparedWorldModelDataset:
    """Split dataset strictly at episode boundaries and fit normalizers on train split only."""
    validate_transition_arrays(arrays)

    ep_ids_col = arrays["episode_ids"].astype(np.int32)
    unique_eps = sorted(int(e) for e in np.unique(ep_ids_col))
    if len(unique_eps) < 3:
        raise ValueError(f"Need at least 3 episodes for train/val/test split, got {len(unique_eps)}")

    rng = np.random.default_rng(split_seed)
    # Stratify across episode_categories when available so train/val/test all get contact + manipulation episodes.
    if "episode_categories" in arrays:
        ep_to_cat: dict[int, str] = {}
        for eid, cat in zip(ep_ids_col, arrays["episode_categories"]):
            if int(eid) not in ep_to_cat:
                ep_to_cat[int(eid)] = str(cat)
        by_cat: dict[str, list[int]] = {}
        for eid in unique_eps:
            by_cat.setdefault(ep_to_cat[eid], []).append(eid)
        train_eps: set[int] = set()
        val_eps: set[int] = set()
        test_eps: set[int] = set()
        for cat in sorted(by_cat):
            grp = list(by_cat[cat])
            rng.shuffle(grp)
            n_g = len(grp)
            if n_g >= 3:
                n_val = max(1, int(round(val_ratio * n_g)))
                n_test = max(1, int(round((1.0 - train_ratio - val_ratio) * n_g)))
                n_train = max(1, n_g - n_val - n_test)
                train_eps.update(grp[:n_train])
                val_eps.update(grp[n_train : n_train + n_val])
                test_eps.update(grp[n_train + n_val :])
            elif n_g == 2:
                train_eps.add(grp[0])
                test_eps.add(grp[1])
            else:
                train_eps.add(grp[0])
        if not val_eps:
            # Ensure validation split is non-empty even for tiny synthetic fixtures.
            moved = sorted(train_eps)[-1]
            train_eps.remove(moved)
            val_eps.add(moved)
    else:
        perm = list(unique_eps)
        rng.shuffle(perm)
        n_ep = len(perm)
        n_val = max(1, int(round(val_ratio * n_ep)))
        n_test = max(1, int(round((1.0 - train_ratio - val_ratio) * n_ep)))
        n_train = max(1, n_ep - n_val - n_test)
        train_eps = set(perm[:n_train])
        val_eps = set(perm[n_train : n_train + n_val])
        test_eps = set(perm[n_train + n_val :])

    assert train_eps.isdisjoint(val_eps)
    assert train_eps.isdisjoint(test_eps)
    assert val_eps.isdisjoint(test_eps)

    train_mask = np.isin(ep_ids_col, list(train_eps))
    val_mask = np.isin(ep_ids_col, list(val_eps))
    test_mask = np.isin(ep_ids_col, list(test_eps))

    train_split = _slice_split("train", arrays, train_mask)
    val_split = _slice_split("val", arrays, val_mask)
    test_split = _slice_split("test", arrays, test_mask)

    state_norm = StateFeatureNormalizer().fit(train_split.state_t)
    action_norm = ActionFeatureNormalizer().fit(train_split.action_t)

    return PreparedWorldModelDataset(
        schema_version=WORLD_MODEL_SCHEMA_VERSION,
        train=train_split,
        val=val_split,
        test=test_split,
        state_normalizer=state_norm,
        action_normalizer=action_norm,
        metadata=dict(metadata or {}),
    )


def load_prepared_dataset(
    dataset_dir: Path | str | None = None,
    config_path: Path | str | None = None,
) -> PreparedWorldModelDataset:
    """Load saved ``transitions.npz`` and produce episode-level train/val/test splits."""
    ds_dir = (
        Path(dataset_dir).resolve()
        if dataset_dir is not None
        else (PathConfig().root_dir / "artifacts" / "stage6" / "dataset").resolve()
    )
    npz_path = ds_dir / "transitions.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"World-model dataset not found: {npz_path}")

    meta_path = ds_dir / "dataset_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    cfg_file = (
        Path(config_path)
        if config_path is not None
        else PathConfig().configs_dir / "world_model_config.json"
    )
    split_cfg = json.loads(cfg_file.read_text(encoding="utf-8")).get("dataset", {}) if cfg_file.is_file() else {}
    train_r = float(split_cfg.get("train_ratio", 0.70))
    val_r = float(split_cfg.get("val_ratio", 0.15))
    seed = int(split_cfg.get("split_seed", 42))

    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}

    return prepare_episode_splits(
        arrays=arrays,
        train_ratio=train_r,
        val_ratio=val_r,
        split_seed=seed,
        metadata=meta,
    )
