#!/usr/bin/env python3
"""Experiment 1: test the alignment-length lemma on raw demonstrations.

No model is trained. A frame is a following frame when the raw gripper
action is still open and the annotated object-to-end-effector distance is
within the dataset's own near threshold (``near_m`` in control_switch.jsonl).
F-hat is the fraction of those frames whose gripper closes inside the next
K = 12 action steps. The lemma says this fraction drops below 1/2 when the
pre-close following run is longer than 2K = 24 frames.

Primary threshold is near_m (0.20 m), taken from the annotation rather than
tuned. 0.10 m and 0.05 m are reported only as a sensitivity check.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = 12
TWO_K = 2 * K
OPEN_AT_LEAST = 0.5
PRIMARY_DELTA = 0.20
SENSITIVITY_DELTAS = (0.10, 0.05)
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 0
HIST_MAX = 48

DATA_ROOT = Path("/mnt/Projects_origin/VLA-Adapter-DVS/data")
OUT_DIR = Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper_2_results/result_1")

DATASETS = (
    {
        "name": "grasp_conveyor_block_2",
        "speed_group": "fixed",
        "description": "单物体，带子速度恒为 0.10",
    },
    {
        "name": "grasp_conveyor_rand_speed_2",
        "speed_group": "random",
        "description": "单物体，带子速度在 0.10 到 0.30 之间变化",
    },
    {
        "name": "grasp_conveyor_dual_3",
        "speed_group": "random_dual",
        "description": "双物体，带子速度在 0.10 到 0.30 之间变化，当前训练数据",
    },
    {
        "name": "grasp_conveyor_multi_2",
        "speed_group": "random_multi",
        "description": "每条轨迹 2 到 4 个物体，带子速度在 0.10 到 0.30 之间变化",
    },
    {
        "name": "grasp_conveyor_multi_3",
        "speed_group": "random_multi",
        "description": "每条轨迹 2 到 4 个物体，带子速度在 0.10 到 0.30 之间变化",
    },
)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _episode_index(file_field: str) -> int:
    stem = Path(file_field).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise ValueError(f"轨迹文件名里没有编号: {file_field}")
    return int(digits)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) spans where mask is True."""
    runs: list[tuple[int, int]] = []
    start = None
    for index, flag in enumerate(mask.tolist()):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _preclose_length(follow: np.ndarray, t_close: int | None) -> int:
    """Length of the contiguous following run that ends at the last open frame."""
    if t_close is None or t_close <= 0:
        return 0
    end = t_close - 1
    if end >= len(follow) or not bool(follow[end]):
        return 0
    start = end
    while start > 0 and bool(follow[start - 1]):
        start -= 1
    return int(end - start + 1)


def _read_episode(dataset_root: Path, record: dict, clock: dict | None) -> dict:
    file_field = str(record["file"]).replace("\\", "/")
    hdf5_path = dataset_root / file_field
    if not hdf5_path.is_file():
        raise FileNotFoundError(hdf5_path)
    with h5py.File(hdf5_path, "r") as handle:
        gripper = np.asarray(handle["action/right_ee_joint_states"][:], dtype=np.float64).reshape(-1)
        frequency = int(handle["additional_info/frequency"][()])
    distance = np.asarray(record["distance"], dtype=np.float64).reshape(-1)
    near_m = float(record["near_m"])
    limit = int(min(len(gripper), len(distance)))
    closed = np.flatnonzero(gripper[:limit] < OPEN_AT_LEAST)
    t_close = int(closed[0]) if closed.size else None
    speed = None if clock is None else float(clock["block_speed"])
    return {
        "episode": _episode_index(file_field),
        "file": file_field,
        "gripper": gripper[:limit],
        "distance": distance[:limit],
        "near_m": near_m,
        "t_close": t_close,
        "annotated_t_close": int(record["t_close"]) if "t_close" in record else None,
        "frequency": frequency,
        "block_speed": speed,
        "n_frames": limit,
    }


def _analyze(episode: dict, delta: float) -> dict:
    gripper = episode["gripper"]
    distance = episode["distance"]
    t_close = episode["t_close"]
    follow = (gripper >= OPEN_AT_LEAST) & (distance <= delta)
    if t_close is not None:
        follow = follow.copy()
        follow[t_close:] = False
    frames = np.flatnonzero(follow)
    if t_close is None:
        waits = np.full(frames.shape, np.inf)
        within = np.zeros(frames.shape, dtype=bool)
    else:
        waits = t_close - frames
        within = (waits >= 1) & (waits <= K)
    runs = _runs(follow)
    return {
        "episode": episode["episode"],
        "block_speed": episode["block_speed"],
        "frequency": episode["frequency"],
        "n_frames": episode["n_frames"],
        "t_close": -1 if t_close is None else t_close,
        "has_close": t_close is not None,
        "n_follow": int(frames.size),
        "n_within": int(within.sum()),
        "preclose_L": _preclose_length(follow, t_close),
        "n_segments": len(runs),
        "waits": waits[np.isfinite(waits)].astype(np.int64),
    }


def _bootstrap_ratio(numerators: np.ndarray, denominators: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    count = len(numerators)
    if count == 0:
        return float("nan"), float("nan")
    chosen = rng.integers(0, count, size=(BOOTSTRAP_ROUNDS, count))
    num = numerators[chosen].sum(axis=1)
    den = denominators[chosen].sum(axis=1)
    valid = den > 0
    if not np.any(valid):
        return float("nan"), float("nan")
    samples = num[valid] / den[valid]
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def _bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    chosen = rng.integers(0, values.size, size=(BOOTSTRAP_ROUNDS, values.size))
    samples = values[chosen].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def _summarize(dataset: dict, episodes: list[dict], per_episode: list[dict], rng: np.random.Generator) -> dict:
    follow = np.array([row["n_follow"] for row in per_episode], dtype=np.float64)
    within = np.array([row["n_within"] for row in per_episode], dtype=np.float64)
    lengths = np.array([row["preclose_L"] for row in per_episode if row["has_close"]], dtype=np.float64)
    speeds = np.array([row["block_speed"] for row in per_episode if row["block_speed"] is not None], dtype=np.float64)
    n_follow = int(follow.sum())
    n_within = int(within.sum())
    f_hat = float(n_within / n_follow) if n_follow else float("nan")
    f_low, f_high = _bootstrap_ratio(within, follow, rng)
    mean_L = float(lengths.mean()) if lengths.size else float("nan")
    l_low, l_high = _bootstrap_mean(lengths, rng)
    waits = np.concatenate([row["waits"] for row in per_episode if row["waits"].size]) if any(row["waits"].size for row in per_episode) else np.zeros(0, dtype=np.int64)
    hist = np.bincount(waits[waits >= 1], minlength=1) if waits.size else np.zeros(1, dtype=np.int64)
    return {
        "dataset": dataset["name"],
        "speed_group": dataset["speed_group"],
        "description": dataset["description"],
        "n_episodes": len(episodes),
        "n_with_close": int(sum(row["has_close"] for row in per_episode)),
        "frequency_hz": int(per_episode[0]["frequency"]) if per_episode else None,
        "speed_min": None if speeds.size == 0 else float(speeds.min()),
        "speed_max": None if speeds.size == 0 else float(speeds.max()),
        "speed_nunique": None if speeds.size == 0 else int(np.unique(np.round(speeds, 4)).size),
        "near_m_min": float(min(ep["near_m"] for ep in episodes)),
        "near_m_max": float(max(ep["near_m"] for ep in episodes)),
        "n_follow_frames": n_follow,
        "n_within_K": n_within,
        "F_hat": f_hat,
        "F_ci95_low": f_low,
        "F_ci95_high": f_high,
        "condition_B": bool(f_hat < 0.5) if n_follow else False,
        "mean_preclose_L": mean_L,
        "median_preclose_L": float(np.median(lengths)) if lengths.size else float("nan"),
        "L_ci95_low": l_low,
        "L_ci95_high": l_high,
        "fraction_episodes_L_gt_2K": float(np.mean(lengths > TWO_K)) if lengths.size else float("nan"),
        "lemma_expects_F_below_half": bool(mean_L > TWO_K) if lengths.size else False,
        "histogram": hist.tolist(),
    }


def _write_histogram_csv(path: Path, summaries: list[dict]) -> None:
    width = max(len(item["histogram"]) for item in summaries)
    header = ["frames_to_close"] + [item["dataset"] for item in summaries]
    lines = [",".join(header)]
    for lag in range(1, width):
        cells = [str(lag)]
        for item in summaries:
            hist = item["histogram"]
            cells.append(str(hist[lag] if lag < len(hist) else 0))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary_csv(path: Path, rows: list[dict]) -> None:
    columns = [
        "dataset",
        "speed_group",
        "delta_m",
        "role",
        "n_episodes",
        "n_with_close",
        "n_follow_frames",
        "n_within_K",
        "F_hat",
        "F_ci95_low",
        "F_ci95_high",
        "condition_B",
        "mean_preclose_L",
        "median_preclose_L",
        "L_ci95_low",
        "L_ci95_high",
        "fraction_episodes_L_gt_2K",
        "lemma_expects_F_below_half",
        "speed_min",
        "speed_max",
        "frequency_hz",
    ]
    lines = [",".join(columns)]
    for row in rows:
        cells = []
        for key in columns:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:.6f}")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_episode_csv(path: Path, rows: list[dict]) -> None:
    columns = [
        "dataset",
        "speed_group",
        "delta_m",
        "episode",
        "block_speed",
        "n_frames",
        "t_close",
        "has_close",
        "n_follow",
        "n_within",
        "preclose_L",
        "n_segments",
    ]
    lines = [",".join(columns)]
    for row in rows:
        cells = []
        for key in columns:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:.6f}")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path: Path, summaries: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(summaries), figsize=(3.3 * len(summaries), 3.6), sharey=False)
    if len(summaries) == 1:
        axes = [axes]
    last_bin = HIST_MAX
    for axis, item in zip(axes, summaries):
        hist = np.asarray(item["histogram"], dtype=np.float64)
        lags = np.arange(1, last_bin + 1)
        counts = np.zeros(last_bin, dtype=np.float64)
        usable = min(last_bin, len(hist) - 1)
        if usable > 0:
            counts[:usable] = hist[1 : usable + 1]
        tail = int(hist[last_bin + 1 :].sum()) if len(hist) > last_bin + 1 else 0
        axis.bar(lags, counts, width=1.0, color="#4C78A8", align="center")
        axis.axvline(K, color="#E45756", linewidth=1.5)
        axis.set_xlim(0.5, last_bin + 0.5)
        axis.set_xlabel("Frames until gripper closes")
        axis.set_title(
            f"{item['dataset']}\n"
            f"F={item['F_hat']:.2f}   mean L={item['mean_preclose_L']:.1f}"
        )
        if tail:
            axis.text(0.98, 0.95, f"{tail} frames with wait > {last_bin}", transform=axis.transAxes, ha="right", va="top", fontsize=8)
    axes[0].set_ylabel("Following frames")
    fig.suptitle(f"Following frames at distance ≤ {PRIMARY_DELTA:.2f} m. Red line is K = {K}.", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    primary_summaries = []
    flat_summaries = []
    episode_rows = []
    loaded: dict[str, list[dict]] = {}

    for dataset in DATASETS:
        root = DATA_ROOT / dataset["name"]
        records = _load_jsonl(root / "ur3e_wsg" / "control_switch.jsonl")
        clocks = {int(row["episode"]): row for row in _load_jsonl(root / "ur3e_wsg" / "clock.jsonl")}
        episodes = []
        for record in records:
            index = _episode_index(record["file"])
            episodes.append(_read_episode(root, record, clocks.get(index)))
        loaded[dataset["name"]] = episodes
        if any(abs(ep["near_m"] - PRIMARY_DELTA) > 1e-6 for ep in episodes):
            raise RuntimeError(f"{dataset['name']} 的 near_m 与主阈值 {PRIMARY_DELTA} 不一致")

        for delta, role in ((PRIMARY_DELTA, "primary"),) + tuple((item, "sensitivity") for item in SENSITIVITY_DELTAS):
            per_episode = [_analyze(ep, delta) for ep in episodes]
            summary = _summarize(dataset, episodes, per_episode, rng)
            summary["delta_m"] = delta
            summary["role"] = role
            flat_summaries.append(summary)
            if role == "primary":
                primary_summaries.append(summary)
            for row in per_episode:
                episode_rows.append(
                    {
                        "dataset": dataset["name"],
                        "speed_group": dataset["speed_group"],
                        "delta_m": delta,
                        "episode": row["episode"],
                        "block_speed": row["block_speed"],
                        "n_frames": row["n_frames"],
                        "t_close": row["t_close"],
                        "has_close": row["has_close"],
                        "n_follow": row["n_follow"],
                        "n_within": row["n_within"],
                        "preclose_L": row["preclose_L"],
                        "n_segments": row["n_segments"],
                    }
                )

    _write_summary_csv(OUT_DIR / "experiment1_summary.csv", flat_summaries)
    _write_episode_csv(OUT_DIR / "experiment1_per_episode.csv", episode_rows)
    _write_histogram_csv(OUT_DIR / "experiment1_histogram.csv", primary_summaries)
    _plot(OUT_DIR / "experiment1_frames_to_close.png", primary_summaries)

    payload = []
    for item in flat_summaries:
        stored = dict(item)
        stored.pop("histogram", None)
        payload.append(stored)
    (OUT_DIR / "experiment1_summary.json").write_text(
        json.dumps(
            {
                "K": K,
                "two_K": TWO_K,
                "open_at_least": OPEN_AT_LEAST,
                "primary_delta_m": PRIMARY_DELTA,
                "delta_source": "control_switch.jsonl field near_m",
                "gripper_source": "action/right_ee_joint_states, raw, 1=open, 0=closed",
                "distance_source": "control_switch.jsonl field distance",
                "following_frame": "gripper >= 0.5 and distance <= delta and frame < first close",
                "F_hat": "fraction of following frames with 1 <= frames_to_close <= K",
                "preclose_L": "contiguous following frames ending at the frame before the first close",
                "bootstrap": f"{BOOTSTRAP_ROUNDS} episode resamples, seed {BOOTSTRAP_SEED}",
                "results": payload,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    for item in primary_summaries:
        print(
            f"{item['dataset']}: F={item['F_hat']:.3f} "
            f"CI=({item['F_ci95_low']:.3f},{item['F_ci95_high']:.3f}) "
            f"meanL={item['mean_preclose_L']:.2f} "
            f"P(L>24)={item['fraction_episodes_L_gt_2K']:.3f} "
            f"conditionB={item['condition_B']}"
        )


if __name__ == "__main__":
    main()
