#!/usr/bin/env python3
"""Experiment 2: the L1-optimal gripper inside distance and speed bins.

No model is trained. Each frame with a full 12-step future is placed by the
annotated object-to-end-effector distance and by how far the end-effector
velocity along the belt differs from the belt speed. Inside a bin the L1
optimum is the coordinate-wise median of the demonstrated gripper chunk.
The primary rows keep only frames whose current gripper command is still open.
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
OPEN_AT_LEAST = 0.5
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 0
MIN_FRAMES = 30

DATA_ROOT = Path("/mnt/Projects_origin/VLA-Adapter-DVS/data")
OUT_DIR = Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper_2_results/result_2")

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
)

# (low, high, label). Distance uses low < d <= high, except the far bin, which is d > 0.20.
DISTANCE_BINS = (
    (0.20, np.inf, ">0.20"),
    (0.10, 0.20, "0.10–0.20"),
    (0.05, 0.10, "0.05–0.10"),
    (0.00, 0.05, "≤0.05"),
)
# |belt speed - end-effector speed along the belt|, in m/s.
SPEED_BINS = (
    (0.00, 0.05, "≤0.05"),
    (0.05, 0.15, "0.05–0.15"),
    (0.15, np.inf, ">0.15"),
)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _episode_index(file_field: str) -> int:
    digits = "".join(ch for ch in Path(file_field).stem if ch.isdigit())
    if not digits:
        raise ValueError(f"轨迹文件名里没有编号: {file_field}")
    return int(digits)


def _in_bin(value: float, low: float, high: float, far: bool) -> bool:
    if far:
        return value > low
    if np.isinf(high):
        return value > low
    return low < value <= high


def _load_frames(dataset_root: Path, record: dict, clock: dict) -> dict[str, np.ndarray]:
    file_field = str(record["file"]).replace("\\", "/")
    hdf5_path = dataset_root / file_field
    with h5py.File(hdf5_path, "r") as handle:
        gripper = np.asarray(handle["action/right_ee_joint_states"][:], dtype=np.float64).reshape(-1)
        ee_x = np.asarray(handle["state/right_ee_poses"][:, 0], dtype=np.float64)
        frequency = int(handle["additional_info/frequency"][()])
    distance = np.asarray(record["distance"], dtype=np.float64).reshape(-1)
    limit = int(min(len(gripper), len(distance), len(ee_x)))
    gripper = gripper[:limit]
    distance = distance[:limit]
    ee_x = ee_x[:limit]
    # Speed arriving at frame t, in m/s. Frame 0 reuses the first difference.
    vx = np.empty(limit, dtype=np.float64)
    vx[1:] = np.diff(ee_x) * float(frequency)
    vx[0] = vx[1] if limit > 1 else 0.0
    belt = float(clock["block_speed"])
    rel = np.abs(belt - vx)
    last = limit - K
    if last <= 0:
        empty = np.zeros(0, dtype=np.int64)
        return {"distance": empty, "rel": empty, "open": empty.astype(bool), "closed_in_chunk": empty.astype(bool), "chunk": np.zeros((0, K))}
    chunk = np.stack([gripper[t : t + K] for t in range(last)], axis=0)
    return {
        "distance": distance[:last],
        "rel": rel[:last],
        "open": gripper[:last] >= OPEN_AT_LEAST,
        "closed_in_chunk": np.any(chunk < OPEN_AT_LEAST, axis=1),
        "chunk": chunk,
    }


def _select(frames: dict[str, np.ndarray], distance_bin, speed_bin, open_only: bool) -> np.ndarray:
    far = np.isinf(distance_bin[1]) and distance_bin[0] >= 0.20
    chosen = np.array(
        [
            _in_bin(float(distance), distance_bin[0], distance_bin[1], far)
            and _in_bin(float(rel), speed_bin[0], speed_bin[1], False)
            for distance, rel in zip(frames["distance"], frames["rel"])
        ],
        dtype=bool,
    )
    if open_only:
        chosen &= frames["open"]
    return chosen


def _cell_from_mask(frames: dict[str, np.ndarray], mask: np.ndarray) -> dict:
    count = int(mask.sum())
    if count == 0:
        return {
            "n_frames": 0,
            "n_closed_in_chunk": 0,
            "F": float("nan"),
            "p_close": [float("nan")] * K,
            "median": [1] * K,
            "tie": [False] * K,
            "optimal_all_open": True,
            "first_close_lag": -1,
            "l1_open": float("nan"),
            "l1_closed": float("nan"),
            "l1_median": float("nan"),
        }
    chunk = frames["chunk"][mask]
    closed = chunk < OPEN_AT_LEAST
    p_close = closed.mean(axis=0)
    median = []
    tie = []
    for probability in p_close:
        if abs(float(probability) - 0.5) <= 1e-12:
            median.append(1)
            tie.append(True)
        else:
            median.append(0 if probability > 0.5 else 1)
            tie.append(False)
    median_arr = np.asarray(median, dtype=np.float64)
    close_lags = np.flatnonzero(np.asarray(median) == 0)
    return {
        "n_frames": count,
        "n_closed_in_chunk": int(frames["closed_in_chunk"][mask].sum()),
        "F": float(frames["closed_in_chunk"][mask].mean()),
        "p_close": [float(value) for value in p_close],
        "median": median,
        "tie": tie,
        "optimal_all_open": bool(np.all(median_arr == 1)),
        "first_close_lag": int(close_lags[0]) if close_lags.size else -1,
        "l1_open": float(np.mean(np.abs(chunk - 1.0))),
        "l1_closed": float(np.mean(np.abs(chunk - 0.0))),
        "l1_median": float(np.mean(np.abs(chunk - median_arr))),
    }


def _bootstrap_f(counts: list[tuple[int, int]], rng: np.random.Generator) -> tuple[float, float]:
    if not counts:
        return float("nan"), float("nan")
    numer = np.array([item[0] for item in counts], dtype=np.float64)
    denom = np.array([item[1] for item in counts], dtype=np.float64)
    chosen = rng.integers(0, len(counts), size=(BOOTSTRAP_ROUNDS, len(counts)))
    num = numer[chosen].sum(axis=1)
    den = denom[chosen].sum(axis=1)
    valid = den > 0
    if not np.any(valid):
        return float("nan"), float("nan")
    low, high = np.quantile(num[valid] / den[valid], [0.025, 0.975])
    return float(low), float(high)


def _episode_cell_counts(frames: dict[str, np.ndarray], mask: np.ndarray) -> tuple[int, int]:
    if not np.any(mask):
        return 0, 0
    return int(frames["closed_in_chunk"][mask].sum()), int(mask.sum())


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns = [
        "dataset",
        "speed_group",
        "population",
        "distance_bin",
        "speed_bin",
        "n_frames",
        "n_episodes",
        "n_closed_in_chunk",
        "F",
        "F_ci95_low",
        "F_ci95_high",
        "optimal_all_open",
        "first_close_lag",
        "l1_open",
        "l1_closed",
        "l1_median",
        "l1_gap_closed_minus_open",
        "reliable",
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


def _plot(path: Path, rows: list[dict]) -> None:
    populations = ["open_gripper"]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.4 * len(DATASETS), 4.2), squeeze=False)
    distance_labels = [item[2] for item in DISTANCE_BINS]
    speed_labels = [item[2] for item in SPEED_BINS]
    for axis, dataset in zip(axes[0], DATASETS):
        grid = np.full((len(DISTANCE_BINS), len(SPEED_BINS)), np.nan)
        notes = [["" for _ in SPEED_BINS] for _ in DISTANCE_BINS]
        for row in rows:
            if row["dataset"] != dataset["name"] or row["population"] not in populations:
                continue
            i = distance_labels.index(row["distance_bin"])
            j = speed_labels.index(row["speed_bin"])
            grid[i, j] = row["F"]
            mark = "open" if row["optimal_all_open"] else f"close@{row['first_close_lag']}"
            notes[i][j] = f"{row['F']:.2f}\nn={row['n_frames']}\n{mark}"
        image = axis.imshow(grid, vmin=0.0, vmax=1.0, cmap="cividis", aspect="auto")
        axis.set_xticks(range(len(speed_labels)), [f"|v| {label}" for label in speed_labels], fontsize=8)
        axis.set_yticks(range(len(distance_labels)), [f"d {label}" for label in distance_labels], fontsize=8)
        axis.set_title(dataset["name"], fontsize=10)
        for i in range(len(DISTANCE_BINS)):
            for j in range(len(SPEED_BINS)):
                axis.text(j, i, notes[i][j], ha="center", va="center", color="white" if np.isnan(grid[i, j]) or grid[i, j] > 0.45 else "black", fontsize=7)
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="Fraction of chunks that contain a close")
    fig.suptitle("Open-gripper frames. Median is open where the third line says open.", fontsize=11)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    lag_rows = []
    for dataset in DATASETS:
        root = DATA_ROOT / dataset["name"]
        records = _load_jsonl(root / "ur3e_wsg" / "control_switch.jsonl")
        clocks = {int(row["episode"]): row for row in _load_jsonl(root / "ur3e_wsg" / "clock.jsonl")}
        episodes = []
        for record in records:
            index = _episode_index(record["file"])
            episodes.append(_load_frames(root, record, clocks[index]))
        for population, open_only in (("open_gripper", True), ("all_frames", False)):
            for distance_bin in DISTANCE_BINS:
                for speed_bin in SPEED_BINS:
                    merged = {
                        "distance": np.concatenate([ep["distance"] for ep in episodes]),
                        "rel": np.concatenate([ep["rel"] for ep in episodes]),
                        "open": np.concatenate([ep["open"] for ep in episodes]),
                        "closed_in_chunk": np.concatenate([ep["closed_in_chunk"] for ep in episodes]),
                        "chunk": np.concatenate([ep["chunk"] for ep in episodes], axis=0),
                    }
                    mask = _select(merged, distance_bin, speed_bin, open_only)
                    cell = _cell_from_mask(merged, mask)
                    per_episode = [_episode_cell_counts(ep, _select(ep, distance_bin, speed_bin, open_only)) for ep in episodes]
                    present = [(closed, total) for closed, total in per_episode if total > 0]
                    low, high = _bootstrap_f(present, rng)
                    rows.append(
                        {
                            "dataset": dataset["name"],
                            "speed_group": dataset["speed_group"],
                            "population": population,
                            "distance_bin": distance_bin[2],
                            "speed_bin": speed_bin[2],
                            "n_frames": cell["n_frames"],
                            "n_episodes": len(present),
                            "n_closed_in_chunk": cell["n_closed_in_chunk"],
                            "F": cell["F"],
                            "F_ci95_low": low,
                            "F_ci95_high": high,
                            "optimal_all_open": cell["optimal_all_open"],
                            "first_close_lag": cell["first_close_lag"],
                            "l1_open": cell["l1_open"],
                            "l1_closed": cell["l1_closed"],
                            "l1_median": cell["l1_median"],
                            "l1_gap_closed_minus_open": cell["l1_closed"] - cell["l1_open"],
                            "reliable": cell["n_frames"] >= MIN_FRAMES,
                        }
                    )
                    for lag, probability in enumerate(cell["p_close"]):
                        lag_rows.append(
                            {
                                "dataset": dataset["name"],
                                "population": population,
                                "distance_bin": distance_bin[2],
                                "speed_bin": speed_bin[2],
                                "lag": lag,
                                "p_close": probability,
                                "median": cell["median"][lag],
                            }
                        )
        open_rows = [row for row in rows if row["dataset"] == dataset["name"] and row["population"] == "open_gripper"]
        key = [row for row in open_rows if row["distance_bin"] in {"0.05–0.10", "≤0.05"} and row["speed_bin"] == "≤0.05"]
        print(dataset["name"])
        for row in open_rows:
            if row["n_frames"] == 0:
                continue
            print(
                f"  d {row['distance_bin']:>10} |v| {row['speed_bin']:>9}  "
                f"n={row['n_frames']:5d} F={row['F']:.3f} "
                f"open={row['optimal_all_open']} gap={row['l1_gap_closed_minus_open']:.3f}"
            )

    _write_csv(OUT_DIR / "experiment2_cells.csv", rows)
    lag_header = "dataset,population,distance_bin,speed_bin,lag,p_close,median"
    lag_lines = [lag_header]
    for row in lag_rows:
        lag_lines.append(
            f"{row['dataset']},{row['population']},{row['distance_bin']},{row['speed_bin']},"
            f"{row['lag']},{row['p_close']:.6f},{row['median']}"
        )
    (OUT_DIR / "experiment2_lag_probability.csv").write_text("\n".join(lag_lines) + "\n", encoding="utf-8")
    _plot(OUT_DIR / "experiment2_bins.png", rows)
    (OUT_DIR / "experiment2_cells.json").write_text(
        json.dumps(
            {
                "K": K,
                "open_at_least": OPEN_AT_LEAST,
                "chunk": "gripper[t:t+K], the K actions supervised at frame t",
                "F": "fraction of chunks containing at least one gripper value < 0.5",
                "relative_speed": "|block_speed - finite_difference(end_effector_x) * frequency|",
                "belt_axis": "+x, the conveyor velocity used by the simulator",
                "primary_population": "current gripper command still open",
                "optimal": "coordinate-wise median; closed only at lags whose close rate exceeds 1/2",
                "min_frames_for_reliable": MIN_FRAMES,
                "bootstrap": f"{BOOTSTRAP_ROUNDS} episode resamples, seed {BOOTSTRAP_SEED}",
                "cells": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
