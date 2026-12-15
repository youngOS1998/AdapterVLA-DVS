"""One demonstration per task: displacement length along that episode.

The episode is the one whose mean displacement L1 is closest to the median
of the 100 demonstrations, among episodes that keep the 16-frame target
inside the image for a readable stretch. This is an example of the quantity
averaged in the horizon plot, not a best-case episode.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("displacement_l1", _HERE / "displacement_l1.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

HORIZONS = _mod.HORIZONS
TASKS = _mod.TASKS
load_encoder = _mod.load_encoder
EventVolumeIndex = _mod.EventVolumeIndex

SCORE_STRIDE = 4
MIN_H16 = 8
# 4-frame pair is lighter; 16-frame pair matches the mean figure.
SHOW = ((0, "4 frames"), (3, "16 frames"))
ANN_COLORS = {0: "#8a837c", 3: "#2c2824"}
PRED_COLORS = {0: "#e08a4f", 3: "#c45c26"}
AXIS = "#5c534a"


def frequency(path: Path) -> float:
    with h5py.File(path, "r") as handle:
        return float(handle["additional_info/frequency"][()])


def n_frames(path: Path) -> int:
    with h5py.File(path, "r") as handle:
        return max(int(handle["vision/cam_head/events/offset"].shape[0]) - 1, 0)


def collect(encoder, index: EventVolumeIndex, path: Path, stride: int) -> dict:
    chunks = []
    frames, volumes, queries, gts, masks = [], [], [], [], []

    def flush() -> None:
        if not volumes:
            return
        with torch.no_grad():
            pred = encoder(torch.stack(volumes), torch.stack(queries))["future"].float().numpy()
        chunks.append(
            {
                "frame": np.asarray(frames, dtype=np.int32),
                "pred": pred,
                "gt": torch.stack(gts).numpy(),
                "mask": torch.stack(masks).numpy(),
            }
        )
        frames.clear()
        volumes.clear()
        queries.clear()
        gts.clear()
        masks.clear()

    total = n_frames(path)
    for frame in range(0, total, stride):
        sample = index.sample(str(path), frame, 16)
        if float(sample["query_mask"]) <= 0 or float(sample["future_center_mask"].sum()) <= 0:
            continue
        frames.append(frame)
        volumes.append(sample["events"])
        queries.append(sample["query"])
        gts.append(sample["future_center"])
        masks.append(sample["future_center_mask"])
        if len(volumes) == 64:
            flush()
    flush()
    index._episodes.pop(str(path), None)
    return _pack(chunks)


def _pack(chunks) -> dict:
    rows = [chunk for chunk in chunks if isinstance(chunk, dict)]
    if not rows:
        return {
            "frame": np.zeros(0, dtype=np.int32),
            "pred": np.zeros((0, 4, 2), dtype=np.float32),
            "gt": np.zeros((0, 4, 2), dtype=np.float32),
            "mask": np.zeros((0, 4), dtype=np.float32),
        }
    return {
        "frame": np.concatenate([row["frame"] for row in rows]),
        "pred": np.concatenate([row["pred"] for row in rows]),
        "gt": np.concatenate([row["gt"] for row in rows]),
        "mask": np.concatenate([row["mask"] for row in rows]),
    }


def mean_l1(series: dict) -> float:
    if len(series["frame"]) == 0:
        return float("nan")
    err = np.abs(series["pred"] - series["gt"]).sum(axis=-1)
    valid = series["mask"] > 0.5
    if not np.any(valid):
        return float("nan")
    return float(err[valid].mean())


def choose_episode(encoder, spec: dict) -> tuple[Path, float, float]:
    files = sorted(spec["data"].glob("episode_*.hdf5"))
    index = EventVolumeIndex(str(spec["root"]))
    scored = []
    for path in files:
        series = collect(encoder, index, path, SCORE_STRIDE)
        n16 = int((series["mask"][:, 3] > 0.5).sum()) if len(series["frame"]) else 0
        scored.append((mean_l1(series), n16, path))
        print(f"  {path.name} l1={scored[-1][0]:.4f} n16={n16}", flush=True)
    usable = [row for row in scored if row[1] >= MIN_H16 and np.isfinite(row[0])]
    if not usable:
        usable = [row for row in scored if np.isfinite(row[0])]
    errors = np.asarray([row[0] for row in usable], dtype=np.float64)
    median = float(np.median(errors))
    chosen = min(usable, key=lambda row: (abs(row[0] - median), -row[1]))
    return chosen[2], float(chosen[0]), median


def dense_series(encoder, spec: dict, path: Path) -> dict:
    index = EventVolumeIndex(str(spec["root"]))
    series = collect(encoder, index, path, 1)
    series["hz"] = frequency(path)
    series["path"] = str(path)
    return series


def lengths(series: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hz = series["hz"]
    time = series["frame"].astype(np.float64) / hz
    pred = np.linalg.norm(series["pred"], axis=-1)
    gt = np.linalg.norm(series["gt"], axis=-1)
    valid = series["mask"] > 0.5
    pred = np.where(valid, pred, np.nan)
    gt = np.where(valid, gt, np.nan)
    if np.any(valid):
        time = time - np.nanmin(time[np.any(valid, axis=1)])
    return time, gt, pred


def plot(panels: list[dict], out: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": AXIS,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "text.color": "#2c2824",
            "axes.linewidth": 0.8,
        }
    )
    drawn = [lengths(panel["series"]) for panel in panels]
    finite = np.concatenate([gt[np.isfinite(gt)] for _, gt, _ in drawn if np.any(np.isfinite(gt))])
    ymax = float(np.max(finite)) if len(finite) else 0.2
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 3.05), sharey=True)
    for ax, panel, (time, gt, pred) in zip(axes, panels, drawn):
        for slot, _name in SHOW:
            ax.plot(time, gt[:, slot], color=ANN_COLORS[slot], lw=1.7, solid_capstyle="round")
            ax.plot(
                time,
                pred[:, slot],
                color=PRED_COLORS[slot],
                lw=1.6,
                ls=(0, (4, 1.6)),
                solid_capstyle="round",
            )
        ax.set_title(panel["task"])
        ax.set_xlabel("time (s)")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
        ax.set_ylim(0, max(0.18, ymax * 1.08))
    axes[0].set_ylabel("displacement length")
    handles = [
        Line2D([0], [0], color=ANN_COLORS[0], lw=1.7, label="annotation, 4 frames"),
        Line2D([0], [0], color=PRED_COLORS[0], lw=1.6, ls=(0, (4, 1.6)), label="prediction, 4 frames"),
        Line2D([0], [0], color=ANN_COLORS[3], lw=1.7, label="annotation, 16 frames"),
        Line2D([0], [0], color=PRED_COLORS[3], lw=1.6, ls=(0, (4, 1.6)), label="prediction, 16 frames"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        columnspacing=1.1,
        handlelength=2.6,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)


def replot() -> None:
    meta_path = _HERE / "episode_length_examples.json"
    chosen = {row["task"]: row["episode"] for row in json.loads(meta_path.read_text(encoding="utf-8"))}
    panels = []
    for task, spec in TASKS.items():
        print("replot", task, chosen[task], flush=True)
        encoder = load_encoder(spec["ckpt"])
        path = spec["data"] / chosen[task]
        panels.append({"task": task, "series": dense_series(encoder, spec, path)})
    out = Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper/figures/displacement_length_episode")
    plot(panels, out)
    print("wrote", out.with_suffix(".png"), flush=True)


def main() -> None:
    panels = []
    meta = []
    for task, spec in TASKS.items():
        print(task, flush=True)
        encoder = load_encoder(spec["ckpt"])
        path, error, median = choose_episode(encoder, spec)
        series = dense_series(encoder, spec, path)
        panels.append({"task": task, "series": series})
        meta.append(
            {
                "task": task,
                "episode": path.name,
                "episode_l1": error,
                "median_l1": median,
                "hz": series["hz"],
                "frames": int(len(series["frame"])),
            }
        )
        print(f"chosen {path.name} l1={error:.4f} median={median:.4f}", flush=True)
    out = Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper/figures/displacement_length_episode")
    plot(panels, out)
    Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper/readout_eval/episode_length_examples.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        replot()
    else:
        main()
