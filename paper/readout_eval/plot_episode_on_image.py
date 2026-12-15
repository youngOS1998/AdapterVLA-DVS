"""One head-camera frame per task, with displacement arrows on the image.

Each arrow starts at the target center. Its Euclidean length is the length in
the horizon plot. The frame is one belt frame on which the center lies on the
target and the 16-frame endpoint stays on the belt.
"""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import importlib.util

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("displacement_l1", _HERE / "displacement_l1.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

TASKS = _mod.TASKS
load_encoder = _mod.load_encoder
EventVolumeIndex = _mod.EventVolumeIndex

# One visible belt frame per task. dual is not the median episode: on that
# episode the projected center misses the checker and sits on the belt.
CHOSEN = {
    "block": ("episode_0000011.hdf5", 104),
    "rand_speed": ("episode_0000022.hdf5", 32),
    "multi": ("episode_0000035.hdf5", 28),
    "dual": ("episode_0000074.hdf5", 24),
}
ANN = "#1c1917"
PRED = "#d35400"
ANN4 = "#6f675f"
PRED4 = "#e08a4f"


def load_rgb(path: Path, frame: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        raw = handle["vision/cam_head/colors"][frame]
    image = Image.open(BytesIO(bytes(raw))).convert("RGB")
    return np.asarray(image)


def predict(encoder, index: EventVolumeIndex, path: Path, frame: int) -> dict:
    sample = index.sample(str(path), frame, 16)
    with torch.no_grad():
        future = encoder(sample["events"].unsqueeze(0), sample["query"].unsqueeze(0))["future"]
    return {
        "query": sample["query"].numpy(),
        "gt": sample["future_center"].numpy(),
        "pred": future[0].float().numpy(),
        "frame": frame,
    }


def _px(point: np.ndarray, width: int, height: int) -> tuple[float, float]:
    return float(point[0] * width), float(point[1] * height)


def _arrow(ax, start, end, color, lw, style, scale) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            linestyle=style,
            color=color,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
            joinstyle="round",
            zorder=4,
        )
    )


def draw(ax, image: np.ndarray, row: dict) -> dict:
    height, width = image.shape[:2]
    ax.imshow(image, extent=(0, width, height, 0), interpolation="nearest")
    query = row["query"]
    gt = row["gt"]
    pred = row["pred"]
    start = _px(query, width, height)
    # One SVG unit is one image pixel, so these widths stay sharp when scaled.
    for slot, color_a, color_p, lw, scale in (
        (3, ANN, PRED, 2.4, 11),
        (0, ANN4, PRED4, 1.8, 8),
    ):
        _arrow(ax, start, _px(query + gt[slot], width, height), color_a, lw, "-", scale)
        _arrow(ax, start, _px(query + pred[slot], width, height), color_p, lw, (0, (5, 2.2)), scale)
    ax.add_patch(Circle(start, radius=3.2, facecolor=ANN, edgecolor="none", zorder=6))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    return {
        "frame": int(row["frame"]),
        "h4_gt": float(np.linalg.norm(gt[0])),
        "h4_pred": float(np.linalg.norm(pred[0])),
        "h16_gt": float(np.linalg.norm(gt[3])),
        "h16_pred": float(np.linalg.norm(pred[3])),
    }


def save_one(image: np.ndarray, row: dict, out: Path) -> None:
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=72)
    ax = fig.add_axes((0, 0, 1, 1))
    draw(ax, image, row)
    fig.savefig(out, format="svg", dpi=72, pad_inches=0)
    plt.close(fig)
    text = out.read_text(encoding="utf-8")
    text = text.replace("<image ", '<image image-rendering="pixelated" ', 1)
    out.write_text(text, encoding="utf-8")


def main() -> None:
    meta = []
    for task, (episode, frame) in CHOSEN.items():
        spec = TASKS[task]
        path = spec["data"] / episode
        print(task, episode, frame, flush=True)
        encoder = load_encoder(spec["ckpt"])
        index = EventVolumeIndex(str(spec["root"]))
        row = predict(encoder, index, path, frame)
        image = load_rgb(path, frame)
        out = Path("/mnt/Projects_origin/VLA-Adapter-DVS/paper/figures") / f"displacement_on_image_{task}.svg"
        save_one(image, row, out)
        meta.append({"task": task, "episode": episode, "frame": frame, "file": out.name})
        print("wrote", out, flush=True)
    (_HERE / "episode_image_examples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
