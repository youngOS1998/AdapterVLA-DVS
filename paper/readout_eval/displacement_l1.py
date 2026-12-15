"""Displacement readout on demonstration frames.

The event head does not need the VLM. It pools the head-camera volume and
regresses four image-plane displacements. Frames whose target center is
outside the image are dropped, matching the training mask.
"""

from __future__ import annotations

import json
from pathlib import Path

import importlib.util

import h5py
import numpy as np
import torch


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ROOT = Path("/mnt/Projects_origin/VLA-Adapter-DVS")
EventMotionEncoder = _load(
    "event_encoder", _ROOT / "prismatic/models/event_encoder.py"
).EventMotionEncoder
EventVolumeIndex = _load(
    "event_volume", _ROOT / "prismatic/vla/datasets/event_volume.py"
).EventVolumeIndex

ROOT = Path("/mnt/Projects_origin/VLA-Adapter-DVS")
HORIZONS = (4, 8, 12, 16)
STRIDE = 4
TASKS = {
    "block": {
        "data": ROOT / "data/grasp_conveyor_block_2/ur3e_wsg/data",
        "root": ROOT / "data/grasp_conveyor_block_2",
        "ckpt": ROOT
        / "outputs/configs+grasp_conveyor_block_2+b16+lr-0.0001+lora-r64+dropout-0.0+event--image_aug--VLA-Adapter-Event--grasp_conveyor_block_2--20261125_202949--60000_chkpt/action_head--60000_checkpoint.pt",
    },
    "rand_speed": {
        "data": ROOT / "data/grasp_conveyor_rand_speed_2/ur3e_wsg/data",
        "root": ROOT / "data/grasp_conveyor_rand_speed_2",
        "ckpt": ROOT
        / "outputs/configs+grasp_conveyor_rand_speed_2+b16+lr-0.0001+lora-r64+dropout-0.0+event--image_aug--VLA-Adapter-Event--grasp_conveyor_rand_speed_2--20261123_102507--40000_chkpt/action_head--40000_checkpoint.pt",
    },
    "multi": {
        "data": ROOT / "data/grasp_conveyor_multi_2/ur3e_wsg/data",
        "root": ROOT / "data/grasp_conveyor_multi_2",
        "ckpt": ROOT
        / "outputs/configs+grasp_conveyor_multi_2+b16+lr-0.0001+lora-r64+dropout-0.0+event--image_aug--VLA-Adapter-Event--grasp_conveyor_multi_2--20261127_113658/action_head--latest_checkpoint.pt",
    },
    "dual": {
        "data": ROOT / "data/grasp_conveyor_dual_3/ur3e_wsg/data",
        "root": ROOT / "data/grasp_conveyor_dual_3",
        "ckpt": ROOT
        / "outputs/configs+grasp_conveyor_dual_3+b16+lr-0.0001+lora-r64+dropout-0.0+event--image_aug--VLA-Adapter-Event--grasp_conveyor_dual_3--20261203_224211--100000_chkpt/action_head--100000_checkpoint.pt",
    },
}


def load_encoder(path: Path) -> EventMotionEncoder:
    state = torch.load(path, map_location="cpu")
    weights = {
        key.replace("module.event_encoder.", ""): value.float()
        for key, value in state.items()
        if key.startswith("module.event_encoder.")
    }
    encoder = EventMotionEncoder(896)
    encoder.load_state_dict(weights)
    encoder.eval()
    return encoder


def angle_deg(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Absolute angle in degrees. Zero-length vectors are left as nan."""
    dot = np.sum(pred * gt, axis=-1)
    denom = np.linalg.norm(pred, axis=-1) * np.linalg.norm(gt, axis=-1)
    cos = np.divide(dot, denom, out=np.full(dot.shape, np.nan), where=denom > 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def summarize(task: str, spec: dict) -> dict:
    encoder = load_encoder(spec["ckpt"])
    files = sorted(spec["data"].glob("episode_*.hdf5"))
    index = EventVolumeIndex(str(spec["root"]))
    l1 = [[] for _ in HORIZONS]
    pred_len = [[] for _ in HORIZONS]
    gt_len = [[] for _ in HORIZONS]
    ang = [[] for _ in HORIZONS]
    zero_l1 = [[] for _ in HORIZONS]
    batch_vol, batch_q, batch_gt, batch_mask = [], [], [], []

    def flush() -> None:
        if not batch_vol:
            return
        volume = torch.stack(batch_vol)
        query = torch.stack(batch_q)
        with torch.no_grad():
            pred = encoder(volume, query)["future"].float().numpy()
        gt = torch.stack(batch_gt).numpy()
        mask = torch.stack(batch_mask).numpy()
        for row in range(pred.shape[0]):
            for slot in range(4):
                if mask[row, slot] < 0.5:
                    continue
                l1[slot].append(np.abs(pred[row, slot] - gt[row, slot]).sum())
                pred_len[slot].append(float(np.linalg.norm(pred[row, slot])))
                gt_len[slot].append(float(np.linalg.norm(gt[row, slot])))
                ang[slot].append(float(angle_deg(pred[row, slot], gt[row, slot])))
                zero_l1[slot].append(np.abs(gt[row, slot]).sum())
        batch_vol.clear()
        batch_q.clear()
        batch_gt.clear()
        batch_mask.clear()

    for path in files:
        with h5py.File(path, "r") as handle:
            n_frames = max(int(handle["vision/cam_head/events/offset"].shape[0]) - 1, 0)
        for frame in range(0, n_frames, STRIDE):
            sample = index.sample(str(path), frame, 16)
            if float(sample["query_mask"]) <= 0 or float(sample["future_center_mask"].sum()) <= 0:
                continue
            batch_vol.append(sample["events"])
            batch_q.append(sample["query"])
            batch_gt.append(sample["future_center"])
            batch_mask.append(sample["future_center_mask"])
            if len(batch_vol) == 64:
                flush()
        index._episodes.pop(str(path), None)
    flush()
    def mean(xs):
        arr = np.asarray([x for x in xs if np.isfinite(x)], dtype=np.float64)
        return float(arr.mean()) if len(arr) else None

    per_h = []
    for slot, horizon in enumerate(HORIZONS):
        per_h.append(
            {
                "h": horizon,
                "n": len(l1[slot]),
                "l1": mean(l1[slot]),
                "zero_l1": mean(zero_l1[slot]),
                "pred_len": mean(pred_len[slot]),
                "gt_len": mean(gt_len[slot]),
                "angle_deg": mean(ang[slot]),
            }
        )
    l1_all = [row["l1"] for row in per_h if row["l1"] is not None]
    print(task, "frames", per_h[0]["n"], flush=True)
    return {
        "task": task,
        "episodes": len(files),
        "stride": STRIDE,
        "mean_l1": float(np.mean(l1_all)) if l1_all else None,
        "horizons": per_h,
    }


def main() -> None:
    rows = [summarize(name, spec) for name, spec in TASKS.items()]
    out = Path(__file__).with_name("displacement_l1.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
