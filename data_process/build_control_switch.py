#!/usr/bin/env python3
"""Write control_switch.jsonl and the close-grasp event slices.

This replaces ``dvs_rgb_vla.build_split`` from the removed DVSVLA repo.
The switch label is 0 while the gripper is farther than 0.20 m from the
grasp contact, 1 from that approach through a 0.05 m lift, then 0 again.
``query`` / ``query_ok`` are the target center in the head camera.

    python data_process/build_control_switch.py \
        --data-root /mnt/Projects_origin/VLA-Adapter-DVS/data/grasp_conveyor_block_2 \
        --switch-out /mnt/Projects_origin/VLA-Adapter-DVS/data/grasp_conveyor_block_2/ur3e_wsg/control_switch.jsonl \
        --dvs-root /mnt/Projects_origin/VLA-Adapter-DVS/data/grasp_conveyor_block_2_dvs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

NEAR_DISTANCE_M = 0.20
LIFT_HANDOFF_M = 0.05
GRIPPER_CLOSED = 0.2
GRIPPER_HOLDING = 0.5
BELT_Y_M = 0.0
BELT_Z_M = 0.80
_CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 control_switch.jsonl，并切出接近到抬起的事件片段")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--switch-out", type=Path, required=True)
    parser.add_argument("--dvs-root", type=Path, required=True)
    parser.add_argument("--near-m", type=float, default=NEAR_DISTANCE_M)
    parser.add_argument("--lift-m", type=float, default=LIFT_HANDOFF_M)
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="只写 control_switch.jsonl，不切 hdf5。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.data_root.expanduser().resolve()
    paths = discover_episodes(root)
    if not paths:
        raise SystemExit(f"没有找到带事件相机的轨迹: {root}")
    records = []
    index_records = []
    for number, path in enumerate(paths, start=1):
        record, centers = label_episode(path, root, args.near_m, args.lift_m)
        records.append(record)
        if record["t_lift"] > record["t_near"]:
            if not args.labels_only:
                destination = args.dvs_root / record["file"]
                slice_episode(path, destination, record["t_near"], record["t_lift"], centers)
            index_records.append(
                {
                    "file": record["file"],
                    "source": str(path),
                    "t_near": record["t_near"],
                    "t_close": record["t_close"],
                    "t_lift": record["t_lift"],
                    "frames": record["t_lift"] - record["t_near"],
                }
            )
        if number == 1 or number % 10 == 0 or number == len(paths):
            print(f"labeled {number}/{len(paths)} {path.name}", flush=True)
    write_jsonl(args.switch_out, records)
    if not args.labels_only:
        index_path = args.dvs_root / "dvs_index.jsonl"
        write_jsonl(index_path, index_records)
        print(f"dvs episodes {index_path}", flush=True)
    print_summary(records, args.switch_out)


def discover_episodes(root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for path in sorted(root.rglob("episode_*.hdf5")):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        with h5py.File(path, "r") as handle:
            if "vision/cam_head/events/xy_t_p" in handle and "vision/cam_head/colors" in handle:
                found.append(path)
    return found


def label_episode(path: Path, root: Path, near_m: float, lift_m: float) -> tuple[dict, np.ndarray]:
    with h5py.File(path, "r") as handle:
        ee = handle["state/right_ee_poses"][:, :3].astype(np.float32)
        grip = column(handle["state/right_ee_joint_states"][:])
        offset = handle["vision/cam_head/events/offset"][:].astype(np.int64)
    stages, contact, distance = distance_split(ee, grip, near_m, lift_m)
    queries, valid = object_image_centers(path)
    limit = min(len(ee), len(grip), len(queries), len(offset) - 1)
    queries = queries[:limit]
    valid = valid[:limit]
    if stages.t_return > stages.t_switch:
        centers = window_centers(queries, stages.t_switch, stages.t_return)
    else:
        centers = np.zeros((0, 2), dtype=np.float32)
    switch = np.zeros(limit, dtype=np.int64)
    switch[stages.t_switch : min(stages.t_return, limit)] = 1
    record = {
        "file": path.resolve().relative_to(root).as_posix(),
        "t_near": int(stages.t_switch),
        "t_close": int(stages.t_close),
        "t_lift": int(stages.t_return),
        "near_m": float(near_m),
        "lift_m": float(lift_m),
        "contact_xyz": [float(value) for value in contact],
        "distance": [float(value) for value in distance[:limit]],
        "switch": [int(value) for value in switch],
        "query": [[float(item) for item in row] for row in queries[:limit]],
        "query_ok": [int(bool(item)) for item in valid[:limit]],
    }
    return record, centers


class Stages:
    def __init__(self, t_switch: int, t_descend: int, t_close: int, t_return: int):
        self.t_switch = t_switch
        self.t_descend = t_descend
        self.t_close = t_close
        self.t_return = t_return


def distance_split(
    ee_xyz: np.ndarray,
    gripper: np.ndarray,
    near_m: float = NEAR_DISTANCE_M,
    lift_m: float = LIFT_HANDOFF_M,
) -> tuple[Stages, np.ndarray, np.ndarray]:
    """Contact is the end-effector point where the gripper first closes."""
    ee = np.asarray(ee_xyz, dtype=np.float32)
    if ee.ndim == 1:
        ee = ee.reshape(1, -1)
    ee = ee.reshape(ee.shape[0], -1)[:, :3]
    grip = np.asarray(gripper, dtype=np.float32).reshape(-1)
    length = int(ee.shape[0])
    dist = np.zeros(length, dtype=np.float32)
    if length == 0:
        return Stages(0, 0, 0, 0), np.zeros(3, np.float32), dist
    closed = np.flatnonzero(grip < GRIPPER_CLOSED)
    if closed.size == 0:
        return Stages(length, length, max(length - 1, 0), length), ee[0].copy(), dist
    t_close = int(closed[0])
    contact = ee[t_close].astype(np.float32).copy()
    dist = np.linalg.norm(ee - contact[None, :], axis=1).astype(np.float32)
    z_contact = float(ee[: t_close + 1, 2].min())
    t_lift = length
    found = False
    for index in range(t_close + 1, length):
        if float(ee[index, 2]) >= z_contact + lift_m and float(grip[index]) < GRIPPER_HOLDING:
            t_lift = index
            found = True
            break
    if not found:
        opened = np.flatnonzero(grip[t_close + 1 :] >= GRIPPER_HOLDING)
        t_lift = int(t_close + 1 + opened[0]) if opened.size else length
    near = dist[: t_close + 1] <= near_m
    outside = np.flatnonzero(~near)
    t_near = 0 if outside.size == 0 else int(outside[-1]) + 1
    t_near = int(np.clip(t_near, 0, t_close))
    if t_lift <= t_near:
        t_lift = min(length, max(t_close + 1, t_near + 1))
    return Stages(t_near, t_near, t_close, t_lift), contact, dist


def column(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    return np.asarray(array, dtype=np.float32).reshape(array.shape[0], -1).mean(axis=1)


def window_centers(points: np.ndarray, begin: int, end: int) -> np.ndarray:
    if end < begin or len(points) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    index = np.clip(np.arange(begin, end + 1), 0, len(points) - 1)
    return np.asarray(points[index], dtype=np.float32)


def object_image_centers(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    clock = clock_row(path)
    with h5py.File(path, "r") as handle:
        shape = handle["vision/cam_head/shape"][:2]
        height, width = int(shape[0]), int(shape[1])
        ee = handle["state/right_ee_poses"][:, :3].astype(np.float64)
        grip = np.asarray(handle["state/right_ee_joint_states"][:], dtype=np.float64).reshape(ee.shape[0], -1).mean(axis=1)
        intrinsic = handle["vision/cam_head/intrinsic_matrix"][:].astype(np.float64)
        extrinsic = handle["vision/cam_head/extrinsics_matrix"][:].astype(np.float64)
        offset = handle["vision/cam_head/events/offset"][:].astype(np.int64)
        times = handle["vision/cam_head/events/xy_t_p"][:, 2]
    limit = min(len(ee), len(grip), len(intrinsic), len(extrinsic), len(offset) - 1)
    stamps = frame_times(times, offset, limit)
    closed = np.flatnonzero(grip[:limit] < GRIPPER_CLOSED)
    t_close = int(closed[0]) if closed.size else limit - 1
    opened = np.flatnonzero(grip[t_close + 1 : limit] >= GRIPPER_HOLDING)
    t_release = int(t_close + 1 + opened[0]) if opened.size else limit
    belt_at_close = belt_point(clock, float(stamps[t_close]))
    offset_xyz = belt_at_close - ee[t_close]
    placed = np.array([float(clock["tray_x"]), float(clock["tray_y"]), BELT_Z_M], dtype=np.float64)
    points = np.zeros((limit, 2), dtype=np.float32)
    valid = np.zeros(limit, dtype=np.bool_)
    for frame in range(limit):
        if frame <= t_close:
            xyz = belt_point(clock, float(stamps[frame]))
        elif frame < t_release:
            xyz = ee[frame] + offset_xyz
        else:
            xyz = placed
        projected = project(xyz, intrinsic[frame], extrinsic[frame], width, height)
        if projected is None:
            points[frame] = 0.5
            continue
        points[frame] = projected[0]
        valid[frame] = projected[1]
    return points, valid


def belt_point(clock: dict, timestamp: float) -> np.ndarray:
    traveled = float(clock["block_speed"]) * (timestamp - float(clock["close_time_s"]))
    return np.array([float(clock["grasp_x"]) + traveled, BELT_Y_M, BELT_Z_M], dtype=np.float64)


def project(xyz, intrinsic, extrinsic, width, height):
    camera = _CV_FROM_GL @ np.linalg.inv(extrinsic) @ np.array([xyz[0], xyz[1], xyz[2], 1.0])
    if camera[2] <= 1e-6:
        return None
    pix = intrinsic @ camera[:3]
    u = float(pix[0] / camera[2] / max(width, 1))
    v = float(pix[1] / camera[2] / max(height, 1))
    inside = 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
    clipped = np.array([np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)], dtype=np.float32)
    return clipped, inside


def frame_times(times: np.ndarray, offset: np.ndarray, limit: int) -> np.ndarray:
    stamps = np.full(limit, np.nan, dtype=np.float64)
    for index in range(limit):
        chunk = times[int(offset[index]) : int(offset[index + 1])]
        if len(chunk):
            stamps[index] = float(chunk.min())
    good = np.isfinite(stamps)
    if not np.any(good):
        return np.arange(limit, dtype=np.float64) * 0.12
    positions = np.arange(limit, dtype=np.float64)
    return np.interp(positions, positions[good], stamps[good])


def clock_row(path: Path) -> dict:
    clock_path = path.resolve().parent.parent / "clock.jsonl"
    if not clock_path.is_file():
        raise FileNotFoundError(f"找不到目标物轨迹 {clock_path}")
    episode = episode_id(path)
    chosen = None
    for line in clock_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["episode"]) == episode:
            chosen = row
    if chosen is None:
        raise KeyError(f"{clock_path} 里没有 episode {episode}")
    return chosen


def episode_id(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    if not digits:
        raise ValueError(f"轨迹文件名里没有编号: {path.name}")
    return int(digits)


def slice_episode(src: Path, dst: Path, t0: int, t1: int, centers: np.ndarray) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        n_frames = int(fin["state/right_ee_poses"].shape[0])

        def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
            if isinstance(obj, h5py.Group):
                fout.require_group(name)
                return
            if name.endswith("events/xy_t_p"):
                offset_name = name[: -len("xy_t_p")] + "offset"
                off = fin[offset_name][:]
                data = fin[name][int(off[t0]) : int(off[t1])]
            elif name.endswith("events/offset"):
                window = fin[name][t0 : t1 + 1]
                data = window - window[0]
            elif obj.ndim >= 1 and obj.shape[0] == n_frames:
                data = fin[name][t0:t1]
            else:
                data = fin[name][()]
            parent = name.rsplit("/", 1)[0] if "/" in name else ""
            if parent:
                fout.require_group(parent)
            fout.create_dataset(name, data=data)

        fin.visititems(visitor)
        fout.require_group("control")
        fout.create_dataset("control/center", data=np.asarray(centers, dtype=np.float32))
        for key, value in fin.attrs.items():
            fout.attrs[key] = value
        fout.attrs["control_role"] = "dvs"
        fout.attrs["source_episode"] = str(src)
        fout.attrs["t_near"] = int(t0)
        fout.attrs["t_lift"] = int(t1)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_summary(records: list[dict], switch_path: Path) -> None:
    widths = [item["t_lift"] - item["t_near"] for item in records]
    frames = [len(item["switch"]) for item in records]
    dvs_frames = sum(widths)
    total = sum(frames)
    kept = sum(1 for width in widths if width > 0)
    print(
        f"episodes {len(records)} kept {kept} "
        f"dvs frames min/median/max {min(widths)}/{int(np.median(widths))}/{max(widths)} "
        f"dvs fraction {dvs_frames / max(total, 1):.3f}",
        flush=True,
    )
    print(f"switch labels {switch_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
