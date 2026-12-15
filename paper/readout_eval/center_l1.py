"""Center-head L1 on the training demonstrations.

Images, language, and proprio come from the same hdf5 the RLDS conversion
used. The center label is query / query_ok. Event volumes are not read.
Frames are every fourth step, matching the displacement readout.
"""

import argparse
import io
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", required=True)
parser.add_argument("--event_root", required=True)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--action_head", required=True)
parser.add_argument("--proprio", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--stride", type=int, default=4)
args = parser.parse_args()

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import h5py
import numpy as np
import torch

torch.set_num_threads(4)
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.backbones.llm.prompting import QwenPromptBuilder
from prismatic.models.projectors import ProprioProjector
from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS, PROPRIO_DIM
from prismatic.vla.datasets.event_volume import centers_from_switch, object_image_centers

IMAGE_HW = (256, 256)


def strip_module(state):
    cleaned = {}
    for key, value in state.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def load_vla(ckpt, device):
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    config_dir = "pretrained_models/configs"
    processor = AutoProcessor.from_pretrained(config_dir, trust_remote_code=True)
    config = AutoConfig.from_pretrained(config_dir)
    vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16)
    merged = load_file(os.path.join(ckpt, "model.safetensors"))
    missing, unexpected = vla.load_state_dict(merged, strict=False)
    allowed_missing = {"language_model.lm_head.weight"}
    if set(missing) - allowed_missing or unexpected:
        raise SystemExit(f"merged VLA mismatch missing={missing[:10]} unexpected={unexpected[:10]}")
    if hasattr(vla, "tie_weights"):
        vla.tie_weights()
    vla.vision_backbone.set_num_images_in_input(2)
    vla = vla.to(device).eval()
    for param in vla.parameters():
        param.requires_grad_(False)
    return vla, processor


def load_heads(vla, device):
    num_patches = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input()
    head = L1RegressionActionHead(
        input_dim=vla.llm_dim,
        hidden_dim=vla.llm_dim,
        action_dim=7,
        num_task_tokens=num_patches,
        use_pro_version=True,
        use_events=True,
    )
    head.load_state_dict(strip_module(torch.load(args.action_head, map_location="cpu", weights_only=True)))
    head = head.to(dtype=torch.bfloat16, device=device).eval()
    proprio = ProprioProjector(llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)
    proprio.load_state_dict(strip_module(torch.load(args.proprio, map_location="cpu", weights_only=True)))
    proprio = proprio.to(dtype=torch.bfloat16, device=device).eval()
    return head, proprio, num_patches


def proprio_norm(stats):
    low = np.asarray(stats["q01"], dtype=np.float32)
    high = np.asarray(stats["q99"], dtype=np.float32)
    unused = np.asarray(stats["min"], dtype=np.float32) == np.asarray(stats["max"], dtype=np.float32)

    def apply(raw):
        scaled = np.clip(2.0 * (raw - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0)
        return np.where(unused, 0.0, scaled).astype(np.float32)

    return apply


def instruction_for(episode_id, inst_path, fallback):
    candidates = []
    if inst_path.is_file():
        payload = json.loads(inst_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            candidates = [str(item) for item in (payload.get("seen") or payload.get("unseen") or [])]
        elif isinstance(payload, list):
            candidates = [str(item) for item in payload]
    if not candidates and fallback:
        try:
            parsed = json.loads(fallback)
        except json.JSONDecodeError:
            parsed = fallback
        if isinstance(parsed, dict):
            candidates = [str(item) for item in (parsed.get("seen") or parsed.get("unseen") or [])]
        elif isinstance(parsed, list):
            candidates = [str(item) for item in parsed]
        else:
            candidates = [str(parsed)]
    texts = [text.strip() for text in candidates if str(text).strip()]
    if not texts:
        return "complete the task."
    rng = np.random.RandomState(episode_id)
    return texts[int(rng.randint(len(texts)))]


def decode_image(raw):
    payload = raw.tobytes() if isinstance(raw, np.ndarray) else bytes(raw)
    image = Image.open(io.BytesIO(payload)).convert("RGB")
    if image.size != (IMAGE_HW[1], IMAGE_HW[0]):
        image = image.resize((IMAGE_HW[1], IMAGE_HW[0]), Image.BILINEAR)
    return image


def build_prefix(tokenizer, lang):
    prompt_builder = QwenPromptBuilder("openvla")
    prompt_builder.add_turn("human", f"What action should the robot take to {lang}?")
    prompt_builder.add_turn("gpt", "")
    input_ids = tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
    if len(input_ids) >= 3:
        del input_ids[-3]
        del input_ids[-2]
        del input_ids[-1]
    return input_ids


def main():
    device = torch.device("cuda:0")
    print(f"dataset={args.dataset_name} stride={args.stride}", flush=True)
    vla, processor = load_vla(args.ckpt, device)
    head, proprio_projector, num_patches = load_heads(vla, device)
    with open(os.path.join(args.ckpt, "dataset_statistics.json"), encoding="utf-8") as handle:
        stats = json.load(handle)[args.dataset_name]["proprio"]
    normalize = proprio_norm(stats)

    tokenizer = processor.tokenizer
    action_tokenizer = ActionTokenizer(tokenizer)
    dummy = action_tokenizer(np.zeros((NUM_ACTIONS_CHUNK, 7), dtype=np.float32), True)
    flat = [item for group in dummy for item in group]
    if len(flat) < NUM_TOKENS:
        raise SystemExit(f"action tokens {len(flat)} < {NUM_TOKENS}")
    action_ids = flat[:NUM_TOKENS]
    transform = processor.image_processor.apply_transform
    collator = PaddedCollatorForActionPrediction(
        tokenizer.model_max_length, tokenizer.pad_token_id, padding_side="right"
    )

    root = Path(args.event_root)
    files = sorted((root / "ur3e_wsg" / "data").glob("episode_*.hdf5"))
    inst_dir = root / "ur3e_wsg" / "instruction"
    label_cache = {}
    print(f"episodes={len(files)} num_patches={num_patches}", flush=True)

    abs_sum = 0.0
    center_sum = 0.0
    count = 0
    seen = 0
    started = time.time()
    pending = []

    def flush(force=False):
        nonlocal abs_sum, center_sum, count, seen
        while len(pending) >= args.batch_size or (force and pending):
            take = pending[: args.batch_size]
            del pending[: args.batch_size]
            batch = collator(take)
            input_ids = batch["input_ids"].to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = vla(
                    input_ids=input_ids,
                    attention_mask=batch["attention_mask"].to(device),
                    pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device),
                    labels=batch["labels"].to(device),
                    output_hidden_states=True,
                    proprio=batch["proprio"],
                    proprio_projector=proprio_projector,
                    noisy_actions=None,
                    noisy_action_projector=None,
                    diffusion_timestep_embeddings=None,
                    use_film=False,
                )
            labels = batch["labels"][:, 1:].to(device)
            mask = get_current_action_mask(labels) | get_next_actions_mask(labels)
            text_hidden = output.hidden_states[-1][:, num_patches:-1]
            batch_size = input_ids.shape[0]
            actions_hidden = text_hidden[mask].reshape(batch_size, NUM_TOKENS, -1)
            pooled = actions_hidden.mean(dim=1)
            proprio = batch["proprio"].reshape(batch_size, -1).to(device=device, dtype=pooled.dtype)
            pred = head.query_head(torch.cat([pooled, proprio], dim=-1)).float()
            target = batch["query"].to(device=device, dtype=torch.float32)
            weight = batch["query_mask"].to(device=device, dtype=torch.float32)
            per = (pred - target).abs().sum(dim=-1)
            center = (target - 0.5).abs().sum(dim=-1)
            abs_sum += float((per * weight).sum())
            center_sum += float((center * weight).sum())
            count += int(weight.sum().item())
            seen += batch_size
            if seen % (args.batch_size * 5) < args.batch_size:
                elapsed = time.time() - started
                print(
                    f"seen={seen} valid={count} l1={abs_sum / max(count, 1):.4f} "
                    f"rate={seen / max(elapsed, 1e-6):.1f}/s",
                    flush=True,
                )

    for path in files:
        episode_id = int("".join(ch for ch in path.stem if ch.isdigit()))
        with h5py.File(path, "r") as handle:
            limit = max(int(handle["vision/cam_head/events/offset"].shape[0]) - 1, 0)
            found = centers_from_switch(path, str(root), limit, label_cache)
            if found is None:
                queries, valid = object_image_centers(path)
            else:
                queries, valid = found
            n_frames = min(
                len(queries),
                limit,
                int(handle["state/right_arm_joint_states"].shape[0]),
                int(handle["vision/cam_head/colors"].shape[0]),
                int(handle["vision/cam_right_wrist/colors"].shape[0]),
            )
            joints = handle["state/right_arm_joint_states"][:n_frames, :6].astype(np.float32)
            grip = np.clip(handle["state/right_ee_joint_states"][:n_frames].reshape(-1), 0.0, 1.0)
            fallback = handle["instructions"][()] if "instructions" in handle else b""
            if isinstance(fallback, bytes):
                fallback = fallback.decode("utf-8")
            head_raw = handle["vision/cam_head/colors"]
            wrist_raw = handle["vision/cam_right_wrist/colors"]
            frames = list(range(0, n_frames, args.stride))
            images = [(decode_image(head_raw[frame]), decode_image(wrist_raw[frame])) for frame in frames]
        proprio_all = normalize(np.concatenate([joints, grip[:, None]], axis=1))
        lang = instruction_for(
            episode_id,
            inst_dir / f"episode_{episode_id:07d}.json",
            fallback,
        ).lower()
        prefix = build_prefix(tokenizer, lang)
        input_ids = torch.tensor(prefix + action_ids, dtype=torch.long)
        labels = input_ids.clone()
        # Loss and the action mask cover the action tokens only, same as training.
        labels[: -(NUM_TOKENS + 1)] = IGNORE_INDEX
        for frame, (head_img, wrist_img) in zip(frames, images):
            pending.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "pixel_values": transform(head_img),
                    "pixel_values_wrist": transform(wrist_img),
                    "proprio": proprio_all[frame],
                    "actions": np.zeros((NUM_ACTIONS_CHUNK, 7), dtype=np.float32),
                    "events": torch.zeros(2, 8, 32, 32),
                    "query": torch.tensor(queries[frame], dtype=torch.float32),
                    "query_mask": torch.tensor(1.0 if bool(valid[frame]) else 0.0),
                    "future_center": torch.zeros(4, 2),
                    "future_center_mask": torch.zeros(4),
                }
            )
        flush(False)
    flush(True)

    result = {
        "dataset": args.dataset_name,
        "checkpoint": args.ckpt,
        "action_head": args.action_head,
        "stride": args.stride,
        "frames_seen": seen,
        "valid": count,
        "center_l1": abs_sum / count if count else None,
        "image_center_l1": center_sum / count if count else None,
        "image_aug": False,
        "note": "training demonstrations, every 4th frame, normalized image coordinates, L1 is |dx|+|dy|",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
