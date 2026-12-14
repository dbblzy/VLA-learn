"""Predict eight SO-101 joint targets from two observations. No robot connection."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import DDIMScheduler
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from safetensors.torch import load_model

from prepare import CAMS, DATA, H, W, resize_rgb

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def recorded_pair(episode, frame):
    """Read only t-1 and t. Never read demonstrator actions or cross an episode boundary."""
    table = pq.read_table(
        DATA / "data",
        columns=["index", "frame_index", OBS_STATE],
        filters=[("episode_index", "=", episode), ("frame_index", "in", [frame - 1, frame])],
    )
    if table["frame_index"].to_pylist() != [frame - 1, frame]:
        raise ValueError("Choose a valid episode and a frame with a previous frame in that episode.")
    start, end = table["index"].to_pylist()
    if end != start + 1:
        raise ValueError("Expected two consecutive video frames.")
    pixels = np.empty((2, 2, H, W, 3), dtype=np.uint8)
    for camera, key in enumerate(CAMS):
        files = list((DATA / "videos" / key).rglob("*.mp4"))
        if len(files) != 1:
            raise ValueError(f"Expected one video for {key}. Run git lfs pull in the repository.")
        video = cv2.VideoCapture(str(files[0]))
        try:
            if not video.isOpened() or not video.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise ValueError(f"Cannot open or seek {files[0]}. Check git lfs pull.")
            for t in range(2):
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"Cannot decode {key} at index {start + t}.")
                resize_rgb(bgr, key, pixels[t, camera])
        finally:
            video.release()
    return pixels, table[OBS_STATE].to_pylist()


def image_pair(path):
    """Load a JSON pair of observations. Image paths are relative to the JSON file."""
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("Expected a JSON array with two observations, previous then current.")
    pixels = np.empty((2, 2, H, W, 3), dtype=np.uint8)
    for t, row in enumerate(rows):
        if not isinstance(row, dict) or not {"front", "wrist", "state"} <= row.keys():
            raise ValueError("Each observation needs front, wrist and state.")
        for camera, key in enumerate(CAMS):
            image_path = path.parent / row[key.split(".")[-1]]
            bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode {image_path}.")
            resize_rgb(bgr, key, pixels[t, camera])
    return pixels, [row["state"] for row in rows]


def load_checkpoint(folder, device="cpu"):
    for name in ("model.safetensors", "config.json", "normalization.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(
                f"Missing {folder / name}. Pass your local dp-XXXXXX directory. "
                "The repository contains only Diffusion Policy metadata."
            )
    config = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    if config.type != "diffusion" or list(config.image_features) != CAMS:
        raise ValueError("Expected an SO-101 Diffusion Policy with front and wrist cameras.")
    config.device, config.use_amp = device, False
    policy = DiffusionPolicy(config)
    load_model(policy, str(folder / "model.safetensors"), device="cpu")
    model = policy.eval().to(device).diffusion
    model.noise_scheduler = DDIMScheduler.from_config(
        model.noise_scheduler.config, timestep_spacing="trailing"
    )
    model.num_inference_steps = 10
    stats = json.loads((folder / "normalization.json").read_text(encoding="utf-8"))
    return model, stats


def scale(stats, key):
    lo = torch.tensor(stats[key]["min"])
    span = torch.tensor(stats[key]["max"]) - lo
    if not (span > 0).all():
        raise ValueError(f"Invalid normalization range for {key}.")
    return lo, span


def observation(pixels, states, stats, device="cpu"):
    if pixels.shape != (2, 2, H, W, 3) or pixels.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 images in [time, camera, height, width, channel] order.")
    states = torch.tensor(states, dtype=torch.float32)
    if states.shape != (2, 6) or not torch.isfinite(states).all():
        raise ValueError("Expected six finite joint positions at each of two time steps.")
    mean = torch.tensor(stats["rgb"]["mean"])
    std = torch.tensor(stats["rgb"]["std"])
    # Cached frames are camera-major. Give both input paths the same memory layout.
    rgb = torch.tensor(np.ascontiguousarray(pixels), dtype=torch.float32)
    images = (rgb / 255 - mean) / std
    lo, span = scale(stats, OBS_STATE)
    return {
        OBS_IMAGES: images.movedim(-1, -3).unsqueeze(0).to(device),
        OBS_STATE: ((states - lo) * 2 / span - 1).unsqueeze(0).to(device),
    }


def joint_targets(actions, stats):
    lo, span = scale(stats, ACTION)
    targets = (actions.cpu() + 1) / 2 * span + lo
    if targets.shape != (8, 6) or not torch.isfinite(targets).all():
        raise ValueError("Expected eight finite six-dimensional predictions.")
    return targets


@torch.inference_mode()
def predict(model, stats, pixels, states, seed=42):
    device = next(model.parameters()).device
    obs = observation(pixels, states, stats, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, model.config.horizon, 6), device=device, generator=generator)
    # LeRobot returns rows 2 through 9, corresponding to t through t+7.
    return joint_targets(model.generate_actions(obs, noise=noise)[0], stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path, help="Local dp-XXXXXX directory")
    cli.add_argument("--episode", type=int, help="Recorded episode, default 14")
    cli.add_argument("--frame", type=int, help="Frame in episode, default 350")
    cli.add_argument("--input", type=Path, help="Two observations in JSON instead of a recording")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, help="Also save joint names and targets to a JSON file")
    args = cli.parse_args()
    if args.input and (args.episode is not None or args.frame is not None):
        cli.error("Choose either --input or a recorded episode/frame.")
    if args.output and args.output.suffix.lower() != ".json":
        cli.error("--output must name a JSON file.")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(4)
    try:
        model, stats = load_checkpoint(args.checkpoint, args.device)
        if args.input:
            pixels, states = image_pair(args.input)
        else:
            episode = 14 if args.episode is None else args.episode
            frame = 350 if args.frame is None else args.frame
            pixels, states = recorded_pair(episode, frame)
        actions = predict(model, stats, pixels, states, args.seed)
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        cli.error(str(exc))
    print("Targets [8, 6]:", ", ".join(JOINTS))
    for i, row in enumerate(actions.tolist()):
        print(f"t+{i}", " ".join(f"{x:9.3f}" for x in row))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = {"joints": JOINTS, "actions": actions.tolist()}
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
