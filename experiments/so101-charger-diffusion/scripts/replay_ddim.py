"""Replay one recorded observation on CPU and inspect the ten DDIM updates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import DDIMScheduler
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from safetensors.torch import load_model

from prepare import DATA


def action_scale(stats):
    lo, hi = torch.tensor(stats["min"]), torch.tensor(stats["max"])
    return lo, hi - lo


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, help="Prepared directory containing rgb.npy")
    cli.add_argument("checkpoint", type=Path, help="Directory with the model, config and normalization")
    cli.add_argument("--episode", type=int, default=14)
    cli.add_argument("--frame", type=int, default=350)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    torch.set_num_threads(4)
    steps = 10
    table = pq.read_table(
        next((DATA / "data").rglob("*.parquet")),
        columns=["episode_index", "frame_index", OBS_STATE, ACTION],
    )
    episodes = table["episode_index"].to_numpy()
    indices = np.flatnonzero(
        (episodes == args.episode) & (table["frame_index"].to_numpy() == args.frame)
    )
    if len(indices) != 1:
        cli.error("Episode and frame must identify a single observation.")
    i = indices.item()
    if (
        i == 0
        or i + 7 >= len(table)
        or episodes[i - 1] != args.episode
        or episodes[i + 7] != args.episode
    ):
        cli.error("Choose a frame with a previous observation and eight valid actions in the episode.")

    # Only the previous and current observation are passed to the policy.
    stats = json.loads((args.checkpoint / "normalization.json").read_text(encoding="utf-8"))
    rgb = np.load(args.cache / "rgb.npy", mmap_mode="r")
    pixels = torch.tensor(rgb[:, i - 1 : i + 1], dtype=torch.float32).transpose(0, 1)
    mean = torch.tensor(stats["rgb"]["mean"])
    std = torch.tensor(stats["rgb"]["std"])
    images = ((pixels / 255 - mean) / std).movedim(-1, -3).unsqueeze(0)
    state = torch.tensor(table[OBS_STATE].slice(i - 1, 2).to_pylist())
    minimum, span = action_scale(stats[OBS_STATE])
    obs = {OBS_IMAGES: images, OBS_STATE: ((state - minimum) * 2 / span - 1).unsqueeze(0)}
    config = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
    config.device = "cpu"
    config.use_amp = False
    policy = DiffusionPolicy(config)
    load_model(policy, str(args.checkpoint / "model.safetensors"), device="cpu")
    model = policy.eval().diffusion
    cond = model._prepare_global_conditioning(obs)
    scheduler = DDIMScheduler.from_config(model.noise_scheduler.config, timestep_spacing="trailing")
    scheduler.set_timesteps(steps)
    noise = torch.randn((1, 16, 6), generator=torch.Generator().manual_seed(args.seed))
    sample = noise
    print(
        "Input:",
        list(images.shape),
        "state:",
        list(obs[OBS_STATE].shape),
        "condition:",
        list(cond.shape),
    )
    print("Step  0 | first target row (noise) ", sample[0, 1].numpy().round(3))
    for iteration, t in enumerate(scheduler.timesteps, 1):
        predicted_noise = model.unet(sample, t[None], global_cond=cond)
        sample = scheduler.step(predicted_noise, t, sample).prev_sample
        print(f"Step {iteration:2d} | noise level {int(t):2d}          ", sample[0, 1].numpy().round(3))

    # Convert the selected rows to the original joint scales before comparing with the recording.
    minimum, span = action_scale(stats[ACTION])
    output = (sample[0, 1:9] + 1) / 2 * span + minimum
    demo = torch.tensor(table[ACTION].slice(i, 8).to_pylist())
    print("Gripper state: ", round(state[1, 5].item(), 2))
    print("Gripper demo:  ", demo[:, 5].numpy().round(2))
    print("Gripper model: ", output[:, 5].numpy().round(2))


if __name__ == "__main__":
    main()
