"""Replay one recorded observation on CPU and inspect the ten DDIM updates."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from infer import joint_targets, load_checkpoint, observation
from prepare import DATA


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
    try:
        model, stats = load_checkpoint(args.checkpoint)
        rgb = np.load(args.cache / "rgb.npy", mmap_mode="r")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    pixels = rgb[:, i - 1 : i + 1].swapaxes(0, 1)
    state = table[OBS_STATE].slice(i - 1, 2).to_pylist()
    obs = observation(pixels, state, stats)
    cond = model._prepare_global_conditioning(obs)
    scheduler = model.noise_scheduler
    scheduler.set_timesteps(model.num_inference_steps)
    sample = torch.randn(
        (1, model.config.horizon, 6), generator=torch.Generator().manual_seed(args.seed)
    )
    print(
        "Input:",
        list(obs[OBS_IMAGES].shape),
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
    output = joint_targets(sample[0, 1:9], stats)
    demo = torch.tensor(table[ACTION].slice(i, 8).to_pylist())
    print("Gripper state: ", round(state[1][5], 2))
    print("Gripper demo:  ", demo[:, 5].numpy().round(2))
    print("Gripper model: ", output[:, 5].numpy().round(2))


if __name__ == "__main__":
    main()
