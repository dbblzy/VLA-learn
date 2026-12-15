"""Replay one SO-101 observation with a local expert. Never sends robot commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import SHA, Dataset, build, load_expert, load_merged, predict, save_json, tokens
from lora import restore_layout


def trace_flow(model, sample, data):
    """Follow [batch 0, action 0, gripper] through the solver without modifying it."""
    shapes, inputs, velocities = {}, [], []

    def on_input(module, args, output):
        shapes["noisy_actions"] = list(args[0].shape)
        shapes["action_embeddings"] = list(output.shape)
        inputs.append(args[0][0, 0, 5].float().clone())

    def on_output(module, args, output):
        shapes["expert_features"] = list(args[0].shape)
        shapes["velocity"] = list(output.shape)
        velocities.append(output[0, 0, 5].float().clone())

    before = model.action_in_proj.register_forward_hook(on_input)
    after = model.action_out_proj.register_forward_hook(on_output)
    try:
        actions = sample()
    finally:
        before.remove()
        after.remove()
    if not inputs or len(inputs) != len(velocities):
        raise ValueError("Missing flow steps. Check the policy implementation.")
    # Convert each input back to the original gripper scale. Velocities stay normalized.
    x = torch.stack(inputs) * data.scale[5] + data.shift[5]
    sequence = torch.cat([x, actions[0, 5:6]])
    return actions, dict(shapes=shapes, gripper=sequence.tolist(), velocity=torch.stack(velocities).tolist())


def replay(policy, data, base, row, seed, alternate=None, trace=False):
    device = data.state.device
    rows = torch.tensor([row], device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(1, 50, 32, device=device, generator=generator)

    def sample():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y = predict(policy, data, rows, noise.clone())[0]
        if not torch.isfinite(y).all():
            raise ValueError("Non-finite action prediction")
        return y

    if trace:
        y, flow = trace_flow(policy.model, sample, data)
    else:
        y = sample()
    result = dict(
        task=data.text,
        token_ids=data.ids[row][data.mask[row]].tolist(),
        shape=[1, *y.shape],
        actions=y.tolist(),
    )
    if trace:
        result["flow"] = flow
    if alternate:
        # Hold images, state and noise fixed. Change only the prompt for this one observation.
        ids, mask = tokens(policy, base, alternate, data.state[rows].cpu().numpy())
        old_ids, old_mask = data.ids[row].clone(), data.mask[row].clone()
        try:
            data.ids[row].copy_(ids[0])
            data.mask[row].copy_(mask[0])
            other = sample()
        finally:
            data.ids[row].copy_(old_ids)
            data.mask[row].copy_(old_mask)
        result["alternate"] = dict(
            task=alternate,
            token_ids=ids[mask].tolist(),
            actions=other.tolist(),
            normalized_change_8=((other[:8] - y[:8]).abs() / data.std).mean().item(),
        )
    # Demonstrations are read for scoring only after all predictions are finished.
    idx, valid = data.targets(rows, 8)
    demo = data.raw[idx[valid]]
    result["demo_first_8"] = demo.tolist()
    result["normalized_action_mae_8"] = ((y[: len(demo)] - demo).abs() / data.std).mean().item()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Training directory with the expert or LoRA parameters")
    source.add_argument("--merged", type=Path, help="Standalone directory produced by merge.py")
    cli.add_argument("--data", type=Path, default=Path("../so101-charger-act/dataset"))
    cli.add_argument("--cache", type=Path, default=Path("runs/cache"))
    cli.add_argument("--base", type=Path, default=Path("base"))
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--episode", type=int, default=14)
    cli.add_argument("--frame", type=int, default=350)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--step", type=int, help="Load a specific saved step instead of the best one")
    cli.add_argument(
        "--trace", action="store_true", help="Follow the first gripper target through the flow steps"
    )
    cli.add_argument("--compare-text", help="Replay again with this instruction and identical noise")
    cli.add_argument(
        "--validate", action="store_true", help="Also repeat the full holdout evaluation on CUDA"
    )
    cli.add_argument("--output", type=Path, help="Save all 50 predicted actions as JSON")
    args = cli.parse_args()
    if args.validate and args.device != "cuda":
        cli.error("--validate uses the original CUDA noise and BF16 settings")
    if args.output and (args.output.exists() or args.output.suffix != ".json"):
        cli.error("Choose a new .json file for --output")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.merged is not None:
        if args.step is not None:
            cli.error("--step requires --run, a merged export contains just one checkpoint")
        args.base = args.merged
        policy, stats, meta = load_merged(args.merged, args.device)
        name, step = meta["model"], meta["best_step"]
    else:
        meta = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
        stats = json.loads((args.run / "normalization.json").read_text(encoding="utf-8"))
        name = meta["model"]
        if meta["base_sha256"] != SHA[name] or "best_step" not in meta:
            cli.error("Check base revision and wait for the first fine-tuned checkpoint")
        policy = build(name, args.base, args.device)
        restore_layout(policy, meta)
        step = args.step if args.step is not None else meta["best_step"]
        weights = args.run / "best.safetensors"
        if args.step is not None:
            weights = args.run / "checkpoints" / f"step-{step:06d}.safetensors"
            if step <= 0 or not weights.is_file() or step not in {v["step"] for v in meta["validation"]}:
                cli.error(f"No saved checkpoint for step {step}")
        load_expert(policy, weights)
    policy.eval()
    data = Dataset(args.data, args.cache, args.base, policy, device=args.device, gpu_cache=False, stats=stats)
    rows = np.flatnonzero((data.ep == args.episode) & (data.frame == args.frame))
    if len(rows) != 1:
        cli.error("Invalid episode or frame index (both start at zero)")
    result = dict(model=name, step=step, episode=args.episode, frame=args.frame, seed=args.seed)
    result.update(replay(policy, data, args.base, int(rows[0]), args.seed, args.compare_text, args.trace))
    print(name, "step", result["step"], "shape", result["shape"], "task", result["task"])
    if args.trace:
        print("Shapes", result["flow"]["shapes"])
        print("Gripper, from noise to first target", np.round(result["flow"]["gripper"], 3))
    print("frame | predicted joint targets, gripper last | demonstration")
    for i, demo in enumerate(result["demo_first_8"]):
        print(args.frame + i, np.round(result["actions"][i], 3), np.round(demo, 3))
    print("Single-window normalized MAE:", result["normalized_action_mae_8"])
    if args.compare_text:
        print("Normalized change after rephrasing:", result["alternate"]["normalized_change_8"])
    if args.validate:
        from train import evaluate

        result["validation"] = evaluate(policy, data, meta["batch"], meta["seed"])
        print("Holdout:", result["validation"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, result)


if __name__ == "__main__":
    main()
