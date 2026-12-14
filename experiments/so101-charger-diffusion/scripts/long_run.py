"""Train the SO-101 diffusion model and compare saved checkpoints every 5,000 steps."""

import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from evaluate import evaluate
from train import BATCH, SEED, VAL, Replay, save, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(
        "Starting",
        torch.cuda.get_device_name(),
        torch.__version__,
        "batch",
        BATCH,
        "steps",
        args.steps,
        flush=True,
    )
    replay = Replay(args.cache)
    print("eligible train frames", len(replay.train), "validation frames", len(replay.val), flush=True)
    latest = folder / "latest.pt"
    history = folder / "summary.json"
    config = dict(steps=args.steps, seed=SEED, batch_size=BATCH, validation_episodes=VAL)
    state = None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume needs the same step budget, seed, batch size and holdout")
    records = []
    for path in sorted(folder.glob("dp-*/validation.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))

    def score(model, step):
        model.eval()
        start = time.perf_counter()
        base = model.diffusion.noise_scheduler
        result = {"step": step, "start_frames": len(replay.val)}
        with torch.random.fork_rng(devices=[0]):
            for name, count in [("DDIM", 10), ("DDPM", 100)]:
                model.diffusion.noise_scheduler = (
                    DDIMScheduler.from_config(base.config, timestep_spacing="trailing")
                    if name == "DDIM"
                    else base
                )
                model.diffusion.num_inference_steps = count
                key = name + str(count)
                row = evaluate(replay, None, model, True, f"DP-{step}-{key}")
                assert row["valid_values_8"] == 55074
                result[key] = row
        model.train()
        result["wall_seconds"] = time.perf_counter() - start
        out = folder / f"dp-{step:06d}"
        save(out / "validation.tmp", result)
        (out / "validation.tmp").replace(out / "validation.json")
        records.append(result)
        best = {
            k: min(records, key=lambda r: r[k]["normalized_action_mae_8"])["step"]
            for k in ("DDIM10", "DDPM100")
        }
        save(
            folder / "summary.tmp",
            dict(config=config, best_steps=best, results=records, complete=step == args.steps),
        )
        (folder / "summary.tmp").replace(history)
        print("Validation complete", step, "best steps", best, flush=True)

    def checkpoint(data, model, optimizer, report):
        step = report["steps"]
        print("Saving checkpoint", step, flush=True)
        out = folder / f"dp-{step:06d}"
        model.save_pretrained(out)
        save(
            out / "normalization.json",
            {
                **{k: {s: x.tolist() for s, x in d.items()} for k, d in data.stats.items()},
                "rgb": dict(mean=data.mean.tolist(), std=data.std.tolist()),
            },
        )
        torch.save(
            dict(
                step=step,
                config=config,
                optimizer=optimizer.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                timings=report["timings"],
            ),
            folder / "latest.tmp",
        )
        (folder / "latest.tmp").replace(latest)
        print("Checkpoint ready", step, flush=True)
        score(model, step)

    if state and not any(x["step"] == state["step"] for x in records):
        from train import policy, load_model

        restored = policy(True)
        load_model(restored, str(folder / f"dp-{state['step']:06d}" / "model.safetensors"))
        score(restored.cuda(), state["step"])
        del restored
        torch.cuda.empty_cache()
    train(replay, folder, True, args.steps, checkpoint=checkpoint, resume_state=state)
    print("Completed", args.steps, flush=True)


if __name__ == "__main__":
    main()
