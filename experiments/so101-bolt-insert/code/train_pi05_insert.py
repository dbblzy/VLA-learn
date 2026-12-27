"""Fine-tune the local Pi0.5 action expert on SO-101 bolt insertion."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from pi05_insert_common import InsertDataset, build_policy, loss, predict, save_expert, save_json


def evaluate(policy, data: InsertDataset, batch: int, seed: int, limit: int | None = None) -> dict:
    policy.eval()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    val_rows = data.val if limit is None else data.val[:limit]
    noise = torch.randn(len(val_rows), 50, 32, device="cuda", generator=generator)
    errors = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(val_rows), batch):
            rows = val_rows[start : start + batch].cuda()
            y = predict(policy, data, rows, noise[start : start + len(rows)])
            idx, valid = data.targets(rows, 8)
            errors.append(((y[:, :8] - data.raw[idx]).abs() / data.std)[valid])
    errors = torch.cat(errors).double()
    if not torch.isfinite(errors).all():
        raise ValueError("Validation produced non-finite predictions")
    return {
        "start_frames": len(val_rows),
        "valid_values_8": int(errors.numel()),
        "normalized_action_mae_8": errors.mean().item(),
        "per_joint_mae": errors.mean(0).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval-limit", type=int, default=None, help="Evaluate at most this many validation starts; omit for all")
    args = ap.parse_args()
    if args.steps < 1 or args.batch < 1 or args.eval_every < 1:
        ap.error("steps, batch and eval-every must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    start_time = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Pi0.5 training requires CUDA")
    print("Loading Pi0.5 base on", torch.cuda.get_device_name(), flush=True)
    policy = build_policy(args.base)
    data = InsertDataset(args.data, args.cache, args.base, policy)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    peak_lr = args.lr if args.lr is not None else policy.config.optimizer_lr
    final_lr = min(peak_lr, policy.config.scheduler_decay_lr)
    warmup = max(1, args.steps // 30)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=peak_lr,
        betas=tuple(policy.config.optimizer_betas),
        eps=policy.config.optimizer_eps,
        weight_decay=policy.config.optimizer_weight_decay,
        fused=True,
    )
    info = {
        "model": "pi0.5",
        "task": data.text,
        "validation_episodes": list(range(4, 50, 5)),
        "train_frames": len(data.train),
        "validation_start_frames": len(data.val),
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "peak_lr": peak_lr,
        "final_lr": final_lr,
        "warmup": warmup,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "total_parameters": sum(p.numel() for p in policy.parameters()),
        "device": torch.cuda.get_device_name(),
        "precision": "bf16 autocast",
        "validation": [],
        "timings": [],
        "complete": False,
    }
    save_json(args.out / "normalization.json", data.stats)
    save_json(args.out / "summary.json", info)

    order = torch.Generator().manual_seed(args.seed)
    n = len(data.train)
    indices = torch.cat(
        [data.train[torch.randperm(n, generator=order)] for _ in range(math.ceil(args.steps * args.batch / n))]
    )[: args.steps * args.batch].view(args.steps, args.batch).cuda()

    best = float("inf")
    def report(step: int):
        nonlocal best
        row = {"step": step, **evaluate(policy, data, args.batch, args.seed, args.eval_limit)}
        info["validation"].append(row)
        if step == args.steps or row["normalized_action_mae_8"] < best:
            best = row["normalized_action_mae_8"]
            save_expert(policy, args.out / "best.safetensors")
            info["best_step"] = step
        save_json(args.out / "summary.json", info)
        print("Validation", row, "best_step", info.get("best_step"), flush=True)
        policy.train()

    report(0)
    policy.train()
    segment = []
    torch.cuda.synchronize()
    clock = time.perf_counter()
    for step, rows in enumerate(indices, 1):
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        lr = final_lr + (peak_lr - final_lr) * (1 + math.cos(math.pi * progress)) / 2
        optimizer.param_groups[0]["lr"] = lr * min(1.0, step / warmup)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = loss(policy, data, rows)
        value.backward()
        torch.nn.utils.clip_grad_norm_(trainable, policy.config.optimizer_grad_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        segment.append(float(value.detach()))
        should_log = step in (1, 10) or step % 50 == 0 or step % args.eval_every == 0 or step == args.steps
        if should_log:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - clock
            row = {"step": step, "count": len(segment), "mean_loss": sum(segment) / len(segment),
                   "lr": optimizer.param_groups[0]["lr"], "seconds": elapsed,
                   "ms_per_step": 1000 * elapsed / len(segment)}
            info["timings"].append(row)
            info["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
            save_json(args.out / "summary.json", info)
            print("Training", row, flush=True)
            segment.clear()
            if step % args.eval_every == 0 or step == args.steps:
                report(step)
            clock = time.perf_counter()
    save_expert(policy, args.out / "final.safetensors")
    info["complete"] = True
    info["wall_seconds"] = time.perf_counter() - start_time
    save_json(args.out / "summary.json", info)
    print("Completed Pi0.5", info.get("best_step"), best, flush=True)


if __name__ == "__main__":
    main()


