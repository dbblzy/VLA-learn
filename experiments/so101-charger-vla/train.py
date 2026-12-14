"""Fine-tune a local SmolVLA or pi0.5 expert on the SO-101 charger demonstrations."""

import argparse
import math
import time
from pathlib import Path
import torch
from common import SHA, VAL, Dataset, build, loss, predict, save_expert, save_json


@torch.no_grad()
def evaluate(policy, data, batch, seed):
    policy.eval()
    t = time.perf_counter()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn(len(data.val), 50, 32, device="cuda", generator=generator)
    errors = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(data.val), batch):
            rows = data.val[i : i + batch].cuda()
            y = predict(policy, data, rows, noise[i : i + len(rows)])
            idx, valid = data.targets(rows, 8)
            e = (y[:, :8] - data.raw[idx]).abs() / data.std
            errors.append(e[valid])
    errors = torch.cat(errors).double()
    if errors.numel() != 55074 or not torch.isfinite(errors).all():
        raise ValueError(f"Invalid predictions, error shape {errors.shape}")
    return dict(
        start_frames=len(data.val),
        valid_values_8=errors.numel(),
        normalized_action_mae_8=errors.mean().item(),
        per_joint_mae=errors.mean(0).tolist(),
        seconds=time.perf_counter() - t,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=tuple(SHA))
    cli.add_argument("--base", type=Path, default=Path("base"))
    cli.add_argument("--data", type=Path, default=Path("../so101-charger-act/dataset"))
    cli.add_argument("--cache", type=Path, default=Path("runs/cache"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--eval-every", type=int, default=500)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--cpu-cache", action="store_true")
    args = cli.parse_args()
    if min(args.steps, args.batch, args.eval_every) < 1:
        cli.error("Steps, batch size and validation interval must be positive.")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    print("Loading verified base", args.model, torch.cuda.get_device_name(), flush=True)
    policy = build(args.model, args.base)
    data = Dataset(args.data, args.cache, args.base, policy, gpu_cache=not args.cpu_cache)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    cfg = policy.config
    opt = torch.optim.AdamW(
        trainable,
        lr=cfg.optimizer_lr,
        betas=tuple(cfg.optimizer_betas),
        eps=cfg.optimizer_eps,
        weight_decay=cfg.optimizer_weight_decay,
        fused=True,
    )
    warmup = max(1, args.steps // 30)
    info = dict(
        model=args.model,
        base_sha256=SHA[args.model],
        steps=args.steps,
        batch=args.batch,
        seed=args.seed,
        eval_every=args.eval_every,
        validation_episodes=VAL,
        train_frames=len(data.train),
        task=data.text,
        lr=cfg.optimizer_lr,
        warmup=warmup,
        final_lr=cfg.scheduler_decay_lr,
        trainable=sum(p.numel() for p in trainable),
        total=sum(p.numel() for p in policy.parameters()),
        device=torch.cuda.get_device_name(),
        precision="bf16 autocast",
        complete=False,
        timings=[],
        validation=[],
    )
    print("Ready", info, flush=True)
    save_json(args.out / "normalization.json", data.stats)
    history = args.out / "summary.json"
    save_json(history, info)
    order = torch.Generator().manual_seed(args.seed)
    n = len(data.train)
    indices = torch.cat(
        [
            data.train[torch.randperm(n, generator=order)]
            for _ in range(math.ceil(args.steps * args.batch / n))
        ]
    )
    indices = indices[: args.steps * args.batch].view(args.steps, args.batch).cuda()
    best = math.inf

    def report(step):
        nonlocal best
        row = dict(step=step, **evaluate(policy, data, args.batch, args.seed))
        if step > 0 and row["normalized_action_mae_8"] < best:
            best = row["normalized_action_mae_8"]
            save_expert(policy, args.out / "best.safetensors")
            info["best_step"] = step
        info["validation"].append(row)
        save_json(history, info)
        print("Validation", row, "best fine-tuned step", info.get("best_step"), flush=True)
        policy.train()

    report(0)
    segment = []
    torch.cuda.synchronize()
    clock = time.perf_counter()
    for step, rows in enumerate(indices, 1):
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        lr = (
            cfg.scheduler_decay_lr
            + (cfg.optimizer_lr - cfg.scheduler_decay_lr) * (1 + math.cos(math.pi * progress)) / 2
        )
        opt.param_groups[0]["lr"] = lr * min(1.0, step / warmup)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = loss(policy, data, rows)
        value.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg.optimizer_grad_clip_norm, error_if_nonfinite=True)
        opt.step()
        segment.append(value.detach())
        valid_now = step % args.eval_every == 0 or step == args.steps
        if step in (1, 10) or step % 50 == 0 or valid_now:
            mean = torch.stack(segment).mean().item()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - clock
            if not math.isfinite(mean):
                raise FloatingPointError(step)
            row = dict(
                step=step,
                count=len(segment),
                mean_loss=mean,
                lr=opt.param_groups[0]["lr"],
                seconds=elapsed,
                ms_per_step=1000 * elapsed / len(segment),
            )
            info["timings"].append(row)
            info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            save_json(history, info)
            print("Training", row, flush=True)
            segment.clear()
            if valid_now:
                opt.zero_grad(set_to_none=True)
                report(step)
            clock = time.perf_counter()
    info.update(complete=True, wall_seconds=time.perf_counter() - start)
    save_json(history, info)
    print("Completed", args.model, "best step", info["best_step"], "MAE", best, flush=True)


if __name__ == "__main__":
    main()
