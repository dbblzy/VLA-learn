"""Fine-tune a local SmolVLA or pi0.5 expert on the SO-101 charger demonstrations."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path
import torch
from common import SHA, VAL, Dataset, build, load_expert, loss, predict, save_expert, save_json
from lora import attach_lora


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
    cli.add_argument("--lora-rank", type=int, help="Train only low-rank adapters on a fresh base")
    cli.add_argument("--save-checkpoints", action="store_true", help="Keep every evaluated step and AdamW state")
    cli.add_argument("--resume", action="store_true", help="Recover the last evaluation of an interrupted run")
    cli.add_argument("--lora-alpha", type=float, help="Defaults to twice the rank")
    cli.add_argument("--lr", type=float, help="Override peak learning rate")
    args = cli.parse_args()
    if min(args.steps, args.batch, args.eval_every) < 1:
        cli.error("Steps, batch size and validation interval must be positive.")
    if args.lora_alpha is not None and args.lora_rank is None:
        cli.error("--lora-alpha requires --lora-rank")
    if args.lora_rank is not None and args.lora_rank < 1:
        cli.error("--lora-rank must be positive")
    if args.lr is not None and not (math.isfinite(args.lr) and args.lr > 0):
        cli.error("--lr must be positive and finite")
    if args.resume and not (args.save_checkpoints and (args.out / "summary.json").is_file()):
        cli.error("--resume needs --save-checkpoints and an existing run")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    print("Loading verified base", args.model, torch.cuda.get_device_name(), flush=True)
    policy = build(args.model, args.base)
    data = Dataset(args.data, args.cache, args.base, policy, gpu_cache=not args.cpu_cache)
    lora = None
    start_step = 0
    if args.lora_rank is not None:
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_rank
        lora = attach_lora(policy, args.lora_rank, alpha)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    cfg = policy.config
    peak_lr = args.lr if args.lr is not None else cfg.optimizer_lr
    final_lr = min(peak_lr, cfg.scheduler_decay_lr)
    opt = torch.optim.AdamW(
        trainable,
        lr=peak_lr,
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
        lr=peak_lr,
        warmup=warmup,
        final_lr=final_lr,
        lora=lora,
        save_checkpoints=args.save_checkpoints,
        trainable=sum(p.numel() for p in trainable),
        total=sum(p.numel() for p in policy.parameters()),
        device=torch.cuda.get_device_name(),
        precision="bf16 autocast",
        complete=False,
        timings=[],
        validation=[],
    )
    print("Ready", info, flush=True)
    history = args.out / "summary.json"
    folder = args.out / "checkpoints"
    if args.save_checkpoints:
        folder.mkdir(exist_ok=args.resume)
    best = math.inf
    if args.resume:
        prior = json.loads(history.read_text(encoding="utf-8"))
        stats = json.loads((args.out / "normalization.json").read_text(encoding="utf-8"))
        changed = [k for k in info if k not in ("validation", "timings") and info[k] != prior.get(k)]
        if changed or stats != data.stats or not prior.get("best_step"):
            cli.error(f"Expected an interrupted run with matching configuration and a saved step: {changed}")
        info = prior
        start_step = info["validation"][-1]["step"]
        weights = folder / f"step-{start_step:06d}.safetensors"
        load_expert(policy, weights)
        state = torch.load(weights.with_suffix(".pt"), map_location="cpu", weights_only=True)
        if state["step"] != start_step:
            raise ValueError("Checkpoint and summary disagree")
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        info["timings"] = [r for r in info["timings"] if r["step"] <= start_step]
        best = min(r["normalized_action_mae_8"] for r in info["validation"] if r["step"] > 0)
        info.setdefault("resumed_at", []).append(start_step)
        policy.train()
    else:
        save_json(args.out / "normalization.json", data.stats)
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

    def report(step):
        nonlocal best
        row = dict(step=step, **evaluate(policy, data, args.batch, args.seed))
        if step > 0 and args.save_checkpoints:
            weights = folder / f"step-{step:06d}.safetensors"
            save_expert(policy, weights)
            state = dict(step=step, optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state())
            tmp = weights.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            tmp.replace(weights.with_suffix(".pt"))
        if step > 0 and row["normalized_action_mae_8"] < best:
            best = row["normalized_action_mae_8"]
            if args.save_checkpoints:
                tmp = args.out / "best.tmp"
                shutil.copyfile(weights, tmp)
                tmp.replace(args.out / "best.safetensors")
            else:
                save_expert(policy, args.out / "best.safetensors")
            info["best_step"] = step
        info["validation"].append(row)
        save_json(history, info)
        print("Validation", row, "best fine-tuned step", info.get("best_step"), flush=True)
        policy.train()

    if start_step == 0:
        report(0)
    segment = []
    torch.cuda.synchronize()
    clock = time.perf_counter()
    for step, rows in enumerate(indices[start_step:], start_step + 1):
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        lr = final_lr + (peak_lr - final_lr) * (1 + math.cos(math.pi * progress)) / 2
        opt.param_groups[0]["lr"] = lr * min(1.0, step / warmup)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = loss(policy, data, rows)
        value.backward()
        if step == 1 and lora:
            missing = [k for k, p in policy.named_parameters() if p.requires_grad and p.grad is None]
            if missing or not any(torch.count_nonzero(p.grad) for p in trainable):
                raise RuntimeError(f"Missing LoRA gradients or all zero: {missing}")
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
