"""Behavior-clone fine-tuning of OpenPIE-0.6 on SO-101 insert data."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from openpie_insert_common import OpenPIEInsertDataset, build_model, freeze_vlm_train_expert, per_sample_loss, predict, save_json, save_trainable


def evaluate(model, data, limit: int | None, batch: int) -> dict:
    model.eval()
    rows_all = data.val if limit is None else data.val[:limit]
    errs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows_all), batch):
            rows = rows_all[start : start + batch].cuda()
            y = predict(model, data, rows, num_steps=10)
            idx, valid = data.targets(rows, 8)
            errs.append(((y[:, :8] - data.raw_action[idx]).abs() / data.action_std)[valid])
    e = torch.cat(errs).double()
    return {"start_frames": len(rows_all), "valid_values_8": int(e.numel()),
            "normalized_action_mae_8": e.mean().item(), "per_joint_mae": e.mean(0).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-limit", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("OpenPIE training requires CUDA")
    print("Loading OpenPIE-0.6 policy", flush=True)
    model = build_model(args.policy)
    trainable = freeze_vlm_train_expert(model)
    data = OpenPIEInsertDataset(args.data, args.cache, args.base)
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4, fused=True)
    warmup = max(1, args.steps // 20)
    order = torch.Generator().manual_seed(args.seed)
    n = len(data.train)
    rows_plan = torch.cat([data.train[torch.randperm(n, generator=order)] for _ in range(math.ceil(args.steps * args.batch / n))])
    rows_plan = rows_plan[: args.steps * args.batch].view(args.steps, args.batch).cuda()
    info = {"model": "OpenPIE-0.6", "task": data.text, "action_mapping": "SO101 six dims -> OpenPIE dims 0..5; dims 6..13 padded zero; loss on dims 0..5", "validation_episodes": list(range(4,50,5)), "steps": args.steps, "batch": args.batch, "eval_limit": args.eval_limit, "lr": args.lr, "trainable_parameters": sum(p.numel() for p in trainable), "total_parameters": sum(p.numel() for p in model.parameters()), "device": torch.cuda.get_device_name(), "precision": "bf16", "validation": [], "timings": [], "complete": False}
    save_json(args.out / "normalization.json", data.stats)
    save_json(args.out / "summary.json", info)
    best = float("inf")

    def report(step):
        nonlocal best
        row = {"step": step, **evaluate(model, data, args.eval_limit, min(args.batch, 4))}
        info["validation"].append(row)
        if row["normalized_action_mae_8"] < best or step == args.steps:
            best = row["normalized_action_mae_8"]
            save_trainable(model, args.out / "best_trainable.safetensors")
            info["best_step"] = step
        save_json(args.out / "summary.json", info)
        print("Validation", row, "best_step", info.get("best_step"), flush=True)
        model.train()

    # A short validation smoke is enough to ensure the checkpoint and adapter
    # are wired correctly before spending hours on the full fine-tune.
    report(0)
    model.train()
    segment=[]; clock=time.perf_counter(); start_time=clock
    for step, rows in enumerate(rows_plan, 1):
        lr = args.lr * min(1.0, step / warmup)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = per_sample_loss(model, data, rows).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        segment.append(float(value.detach()))
        if step in (1,10) or step % 50 == 0 or step % args.eval_every == 0 or step == args.steps:
            torch.cuda.synchronize(); elapsed=time.perf_counter()-clock
            timing={"step":step,"count":len(segment),"mean_loss":sum(segment)/len(segment),"lr":lr,"seconds":elapsed,"ms_per_step":1000*elapsed/len(segment)}
            info["timings"].append(timing); info["peak_memory_bytes"]=torch.cuda.max_memory_allocated(); save_json(args.out/"summary.json",info); print("Training",timing,flush=True); segment.clear(); clock=time.perf_counter()
            if step % args.eval_every == 0 or step == args.steps: report(step)
    save_trainable(model, args.out / "final_trainable.safetensors")
    info["complete"]=True; info["wall_seconds"]=time.perf_counter()-start_time; save_json(args.out/"summary.json",info)
    print("Completed OpenPIE-0.6", info.get("best_step"), best, flush=True)


if __name__ == "__main__":
    main()
