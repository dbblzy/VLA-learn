"""Offline/bootstrap RECAP-style fine-tuning for OpenPIE-0.6.

The insert dataset contains successful demonstrations only, not online failures,
rewards, or human takeovers. Therefore this is explicitly an offline/bootstrap
variant: a small value model learns remaining-time labels from the demonstrations
and its predicted one-step progress reweights the OpenPIE policy loss. It is not
claimed to reproduce the full online RECAP algorithm.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openpie_insert_common import (
    OpenPIEInsertDataset,
    build_model,
    freeze_vlm_train_expert,
    load_trainable,
    per_sample_loss,
    predict,
    save_json,
    save_trainable,
)


class BootstrapValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(7, 256), torch.nn.GELU(),
            torch.nn.Linear(256, 256), torch.nn.GELU(),
            torch.nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def evaluate_policy(model, data, limit: int | None, batch: int) -> dict:
    model.eval()
    rows_all = data.val if limit is None else data.val[:limit]
    errors = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows_all), batch):
            rows = rows_all[start : start + batch].cuda()
            y = predict(model, data, rows, num_steps=10)
            idx, valid = data.targets(rows, 8)
            errors.append(((y[:, :8] - data.raw_action[idx]).abs() / data.action_std)[valid])
    e = torch.cat(errors).double()
    return {"start_frames": len(rows_all), "valid_values_8": int(e.numel()),
            "normalized_action_mae_8": e.mean().item(), "per_joint_mae": e.mean(0).tolist()}


def train_value(value, data, steps: int, batch: int, lr: float, seed: int):
    value.train()
    opt = torch.optim.AdamW(value.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    n = len(data.train)
    max_len = float(data.episode_length.max().item())
    plan = torch.cat([data.train[torch.randperm(n, generator=gen)] for _ in range(math.ceil(steps * batch / n))])
    plan = plan[:steps * batch].view(steps, batch).cuda()
    history=[]
    for step, rows in enumerate(plan, 1):
        target = (data.episode_length[rows] - 1.0 - data.frame_t[rows]) / max_len
        pred = value(data.value_features(rows))
        loss = torch.nn.functional.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0); opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            history.append({"step": step, "loss": float(loss.detach())})
            print("Value", history[-1], flush=True)
    value.eval()
    with torch.no_grad():
        rows = data.val.cuda()
        pred = value(data.value_features(rows)) * max_len
        target = data.episode_length[rows] - 1.0 - data.frame_t[rows]
        rmse = torch.sqrt(torch.mean((pred - target) ** 2)).item()
    return history, max_len, rmse


@torch.no_grad()
def progress_stats(value, data, rows: torch.Tensor):
    current = value(data.value_features(rows))
    next_rows = torch.minimum(rows + 1, data.last[rows])
    nxt = value(data.value_features(next_rows))
    return current - nxt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--policy-adapter", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--value-steps", type=int, default=1000)
    ap.add_argument("--value-batch", type=int, default=256)
    ap.add_argument("--policy-steps", type=int, default=1500)
    ap.add_argument("--policy-batch", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-limit", type=int, default=128)
    ap.add_argument("--value-lr", type=float, default=1e-3)
    ap.add_argument("--policy-lr", type=float, default=5e-6)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("RECAP-style training requires CUDA")
    torch.manual_seed(args.seed)
    data = OpenPIEInsertDataset(args.data, args.cache, args.base)

    value = BootstrapValue().cuda().float()
    value_history, max_len, value_rmse = train_value(value, data, args.value_steps, args.value_batch, args.value_lr, args.seed)
    save_file({k: v.detach().cpu().contiguous() for k,v in value.state_dict().items()}, str(args.out / "value.safetensors"))
    save_json(args.out / "value_summary.json", {"kind":"offline_bootstrap_remaining_time_value", "input":"normalized six-joint state + episode progress", "value_steps":args.value_steps, "value_rmse_frames":value_rmse, "max_episode_length":max_len, "history":value_history})
    print("Value validation RMSE frames", value_rmse, flush=True)

    # Baseline one-step progress over training starts.
    with torch.no_grad():
        progress=[]
        for start in range(0, len(data.train), args.value_batch):
            progress.append(progress_stats(value, data, data.train[start:start+args.value_batch].cuda()))
        progress=torch.cat(progress)
        baseline=float(progress.median()); spread=float(progress.std().clamp_min(1e-5))
    print("Progress baseline/std", baseline, spread, flush=True)

    print("Loading OpenPIE-0.6 base for RECAP-style policy phase", flush=True)
    model=build_model(args.policy)
    trainable=freeze_vlm_train_expert(model)
    load_trainable(model, args.policy_adapter)
    opt=torch.optim.AdamW(trainable, lr=args.policy_lr, betas=(0.9,0.95), weight_decay=1e-4, fused=True)
    gen=torch.Generator().manual_seed(args.seed+1); n=len(data.train)
    plan=torch.cat([data.train[torch.randperm(n,generator=gen)] for _ in range(math.ceil(args.policy_steps*args.policy_batch/n))])
    plan=plan[:args.policy_steps*args.policy_batch].view(args.policy_steps,args.policy_batch).cuda()
    info={"model":"OpenPIE-0.6+RECAP", "kind":"offline_bootstrap_recap_style", "task":data.text, "why_not_online_recap":"dataset has successful demonstrations only; no rollout success/failure/reward labels", "value_model":"small MLP predicts remaining frames from normalized state and progress", "advantage_proxy":"predicted one-step decrease in remaining-time value minus training median", "validation_episodes":list(range(4,50,5)), "value_rmse_frames":value_rmse, "progress_baseline":baseline, "progress_std":spread, "policy_steps":args.policy_steps, "policy_batch":args.policy_batch, "validation":[], "timings":[], "complete":False}
    save_json(args.out/"summary.json",info)
    best=float("inf"); segment=[]; clock=time.perf_counter(); start_time=clock
    def report(step):
        nonlocal best
        row={"step":step,**evaluate_policy(model,data,args.eval_limit,min(args.policy_batch,4))}; info["validation"].append(row)
        if row["normalized_action_mae_8"]<best or step==args.policy_steps:
            best=row["normalized_action_mae_8"]; save_trainable(model,args.out/"best_trainable.safetensors"); info["best_step"]=step
        save_json(args.out/"summary.json",info); print("Validation",row,"best_step",info.get("best_step"),flush=True); model.train()
    report(0); model.train()
    for step, rows in enumerate(plan,1):
        progress=progress_stats(value,data,rows).detach()
        advantage=(progress-baseline)/spread
        weights=torch.exp(0.5*advantage.clamp(-2,2)); weights=weights/weights.mean().clamp_min(1e-6)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            sample_losses=per_sample_loss(model,data,rows)
            loss=(sample_losses*weights).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True); opt.step(); segment.append(float(loss.detach()))
        if step in (1,10) or step%50==0 or step%args.eval_every==0 or step==args.policy_steps:
            torch.cuda.synchronize(); elapsed=time.perf_counter()-clock; timing={"step":step,"count":len(segment),"mean_loss":sum(segment)/len(segment),"mean_advantage":float(advantage.mean()),"mean_weight":float(weights.mean()),"seconds":elapsed,"ms_per_step":1000*elapsed/len(segment)}; info["timings"].append(timing); info["peak_memory_bytes"]=torch.cuda.max_memory_allocated(); save_json(args.out/"summary.json",info); print("RECAP training",timing,flush=True); segment.clear(); clock=time.perf_counter()
            if step%args.eval_every==0 or step==args.policy_steps: report(step)
    save_trainable(model,args.out/"final_trainable.safetensors"); info["complete"]=True; info["wall_seconds"]=time.perf_counter()-start_time; save_json(args.out/"summary.json",info); print("Completed OpenPIE-0.6+offline/bootstrap-RECAP",info.get("best_step"),best,flush=True)

if __name__ == "__main__":
    main()

