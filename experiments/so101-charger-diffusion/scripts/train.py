"""Time the two LeRobot policies on the same clips, and train a Diffusion Policy pilot."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_model
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from prepare import CAMS, DATA, H, N, ROOT, W

VAL = list(range(4, 50, 5))
BATCH = 8
SEED = 42
ACT_DIR = ROOT / "checkpoints/035000"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class Replay:
    def __init__(self, folder, on_gpu=True):
        table = pq.read_table(next((DATA / "data").rglob("*.parquet")))
        episode = table["episode_index"].to_numpy()
        start = np.searchsorted(episode, np.arange(50))
        stop = np.searchsorted(episode, np.arange(50), side="right")
        row = np.arange(N)
        assert np.array_equal(episode, np.repeat(np.arange(50), stop - start))
        assert np.array_equal(row - start[episode], table["frame_index"].to_numpy())
        assert np.array_equal(row, table["index"].to_numpy())
        train = ~np.isin(episode, VAL)
        self.train = torch.tensor(row[train & (row < stop[episode] - 7)], device="cuda")
        self.val = torch.tensor(row[~train & ((row - start[episode]) % 5 == 0)], device="cuda")
        assert len(self.val) == 1155 and not np.isin(episode[self.train.cpu().numpy()], VAL).any()
        self.start = torch.tensor(start[episode], device="cuda")
        self.last = torch.tensor(stop[episode] - 1, device="cuda")
        self.raw, self.stats = {}, {}
        for name in (ACTION, OBS_STATE):
            raw = torch.tensor(table[name].to_pylist(), dtype=torch.float32)
            part = raw[train]
            self.raw[name] = raw.cuda()
            self.stats[name] = {
                key: value.cuda()
                for key, value in dict(
                    mean=part.mean(0), std=part.std(0, correction=0), min=part.amin(0), max=part.amax(0)
                ).items()
            }
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
        self.delta = {True: torch.arange(-1, 15, device="cuda"), False: torch.arange(50, device="cuda")}
        self.obs_delta = torch.arange(-1, 1, device="cuda")
        frames = np.load(folder / "rgb.npy", mmap_mode="c")
        assert frames.shape == (2, N, H, W, 3) and frames.dtype == np.uint8
        self.rgb = torch.from_numpy(frames)
        if on_gpu:
            self.rgb = self.rgb.cuda()

    def norm(self, name, idx, dp):
        x, st = self.raw[name][idx], self.stats[name]
        if dp:
            return (x - st["min"]) * 2 / (st["max"] - st["min"]) - 1
        return (x - st["mean"]) / st["std"]

    def batch(self, rows, dp, targets=True):
        lo, hi = self.start[rows, None], self.last[rows, None]
        obs = torch.maximum(rows[:, None] + self.obs_delta, lo) if dp else rows
        pixels = self.rgb[:, obs if self.rgb.is_cuda else obs.cpu()].cuda()
        images = ((pixels.float() / 255 - self.mean) / self.std).movedim(-1, -3)
        batch = dict(zip(CAMS, images.unbind(0), strict=True))
        batch[OBS_STATE] = self.norm(OBS_STATE, obs, dp)
        if targets:
            ix = rows[:, None] + self.delta[dp]
            batch["action_is_pad"] = (ix < lo) | (ix > hi)
            batch[ACTION] = self.norm(ACTION, ix.clamp(min=lo, max=hi), dp)
        return batch


def policy(dp):
    features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (6,))}
    features.update({k: PolicyFeature(FeatureType.VISUAL, (3, H, W)) for k in CAMS})
    common = dict(
        input_features=features,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        device="cuda",
        use_amp=True,
        push_to_hub=False,
    )
    if dp:
        return DiffusionPolicy(DiffusionConfig(**common, crop_shape=None, do_mask_loss_for_padding=True))
    m = ACTPolicy(ACTConfig(**common, chunk_size=50, n_action_steps=50, pretrained_backbone_weights=None))
    load_model(m, str(ACT_DIR / "model.safetensors"))
    return m


def train(replay, folder, dp, steps, *, checkpoint=None, resume_state=None):
    torch.manual_seed(SEED)
    key = "diffusion" if dp else "act_speed_only"
    model = policy(dp).cuda().train()
    cfg = model.config
    if dp:
        opt = torch.optim.Adam(
            model.get_optim_params(),
            lr=cfg.optimizer_lr,
            betas=cfg.optimizer_betas,
            eps=cfg.optimizer_eps,
            weight_decay=cfg.optimizer_weight_decay,
            fused=True,
        )
    else:
        opt = torch.optim.AdamW(
            model.get_optim_params(), lr=1e-5, weight_decay=cfg.optimizer_weight_decay, fused=True
        )
    # Both policies see exactly the same sequence of starting frames for speed measurement.
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    indices = replay.train[torch.randint(len(replay.train), (steps, BATCH), device="cuda", generator=rng)]
    print(key, "parameters", sum(p.numel() for p in model.parameters()), "updates", steps, flush=True)
    times = []
    first = sync_time()
    torch.cuda.reset_peak_memory_stats()
    points = sorted({n for n in [20, 120, 220, *range(500, steps, 500), steps] if n <= steps})
    prev = 0
    if resume_state is not None:
        prev = resume_state["step"]
        times = resume_state["timings"]
        load_model(model, str(folder / f"dp-{prev:06d}" / "model.safetensors"))
        opt.load_state_dict(resume_state.pop("optimizer"))
        torch.set_rng_state(resume_state["cpu_rng"])
        torch.cuda.set_rng_state(resume_state["cuda_rng"])
        print("Resumed at", prev, flush=True)
    for end in points:
        if end <= prev:
            continue
        losses = []
        clock = sync_time()
        for i in range(prev, end):
            if dp:
                frac = max(0, (i - 500) / max(1, steps - 500))
                lr = cfg.optimizer_lr * min((i + 1) / 500, 1.0) * 0.5 * (1 + math.cos(math.pi * frac))
                opt.param_groups[0]["lr"] = lr
            b = replay.batch(indices[i], dp)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            losses.append(loss.detach())
        elapsed = sync_time() - clock
        values = torch.stack(losses).float()
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"{key} non-finite loss by step {end}")
        times.append(dict(start=prev + 1, end=end, seconds=elapsed, loss=values.mean().item()))
        print(
            f"{key} step={end} loss={values.mean().item():.5f} ms/step={1000 * elapsed / (end - prev):.2f} "
            f"total={sync_time() - first:.1f}s allocated_peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
            flush=True,
        )
        prev = end
        report = dict(
            steps=end,
            target_steps=steps,
            gpu=torch.cuda.get_device_name(0),
            seed=SEED,
            batch_size=BATCH,
            precision="bf16 autocast",
            input_hw=[H, W],
            validation_episodes=VAL,
            samples_in_train_pool=len(replay.train),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            parameters=sum(p.numel() for p in model.parameters()),
            timings=times,
        )
        save(folder / (key + ".json"), report)
        if checkpoint is not None and (end % 5000 == 0 or end == steps):
            opt.zero_grad(set_to_none=True)
            checkpoint(replay, model, opt, report)
    if dp and checkpoint is None:
        export = folder / f"dp-{steps:06d}"
        model.save_pretrained(export)
        save(
            export / "normalization.json",
            {
                **{k: {s: x.tolist() for s, x in d.items()} for k, d in replay.stats.items()},
                "rgb": dict(mean=replay.mean.tolist(), std=replay.std.tolist()),
            },
        )
        print("saved", export, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--skip-act", action="store_true")
    p.add_argument("--cpu-cache", action="store_true")
    args = p.parse_args()
    if (args.folder / f"dp-{args.steps:06d}").exists():
        raise FileExistsError("Choose a new output directory to keep the previous run.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    begin = sync_time()
    replay = Replay(args.folder, not args.cpu_cache)
    print(
        "data ready, seconds",
        round(sync_time() - begin, 2),
        "eligible train frames",
        len(replay.train),
        "validation",
        len(replay.val),
    )
    if not args.skip_act:
        train(replay, args.folder, False, 220)
        gc.collect()
        torch.cuda.empty_cache()
    train(replay, args.folder, True, args.steps)


if __name__ == "__main__":
    main()
