"""One-step and 8-step absolute error in the ACT training-set scale. No robot connection."""

import argparse
import gc
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler
from safetensors.torch import load_model, load_file
from prepare import DATA, CAMS
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from train import ACT_DIR, Replay, SEED, VAL, policy, save, sync_time


def original_images(indices):
    # Sequential decoding avoids random seeks across camera keyframes.
    cv2.setNumThreads(1)
    wanted = set(indices)
    frames = {}
    for key in CAMS:
        video = cv2.VideoCapture(str(next((DATA / "videos" / key).rglob("*.mp4"))))
        h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        rgb = np.empty((len(indices), h, w, 3), dtype="uint8")
        n = 0
        for i in range(indices[-1] + 1):
            if not video.grab():
                raise RuntimeError((key, i))
            if i in wanted:
                ok, pic = video.retrieve()
                assert ok and indices[n] == i
                cv2.cvtColor(pic, cv2.COLOR_BGR2RGB, dst=rgb[n])
                n += 1
        video.release()
        assert n == len(indices)
        frames[key] = torch.from_numpy(rgb)
    return frames


def inputs(replay, native, start, end, dp):
    rows = replay.val[start:end]
    if dp:
        batch = replay.batch(rows, True, targets=False)
        return {OBS_STATE: batch[OBS_STATE], OBS_IMAGES: torch.stack([batch[k] for k in CAMS], dim=2)}
    return {
        OBS_STATE: replay.norm(OBS_STATE, rows, False),
        **{
            k: ((native[k][start:end].cuda().float() / 255 - replay.mean) / replay.std).movedim(-1, -3)
            for k in CAMS
        },
    }


@torch.inference_mode()
def latency(fn, example, runs=15):
    for _ in range(3):
        fn(example)
    durations = []
    for _ in range(runs):
        t = sync_time()
        y = fn(example)
        durations.append((sync_time() - t) * 1000)
    return dict(
        shape=list(y.shape),
        runs=runs,
        median_ms=float(np.median(durations)),
        p90_ms=float(np.percentile(durations, 90)),
    )


@torch.inference_mode()
def evaluate(replay, native, model, dp, name):
    model.eval()
    fn = model.diffusion.generate_actions if dp else model.predict_action_chunk
    result = {"name": name}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result["latency"] = latency(fn, inputs(replay, native, 0, 1, dp))
        if not dp:
            result["latency_256x192"] = latency(fn, replay.batch(replay.val[:1], False, targets=False))
        print(name, result, flush=True)
        torch.manual_seed(SEED)
        preds = []
        t = sync_time()
        batch_size = 64 if dp else 24
        for start in range(0, len(replay.val), batch_size):
            preds.append(fn(inputs(replay, native, start, start + batch_size, dp)).float())
        result["validation_seconds"] = sync_time() - t
    pred = torch.cat(preds)
    assert pred.shape == (len(replay.val), 8 if dp else 50, 6) and torch.isfinite(pred).all()
    st = replay.stats[ACTION]
    if dp:
        raw = (pred + 1) * ((st["max"] - st["min"]) / 2) + st["min"]
        pred = (raw - st["mean"]) / st["std"]
    for horizon in [1, 8] if dp else [1, 8, 30]:
        rows = replay.val[:, None] + torch.arange(horizon, device="cuda")
        valid = rows <= replay.last[replay.val, None]
        truth = replay.norm(ACTION, rows.minimum(replay.last[replay.val, None]), False)
        errors = (pred[:, :horizon] - truth).abs()[valid]
        result[f"normalized_action_mae_{horizon}"] = errors.double().mean().item()
        result[f"valid_values_{horizon}"] = errors.numel()
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--act5000", type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument(
        "--wait", type=int, default=0, help="Maximum seconds to wait for the training export"
    )
    args = parser.parse_args()
    export = args.folder / f"dp-{args.steps:06d}"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    import pyarrow.parquet as pq

    table = pq.read_table(next((DATA / "data").rglob("*.parquet")))
    mask = np.isin(table["episode_index"].to_numpy(), VAL) & (table["frame_index"].to_numpy() % 5 == 0)
    wanted = np.flatnonzero(mask).tolist()
    print("Preparing native ACT inputs for", len(wanted), "observations", flush=True)
    native = original_images(wanted)
    deadline = time.monotonic() + args.wait
    while not (export / "normalization.json").exists():
        if time.monotonic() > deadline:
            raise FileNotFoundError(export / "normalization.json")
        time.sleep(3)
    replay = Replay(args.folder, on_gpu=False)
    assert replay.val.tolist() == wanted
    stats = load_file(str(next(ACT_DIR.glob("policy_preprocessor*.safetensors"))))
    for key in (ACTION, OBS_STATE):
        for field in ("mean", "std"):
            torch.testing.assert_close(
                stats[key + "." + field], replay.stats[key][field].cpu(), atol=1e-4, rtol=1e-4
            )
    info = dict(
        validation_episodes=VAL,
        start_frames=len(wanted),
        seed=SEED,
        device=torch.cuda.get_device_name(0),
        precision="bf16 autocast",
        results=[],
    )

    def record(result):
        info["results"].append(result)
        save(args.folder / "evaluation.json", info)

    act = policy(False)
    if args.act5000:
        load_model(act, str(args.act5000 / "model.safetensors"))
        record(evaluate(replay, native, act.cuda(), False, "ACT-5000"))
        load_model(act, str(ACT_DIR / "model.safetensors"))
    record(evaluate(replay, native, act.cuda(), False, "ACT-35000"))
    del act, native
    gc.collect()
    torch.cuda.empty_cache()
    model = policy(True)
    load_model(model, str(export / "model.safetensors"))
    model.cuda()
    scheduler = model.diffusion.noise_scheduler
    model.diffusion.noise_scheduler = DDIMScheduler.from_config(
        scheduler.config, timestep_spacing="trailing"
    )
    model.diffusion.num_inference_steps = 10
    record(evaluate(replay, None, model, True, f"DP-{args.steps}-DDIM10"))
    model.diffusion.noise_scheduler = scheduler
    model.diffusion.num_inference_steps = 100
    record(evaluate(replay, None, model, True, f"DP-{args.steps}-DDPM100"))


if __name__ == "__main__":
    main()
