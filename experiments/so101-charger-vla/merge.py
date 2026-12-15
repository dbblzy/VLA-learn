"""Export an SO-101 expert or LoRA run into a self-contained local policy directory."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from common import CAMS, SHA, save_json, sha256
from prepare_base import SMOLVLM, prepare


@torch.no_grad()
def merge_weights(state, delta, meta):
    """Update a CPU state dict in the original archive's key layout and precision."""
    def key(name):
        return name.removeprefix("model.") if meta["model"] == "pi05" else name

    if not delta or sum(t.numel() for t in delta.values()) != meta["trainable"]:
        raise ValueError("Checkpoint parameter count disagrees with the training log")
    cfg = meta.get("lora")
    if cfg is None:
        # Expert tensors are complete replacements, not additive differences.
        for name, value in delta.items():
            original = state[key(name)]
            if value.shape != original.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid expert tensor {name}")
            state[key(name)] = value.to(original.dtype)
        return len(delta)

    rank, targets = cfg["rank"], cfg["targets"]
    if rank <= 0 or not math.isfinite(cfg["alpha"]) or cfg["alpha"] <= 0:
        raise ValueError("Invalid LoRA configuration")
    expected = {f"{layer}.lora_{side}" for layer in targets for side in ("A", "B")}
    if set(delta) != expected or len(set(targets)) != len(targets):
        raise ValueError("LoRA targets disagree with the checkpoint")
    for name in targets:
        weight = key(name + ".weight")
        original = state[weight]
        a, b = delta[name + ".lora_A"], delta[name + ".lora_B"]
        if a.shape != (rank, original.shape[1]) or b.shape != (original.shape[0], rank):
            raise ValueError(f"Invalid adapter shape for {name}")
        merged = original.float() + (b.float() @ a.float()) * (cfg["alpha"] / rank)
        state[weight] = merged.to(original.dtype)
        if not torch.isfinite(state[weight]).all():
            raise ValueError(f"Non-finite weights for {name}")
    return len(targets)


def export(base, run, out):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    name = meta["model"]
    if not meta["complete"] or meta["base_sha256"] != SHA[name]:
        raise ValueError("Expected a completed run with the pinned base model")
    prepare(name, base, check_only=True)
    original = base / name / "model.safetensors"
    with safe_open(str(original), framework="pt", device="cpu") as archive:
        metadata = archive.metadata()  # Preserve pi0.5's shared embedding alias.
    state = load_file(str(original))
    checkpoint = run / "best.safetensors"
    changed = merge_weights(state, load_file(str(checkpoint)), meta)
    print(f"Merged {changed} of {len(state)} tensors for {name}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / name
        dest.mkdir()
        weights = dest / "model.safetensors"
        save_file(state, str(weights), metadata=metadata)
        del state
        cfg = json.loads((base / name / "config.json").read_text(encoding="utf-8"))
        cfg.update(device="cpu", push_to_hub=False, freeze_vision_encoder=True, train_expert_only=True)
        cfg["input_features"] = {"observation.state": {"type": "STATE", "shape": [6]}}
        for camera in CAMS:
            cfg["input_features"][camera] = {"type": "VISUAL", "shape": [3, 192, 256]}
        cfg["output_features"] = {"action": {"type": "ACTION", "shape": [6]}}
        if name == "smolvla":
            cfg.update(load_vlm_weights=False, vlm_model_name="smolvlm")
            assets = [Path("smolvlm") / file for file in SMOLVLM]
        else:
            assets = [Path("paligemma/tokenizer.model")]
        for file in assets:
            (dest / file).parent.mkdir(exist_ok=True)
            shutil.copyfile(base / file, dest / file)
        save_json(dest / "config.json", cfg)
        shutil.copyfile(run / "normalization.json", dest / "normalization.json")
        manifest = {k: meta[k] for k in ("model", "best_step", "base_sha256", "batch", "seed", "task")}
        manifest.update(format="so101-merged-v1", source_sha256=sha256(checkpoint),
                        source_lora=meta.get("lora"), merged_tensors=changed,
                        files={p.relative_to(dest).as_posix(): sha256(p) for p in dest.rglob("*") if p.is_file()})
        save_json(dest / "merged.json", manifest)
        dest.rename(out)
    print("Saved", out, manifest["files"]["model.safetensors"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=Path("base"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(4)
    export(args.base, args.run, args.out)
