"""Compare completed SO-101 LoRA runs using their local validation logs. No GPU needed."""

import argparse
import csv
import json
import math
from pathlib import Path


# The expert may use a different peak learning rate. It is only a reference.
SHARED = (
    "model", "base_sha256", "task", "train_frames", "validation_episodes",
    "steps", "eval_every", "batch", "seed", "precision", "warmup", "final_lr",
)


def load_run(folder):
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    stats = json.loads((folder / "normalization.json").read_text(encoding="utf-8"))
    rows = meta["validation"]
    steps = [*range(0, meta["steps"], meta["eval_every"]), meta["steps"]]
    if not meta["complete"] or [row["step"] for row in rows] != steps:
        raise ValueError(f"{folder}: incomplete run or missing evaluation")
    scores = {r["step"]: r["normalized_action_mae_8"] for r in rows}
    if not all(math.isfinite(v) and v >= 0 for v in scores.values()):
        raise ValueError(f"{folder}: invalid MAE")
    if meta["best_step"] != min(steps[1:], key=scores.get):
        raise ValueError(f"{folder}: best_step disagrees with validation log")
    shared = {k: meta[k] for k in SHARED}
    shared["normalization"] = stats
    shared["validation_counts"] = [(r["start_frames"], r["valid_values_8"]) for r in rows]
    return meta, shared, scores


def compare(folders):
    runs = {}
    cohort = adapter = None
    for folder in folders:
        meta, shared, scores = load_run(folder)
        if cohort is None:
            cohort = shared
        changed = [k for k in shared if shared[k] != cohort[k]]
        if changed:
            raise ValueError(f"{folder}: different {', '.join(changed)}")
        config = meta.get("lora")
        label = "Expert"
        if config:
            rank = config["rank"]
            label = f"Rank {rank}"
            settings = (config["targets"], config["alpha"] / rank, meta["lr"])
            if adapter is not None and settings != adapter:
                raise ValueError(f"{folder}: different LoRA targets, alpha/rank or peak LR")
            adapter = settings
        if label in runs:
            raise ValueError(f"{folder}: duplicate {label}")
        runs[label] = (meta, scores)
    return runs


def export_metrics(runs, directory):
    """Publish selected scalar measurements only, without paths or model files."""
    training, validation, summary = [], [], []
    joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    for label, (meta, scores) in runs.items():
        method = {"model": meta["model"], "method": label}
        config = meta.get("lora") or {}
        prev = 0
        for row in meta["timings"]:
            if row["step"] - prev != row["count"] or not math.isfinite(row["mean_loss"]):
                raise ValueError(f"{label}: inconsistent training window ending at {row['step']}")
            prev = row["step"]
            training.append(dict(
                **method, step=prev, count=row["count"], mean_loss=row["mean_loss"],
                lr=row["lr"], seconds=row["seconds"], ms_per_step=row["ms_per_step"],
            ))
        if prev != meta["steps"]:
            raise ValueError(f"{label}: incomplete timing log")
        best = meta["best_step"]
        for row in meta["validation"]:
            per_joint = dict(zip(joints, row["per_joint_mae"], strict=True))
            validation.append(dict(
                **method, step=row["step"], is_best=int(row["step"] == best),
                start_frames=row["start_frames"], valid_values_8=row["valid_values_8"],
                normalized_action_mae_8=scores[row["step"]], **per_joint, seconds=row["seconds"],
            ))
        duration = sum(row["seconds"] for row in meta["timings"])
        summary.append(dict(
            **method, rank=config.get("rank"), alpha=config.get("alpha"),
            trainable=meta["trainable"], steps=meta["steps"], batch=meta["batch"], seed=meta["seed"],
            peak_lr=meta["lr"], final_lr=meta["final_lr"], warmup=meta["warmup"],
            best_step=best, best_mae_8=scores[best], final_mae_8=scores[meta["steps"]],
            peak_allocated_gib=meta["peak_allocated_bytes"] / 2**30,
            ms_per_step=1000 * duration / meta["steps"], wall_seconds=meta["wall_seconds"],
        ))
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in (("summary", summary), ("training", training), ("validation", validation)):
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Training directories, optionally including one expert")
    parser.add_argument("--csv-dir", type=Path, help="Write summary, training and validation CSV files")
    args = parser.parse_args()
    try:
        runs = compare(args.runs)
        if args.csv_dir:
            export_metrics(runs, args.csv_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print("| Method | Trainable | Peak LR | Best step | Best MAE | Final MAE |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, (meta, scores) in runs.items():
        best = meta["best_step"]
        print(f"| {label} | {meta['trainable']:,} | {meta['lr']:g} | {best:,} "
              f"| {scores[best]:.6f} | {scores[meta['steps']]:.6f} |")
    print("\n| Step | " + " | ".join(runs) + " |")
    print("| ---: |" + " ---: |" * len(runs))
    for step in next(iter(runs.values()))[1]:
        print(f"| {step:,} | " + " | ".join(f"{scores[step]:.6f}" for _, scores in runs.values()) + " |")


if __name__ == "__main__":
    main()
