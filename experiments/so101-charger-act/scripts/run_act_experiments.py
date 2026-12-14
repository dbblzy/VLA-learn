"""Run controlled ACT pilots sequentially, then extend the best on the same GPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


DATASET_ID = "local/so101_charger_v7_50"
ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "train_act_holdout.py"
VAL_EPISODES = list(range(4, 50, 5))
TRAIN_EPISODES = [episode for episode in range(50) if episode not in VAL_EPISODES]
PILOTS = [
    ("baseline", 100, 1e-5),
    ("short_chunk", 50, 1e-5),
    ("higher_lr", 100, 3e-5),
]


def write_json(target, value):
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(target)


def run_stage(directory, name, training_args, expected_step):
    logfile = directory / (name + ".log")
    print(f"Starting {name}, log={logfile}", flush=True)
    with logfile.open("x", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", str(RUNNER), *training_args],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint = directory / name / "checkpoints" / f"{expected_step:06d}"
    return read_result(checkpoint, expected_step)


def read_result(checkpoint, expected_step):
    result = json.loads((checkpoint / "validation.json").read_text(encoding="utf-8"))
    assert result["step"] == expected_step and result["validation_episodes"] == VAL_EPISODES
    assert result["train_episodes"] == TRAIN_EPISODES
    print(f"Finished {checkpoint}, validation MAE={result['normalized_action_mae_30']:.6f}", flush=True)
    return result


def main():
    command = argparse.ArgumentParser()
    command.add_argument("dataset", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--smoke-only", action="store_true", help="Train for two steps and validate once.")
    command.add_argument("--batch-size", type=int, default=8)
    command.add_argument("--workers", type=int, default=6)
    args = command.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        command.error("batch size must be positive and workers must be nonnegative")
    dataset = args.dataset.resolve()
    if not (dataset / "meta" / "info.json").is_file() or not (dataset / "videos").is_dir():
        command.error(f"LeRobot dataset metadata or videos missing under {dataset}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary_path = out / "experiment.json"
    summary = {"state": "running", "validation_episodes": VAL_EPISODES, "trials": []}
    write_json(summary_path, summary)
    common = [
        f"--dataset.repo_id={DATASET_ID}", f"--dataset.root={dataset}",
        "--dataset.video_backend=pyav",
        f"--dataset.episodes={json.dumps(TRAIN_EPISODES, separators=(',', ':'))}",
        "--policy.type=act", "--policy.device=cuda", "--policy.use_amp=true", "--policy.push_to_hub=false",
        "--seed=1000", f"--batch_size={args.batch_size}", f"--num_workers={args.workers}", "--log_freq=50", "--save_freq=5000",
        "--eval_freq=0", "--wandb.enable=false",
    ]
    try:
        smoke = [*common, "--steps=2", "--num_workers=0", f"--output_dir={out / 'holdout_smoke'}"]
        summary["smoke"] = run_stage(out, "holdout_smoke", smoke, 2)
        write_json(summary_path, summary)
        if args.smoke_only:
            summary["state"] = "complete"
            write_json(summary_path, summary)
            return
        for name, chunk, lr in PILOTS:
            train_args = [*common, f"--output_dir={out / name}", "--steps=5000",
                          f"--policy.chunk_size={chunk}", f"--policy.n_action_steps={chunk}",
                          f"--policy.optimizer_lr={lr}"]
            result = run_stage(out, name, train_args, 5000)
            summary["trials"].append({"name": name, "chunk_size": chunk, "learning_rate": lr, **result})
            write_json(summary_path, summary)
        best = min(summary["trials"], key=lambda result: result["normalized_action_mae_30"])
        summary["selected_trial"] = best["name"]
        write_json(summary_path, summary)
        checkpoint = out / best["name"] / "checkpoints" / "005000" / "pretrained_model" / "train_config.json"
        final_dir = out / "selected_50000"
        train_args = ["--resume=true", f"--config_path={checkpoint}", f"--output_dir={final_dir}", "--steps=50000"]
        summary["final"] = run_stage(out, "selected_50000", train_args, 50000)
        checkpoints = sorted((final_dir / "checkpoints").glob("[0-9]*/validation.json"))
        validations = [(path.parent.name, json.loads(path.read_text(encoding="utf-8"))) for path in checkpoints]
        best_step, best_metrics = min(validations, key=lambda item: item[1]["normalized_action_mae_30"])
        summary["best_continuation_checkpoint"] = str(final_dir / "checkpoints" / best_step)
        summary["best_continuation_validation"] = best_metrics
        summary["state"] = "complete"
        write_json(summary_path, summary)
    except Exception as exc:
        summary.update(state="failed", error=str(exc))
        write_json(summary_path, summary)
        raise


if __name__ == "__main__":
    main()
