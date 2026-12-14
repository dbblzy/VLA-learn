"""LeRobot 0.4.3 ACT training with an episode-level holdout and checkpoint evaluation."""

import json
import logging
import os
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.scripts import lerobot_train
from lerobot.utils.constants import ACTION, OBS_STATE


DATASET_ID = "local/so101_charger_v7_50"
VAL_EPISODES = list(range(4, 50, 5))
TRAIN_EPISODES = [episode for episode in range(50) if episode not in VAL_EPISODES]
STAT_FIELDS = ("min", "max", "mean", "std", "count")
VAL_STRIDE = 5
COMPARE_HORIZON = 30


def read_episode_metadata(dataset_root):
    stat_columns = [f"stats/{feature}/{key}" for feature in (ACTION, OBS_STATE) for key in STAT_FIELDS]
    files = sorted((Path(dataset_root) / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    rows = {}
    for path in files:
        table = pq.read_table(path, columns=["episode_index", "length", *stat_columns])
        for row in table.to_pylist():
            index = row["episode_index"]
            if index in rows:
                raise ValueError(f"Duplicate episode {index}")
            rows[index] = row
    if sorted(rows) != list(range(50)):
        raise ValueError("Expected the SO101 export with episode indices 0 through 49")
    return rows


def training_stats(rows):
    stats = []
    for episode in TRAIN_EPISODES:
        stats.append({
            feature: {
                key: np.asarray(rows[episode][f"stats/{feature}/{key}"])
                for key in STAT_FIELDS
            }
            for feature in (ACTION, OBS_STATE)
        })
    return aggregate_stats(stats)


def sample_validation_frames(val_dataset, rows):
    lengths = [int(rows[episode]["length"]) for episode in VAL_EPISODES]
    starts = list(accumulate([0, *lengths]))
    if len(val_dataset) != starts[-1] or val_dataset.num_episodes != 10:
        raise ValueError("Validation trajectory selection did not match the metadata")
    for offset, episode in zip(starts[:-1], VAL_EPISODES, strict=True):
        if int(val_dataset.hf_dataset[offset]["episode_index"]) != episode:
            raise ValueError("Validation rows are not ordered by the requested episodes")
    indices = [idx for start, end in zip(starts[:-1], starts[1:], strict=True) for idx in range(start, end, VAL_STRIDE)]
    return Subset(val_dataset, indices), starts[-1]


def validation_metrics(validation, validation_frames, model, preprocess, *, step, batch_size, device, use_amp):
    if model.config.chunk_size < COMPARE_HORIZON:
        raise ValueError("The policy must predict at least 30 action steps")
    loader = DataLoader(validation, batch_size=batch_size, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    was_training = model.training
    model.eval()
    logging.info("Validating step %s on held-out episodes", step)
    try:
        with torch.inference_mode():
            for batch in loader:
                batch = preprocess(batch)
                with torch.autocast(device_type=device, enabled=use_amp):
                    prediction = model.predict_action_chunk(batch)
                errors = (prediction[:, :COMPARE_HORIZON].float() - batch[ACTION][:, :COMPARE_HORIZON].float()).abs()
                valid = ~batch["action_is_pad"][:, :COMPARE_HORIZON]
                totals[0] += errors.masked_fill(~valid.unsqueeze(-1), 0).sum(dtype=torch.float64)
                totals[1] += valid.sum() * errors.shape[-1]
                totals[2] += errors[:, 0].masked_fill(~valid[:, 0].unsqueeze(-1), 0).sum(dtype=torch.float64)
                totals[3] += valid[:, 0].sum() * errors.shape[-1]
    finally:
        model.train(was_training)
    chunk_error, chunk_count, first_error, first_count = totals.tolist()
    if not (chunk_count and first_count and np.isfinite([chunk_error, first_error]).all()):
        raise ValueError("Validation produced no finite action errors")
    return {
        "step": step,
        "train_episodes": TRAIN_EPISODES,
        "validation_episodes": VAL_EPISODES,
        "validation_total_frames": validation_frames,
        "validation_sampled_frames": len(validation),
        "validation_start_stride_frames": VAL_STRIDE,
        "action_horizon_compared": COMPARE_HORIZON,
        "normalized_action_mae_30": chunk_error / chunk_count,
        "normalized_action_mae_first": first_error / first_count,
        "valid_action_values_30": int(chunk_count),
        "valid_action_values_first": int(first_count),
    }


class Holdout:
    def __init__(self):
        self.validation = None
        self.validation_frames = None
        self.make_dataset = lerobot_train.make_dataset
        self.save_checkpoint = lerobot_train.save_checkpoint

    def make_training_dataset(self, cfg):
        if cfg.dataset.episodes != TRAIN_EPISODES or not cfg.dataset.use_imagenet_stats:
            raise ValueError("Specify the configured 40 training episodes and use ImageNet camera normalization")
        rows = read_episode_metadata(cfg.dataset.root)
        train_dataset = self.make_dataset(cfg)
        train_dataset.meta.stats.update(training_stats(rows))
        val_cfg = replace(cfg, dataset=replace(cfg.dataset, episodes=VAL_EPISODES))
        val_dataset = self.make_dataset(val_cfg)
        self.validation, self.validation_frames = sample_validation_frames(val_dataset, rows)
        logging.info("Holdout ready train=%d episodes val=%d episodes val_frames=%d sampled=%d",
                     train_dataset.num_episodes, val_dataset.num_episodes, self.validation_frames, len(self.validation))
        return train_dataset

    def save_and_validate(self, **checkpoint_kwargs):
        self.save_checkpoint(**checkpoint_kwargs)
        cfg = checkpoint_kwargs["cfg"]
        step = checkpoint_kwargs["step"]
        model = checkpoint_kwargs["policy"]
        preprocess = checkpoint_kwargs["preprocessor"]
        result = validation_metrics(
            self.validation, self.validation_frames, model, preprocess,
            step=step, batch_size=cfg.batch_size, device=cfg.policy.device, use_amp=cfg.policy.use_amp,
        )
        target = checkpoint_kwargs["checkpoint_dir"] / "validation.json"
        pending = target.with_suffix(".tmp")
        pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        pending.replace(target)
        logging.info("Validation step=%d normalized_action_mae_30=%.6f first_action_mae=%.6f sampled=%d",
                     step, result["normalized_action_mae_30"], result["normalized_action_mae_first"], len(self.validation))


def main():
    if os.name == "nt":
        # Numbered checkpoints work without a symlink on Windows.
        update_last = lerobot_train.update_last_checkpoint

        def update_if_permitted(checkpoint_dir):
            try:
                return update_last(checkpoint_dir)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                logging.warning("Could not create the last-checkpoint link; use %s", checkpoint_dir)

        lerobot_train.update_last_checkpoint = update_if_permitted
    holdout = Holdout()
    lerobot_train.make_dataset = holdout.make_training_dataset
    lerobot_train.save_checkpoint = holdout.save_and_validate
    lerobot_train.main()


if __name__ == "__main__":
    main()
