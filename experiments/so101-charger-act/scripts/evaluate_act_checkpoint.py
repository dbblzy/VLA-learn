"""Evaluate an ACT checkpoint on the ten fixed held-out SO-101 episodes."""

import argparse
import json
from pathlib import Path

import torch

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from train_act_holdout import (
    DATASET_ID,
    VAL_EPISODES,
    read_episode_metadata,
    sample_validation_frames,
    validation_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('checkpoint', type=Path, help='Directory containing config.json and model.safetensors.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch environment')

    dataset_root = args.dataset.resolve()
    checkpoint = args.checkpoint.resolve()
    weights = checkpoint / 'model.safetensors'
    if not weights.is_file() or weights.stat().st_size < 1024:
        parser.error(f'Model weights are missing at {weights}. Run git lfs pull for the bundled checkpoint.')

    rows = read_episode_metadata(dataset_root)
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if not isinstance(config, ACTConfig):
        parser.error('The checkpoint is not an ACT model')
    config.device = args.device
    config.use_amp = config.use_amp and args.device == 'cuda'
    # The checkpoint already contains the visual backbone weights.
    config.pretrained_backbone_weights = None
    validation_config = DatasetConfig(
        repo_id=DATASET_ID, root=dataset_root, episodes=VAL_EPISODES, video_backend='pyav'
    )
    dataset = make_dataset(TrainPipelineConfig(dataset=validation_config, policy=config))
    validation, frame_count = sample_validation_frames(dataset, rows)
    model = ACTPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
    preprocess, _ = make_pre_post_processors(
        config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': args.device}},
    )
    checkpoint_label = checkpoint.parent.name if checkpoint.name == 'pretrained_model' else checkpoint.name
    metrics = validation_metrics(
        validation, frame_count, model, preprocess,
        step=int(checkpoint_label) if checkpoint_label.isdecimal() else None,
        batch_size=args.batch_size, device=config.device, use_amp=config.use_amp,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
