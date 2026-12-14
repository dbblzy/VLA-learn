"""Trace step 17 of the first validation example. This only reads recorded data."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION

from train_act_holdout import DATASET_ID, VAL_EPISODES

ROOT = Path(__file__).resolve().parents[1]
STEP = 16  # The 17th row, counted from zero in Python.
GRIPPER = 5  # Sixth column of the SO-101 action table.


def trace_attention(module, args, kwargs, output):
    # Project before splitting. The example uses the same 512-wide input for Q, K and V.
    tensors = []
    for name, weight, bias in zip(
        ('query', 'key', 'value'), module.in_proj_weight.chunk(3), module.in_proj_bias.chunk(3), strict=True
    ):
        projected = F.linear(kwargs[name], weight, bias)
        length, batch, width = projected.shape
        heads = projected.reshape(length, batch, module.num_heads, width // module.num_heads)
        tensors.append(heads.permute(1, 2, 0, 3))  # batch, heads, positions, features per head
    q, k, v = tensors
    scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
    weights = scores.softmax(dim=-1)
    per_head = weights @ v
    merged = per_head.permute(2, 0, 1, 3).reshape(q.size(2), q.size(0), module.embed_dim)
    projected = module.out_proj(merged)
    torch.testing.assert_close(projected, output[0], atol=1e-4, rtol=1e-4)
    for label, tensor in zip(('Q', 'K', 'V', 'weights', 'weighted V'), [q, k, v, weights, per_head], strict=True):
        print(label, tuple(tensor.shape))
    print('Step 17, head 1, sum of 542 weights:', weights[0, 0, STEP].sum().item())
    print('Step 17, head 1, first feature:', per_head[0, 0, STEP, 0].item())
    print('Max difference from ACT cross-attention:', (projected - output[0]).abs().max().item())


def trace_action(module, args, output):
    # The six rows of this linear layer produce six position targets.
    features = args[0][0, STEP]
    dot = features @ module.weight[GRIPPER]
    bias = module.bias[GRIPPER]
    torch.testing.assert_close(dot + bias, output[0, STEP, GRIPPER], atol=1e-4, rtol=1e-4)
    print('Gripper dot product and bias:', dot.item(), bias.item())


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    checkpoint = ROOT / 'checkpoints' / '035000'
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = 'cpu'
    config.pretrained_backbone_weights = None
    config.use_amp = False
    data = DatasetConfig(
        repo_id=DATASET_ID, root=ROOT / 'dataset', episodes=VAL_EPISODES, video_backend='pyav'
    )
    dataset = make_dataset(TrainPipelineConfig(dataset=data, policy=config))
    model = ACTPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True).eval()
    preprocess, _ = make_pre_post_processors(
        config, pretrained_path=str(checkpoint), preprocessor_overrides={'device_processor': {'device': 'cpu'}}
    )
    model.model.decoder.layers[0].multihead_attn.register_forward_hook(trace_attention, with_kwargs=True)
    model.model.action_head.register_forward_hook(trace_action)
    row = dataset[0]
    print('Episode and starting frame:', int(row['episode_index']), int(row['frame_index']))
    batch = preprocess(default_collate([row]))
    if batch['action_is_pad'][0, STEP].item():
        raise ValueError('Step 17 is padding in this example.')
    # Only current observations go into the policy. The demonstration is for comparison.
    observations = {key: value for key, value in batch.items() if key.startswith('observation.')}
    prediction = model.predict_action_chunk(observations)[0, STEP, GRIPPER]
    target = batch[ACTION][0, STEP, GRIPPER]
    print('Normalized gripper prediction:', prediction.item())
    print('Normalized demonstration:', target.item())
    print('Absolute error for this one value:', (prediction - target).abs().item())


if __name__ == '__main__':
    main()
