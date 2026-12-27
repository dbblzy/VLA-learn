"""SO-101 insert adapter for the community OpenPIE-0.6 PyTorch model.

OpenPIE-0.6 was released with a 14-dimensional action/state interface. The
SO-101 data has six joints, so this adapter pads the six normalized values with
eight zeros and computes the loss only on the six physical joints. The mapping
is deliberately explicit and is recorded in the experiment README.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, load_model, save_file

from fla.models.pi0_config import Pi0Config
from fla.models_pytorch.pi0_pytorch import PI0Pytorch

VAL_EPISODES = list(range(4, 50, 5))
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _tokens(base: Path, text: str, states14: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    import sentencepiece as spm

    tokenizer = base / "paligemma" / "tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    bins = np.digitize(states14.clip(-1, 1), np.linspace(-1, 1, 257)[:-1]) - 1
    prompts = [f"Task: {text.strip()}, State: {' '.join(map(str, row))};\nAction: " for row in bins]
    ids = sp.encode(prompts, add_bos=True, num_threads=4)
    if max(map(len, ids)) > 200:
        raise ValueError("OpenPIE Pi0.5 prompt exceeded 200 tokens")
    out = torch.full((len(ids), 200), sp.pad_id(), dtype=torch.long)
    for i, row in enumerate(ids):
        out[i, : len(row)] = torch.tensor(row)
    return out, out != sp.pad_id()


def build_model(policy_path: Path, device: str = "cuda") -> PI0Pytorch:
    cfg = Pi0Config(
        dtype="bfloat16",
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_2b",
        action_dim=14,
        action_horizon=50,
        pi05=True,
    )
    model = PI0Pytorch(cfg).to(device)
    # FLA wraps sampling in torch.compile. The server image has no linkable
    # libcuda.so for Triton, so use the original eager method for reliable
    # validation/inference; training forward is unaffected.
    model.sample_actions = PI0Pytorch.sample_actions.__get__(model, PI0Pytorch)
    load_model(model, str(policy_path), device=device)
    return model


def freeze_vlm_train_expert(model: PI0Pytorch) -> list[torch.nn.Parameter]:
    for name, param in model.named_parameters():
        # Keep the pretrained VLM frozen; train the 2B action expert and the
        # action/time projections. This is the closest comparable setting to
        # the earlier Pi0.5 action-expert experiment and fits on one A800.
        param.requires_grad_(not name.startswith("paligemma_with_expert.paligemma."))
    model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return [p for p in model.parameters() if p.requires_grad]


class OpenPIEInsertDataset:
    def __init__(self, data_dir: Path, cache_path: Path, base: Path, device: str = "cuda"):
        table = pq.read_table(data_dir / "data").sort_by("index")
        tasks = pq.read_table(data_dir / "meta" / "tasks.parquet").to_pylist()
        if len(tasks) != 1:
            raise ValueError("Expected exactly one task")
        self.text = tasks[0]["__index_level_0__"]
        self.ep = table["episode_index"].to_numpy()
        self.frame = table["frame_index"].to_numpy()
        n = len(self.ep)
        if not np.array_equal(table["index"].to_numpy(), np.arange(n)):
            raise ValueError("Dataset index is not continuous")
        starts = np.searchsorted(self.ep, np.arange(50))
        last = np.searchsorted(self.ep, np.arange(50), side="right") - 1
        if not np.array_equal(self.frame, np.arange(n) - starts[self.ep]):
            raise ValueError("frame_index is not continuous within episodes")
        held = np.isin(self.ep, VAL_EPISODES)
        self.train = torch.from_numpy(np.flatnonzero(~held))
        self.val = torch.from_numpy(np.flatnonzero(held & (self.frame % 5 == 0)))
        self.last = torch.tensor(last[self.ep], dtype=torch.long, device=device)
        self.episode_length = torch.tensor((last[self.ep] - starts[self.ep] + 1), dtype=torch.float32, device=device)
        self.frame_t = torch.tensor(self.frame, dtype=torch.float32, device=device)

        raw_state = torch.tensor(table["observation.state"].to_pylist(), dtype=torch.float32)
        raw_action = torch.tensor(table["action"].to_pylist(), dtype=torch.float32)
        self.stats = {}
        for key, raw in (("observation.state", raw_state), ("action", raw_action)):
            part = raw[self.train]
            stats = {
                "mean": part.mean(0).tolist(),
                "std": part.std(0, correction=0).tolist(),
                "q01": part.quantile(0.01, dim=0).tolist(),
                "q99": part.quantile(0.99, dim=0).tolist(),
            }
            self.stats[key] = stats
            st = {k: torch.tensor(v) for k, v in stats.items()}
            shift = (st["q99"] + st["q01"]) / 2
            scale = (st["q99"] - st["q01"]) / 2
            norm = (raw - shift) / scale
            if key == "observation.state":
                self.state6 = norm.to(device)
                self.state_shift = shift.to(device)
                self.state_scale = scale.to(device)
            else:
                self.action6 = norm.to(device)
                self.raw_action = raw.to(device)
                self.action_shift = shift.to(device)
                self.action_scale = scale.to(device)
                self.action_std = st["std"].to(device)

        zeros = torch.zeros((n, 8), dtype=torch.float32, device=device)
        self.state14 = torch.cat([self.state6, zeros], dim=-1)
        self.action14 = torch.cat([self.action6, zeros], dim=-1)
        ids, mask = _tokens(base, self.text, self.state14.detach().cpu().numpy())
        self.ids = ids.to(device)
        self.mask = mask.to(device)

        rgb = np.load(cache_path, mmap_mode="r")
        expected = (2, n, 192, 256, 3)
        if rgb.shape != expected or rgb.dtype != np.uint8:
            raise ValueError(f"Bad RGB cache {rgb.shape}/{rgb.dtype}, expected {expected}/uint8")
        self.rgb = torch.from_numpy(np.asarray(rgb)).to(device)
        self.offsets = torch.arange(50, device=device)

    def batch(self, rows: torch.Tensor):
        images = self.rgb[:, rows].float().div_(127.5).sub_(1.0).movedim(-1, -3)
        front, wrist = images.unbind()
        return SimpleNamespace(
            images={IMAGE_KEYS[0]: front, IMAGE_KEYS[1]: wrist, IMAGE_KEYS[2]: wrist},
            image_masks={k: torch.ones(len(rows), dtype=torch.bool, device=rows.device) for k in IMAGE_KEYS},
            state=self.state14[rows],
            tokenized_prompt=self.ids[rows],
            tokenized_prompt_mask=self.mask[rows],
            token_ar_mask=None,
            token_loss_mask=None,
        )

    def targets(self, rows: torch.Tensor, n: int = 50):
        idx = rows[:, None] + self.offsets[:n]
        last = self.last[rows, None]
        return idx.minimum(last), idx <= last

    def value_features(self, rows: torch.Tensor) -> torch.Tensor:
        # Normalized state plus normalized progress, used only by the small
        # offline/bootstrap value model in the RECAP-style experiment.
        frac = self.frame_t[rows] / self.episode_length[rows].clamp_min(1)
        return torch.cat([self.state6[rows], frac[:, None]], dim=-1)

    def remaining(self, rows: torch.Tensor) -> torch.Tensor:
        return (self.last[rows] - torch.tensor(self.frame[rows.detach().cpu().numpy()], device=rows.device)).float()

    def decode6(self, actions14: torch.Tensor) -> torch.Tensor:
        return actions14[..., :6].float() * self.action_scale + self.action_shift


def per_sample_loss(model: PI0Pytorch, data: OpenPIEInsertDataset, rows: torch.Tensor):
    idx, valid = data.targets(rows, 50)
    losses = model(data.batch(rows), data.action14[idx])
    return (losses[:, :, :6] * valid.unsqueeze(-1)).sum((1, 2)) / (6 * valid.sum(1).clamp_min(1))


@torch.no_grad()
def predict(model: PI0Pytorch, data: OpenPIEInsertDataset, rows: torch.Tensor, num_steps: int = 10):
    obs = data.batch(rows)
    noise = torch.randn((len(rows), 50, 14), dtype=torch.float32, device=rows.device)
    actions14 = model.sample_actions(rows.device, obs, noise=noise, num_steps=num_steps)
    return data.decode6(actions14)


def save_trainable(model: PI0Pytorch, path: Path) -> None:
    values = {k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    save_file(values, str(tmp))
    tmp.replace(path)


def load_trainable(model: PI0Pytorch, path: Path) -> None:
    weights = load_file(str(path))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        missing = sorted(set(params) - set(weights))[:5]
        extra = sorted(set(weights) - set(params))[:5]
        raise ValueError(f"Trainable checkpoint mismatch; missing={missing}, extra={extra}")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(weights[key].to(param.device))


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)

