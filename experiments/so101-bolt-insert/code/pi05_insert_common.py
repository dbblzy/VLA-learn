"""SO-101 bolt-insertion data adapter for the local LeRobot Pi0.5 model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from safetensors.torch import load_file, save_file
from transformers.modeling_utils import no_init_weights

VAL_EPISODES = list(range(4, 50, 5))
CAMS = ["observation.images.front", "observation.images.wrist"]
BASE_PI05_SHA256 = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def verify(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {h.hexdigest()} != {expected}")


def build_policy(base: Path, device: str = "cuda"):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    folder = base / "pi05"
    weights = folder / "model.safetensors"
    verify(weights, BASE_PI05_SHA256)
    cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    cfg.device = "cpu"
    cfg.push_to_hub = False
    cfg.freeze_vision_encoder = True
    cfg.train_expert_only = True
    cfg.input_features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (6,))}
    cfg.input_features.update({k: PolicyFeature(FeatureType.VISUAL, (3, 192, 256)) for k in CAMS})
    cfg.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (6,))}

    # Construct without allocating a second full set of host weights.
    with no_init_weights():
        policy = PI05Policy(cfg)
    raw = load_file(str(weights))
    raw = {"model." + k: v for k, v in raw.items()}
    vlm = policy.model.paligemma_with_expert.paligemma
    vlm.model.language_model.embed_tokens.weight = vlm.lm_head.weight
    raw["model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = raw[
        "model.paligemma_with_expert.paligemma.lm_head.weight"
    ]
    policy.model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
    policy.load_state_dict(raw, strict=True)
    del raw
    return policy.to(device)


def _tokens(base: Path, text: str, states: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    import sentencepiece as spm

    tokenizer = base / "paligemma" / "tokenizer.model"
    verify(tokenizer, TOKENIZER_SHA256)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    # Pi0.5 discretizes the normalized state into 256 bins in its language prefix.
    bins = np.digitize(states.clip(-1, 1), np.linspace(-1, 1, 257)[:-1]) - 1
    bins = np.pad(bins, [(0, 0), (0, 26)], constant_values=128)
    prompts = [f"Task: {text.strip()}, State: {' '.join(map(str, row))};\nAction: " for row in bins]
    ids = sp.encode(prompts, add_bos=True, num_threads=4)
    if max(map(len, ids)) > 200:
        raise ValueError("A task/state prompt is longer than 200 tokens")
    out = torch.full((len(ids), 200), sp.pad_id(), dtype=torch.long)
    for i, row in enumerate(ids):
        out[i, : len(row)] = torch.tensor(row)
    return out, out != sp.pad_id()


class InsertDataset:
    def __init__(self, data_dir: Path, cache_path: Path, base: Path, policy, device: str = "cuda"):
        table = pq.read_table(data_dir / "data").sort_by("index")
        tasks = pq.read_table(data_dir / "meta" / "tasks.parquet").to_pylist()
        if len(tasks) != 1 or set(table["task_index"].to_pylist()) != {0}:
            raise ValueError("Expected one SO-101 insert task")
        self.text = tasks[0]["__index_level_0__"]
        self.ep = table["episode_index"].to_numpy()
        self.frame = table["frame_index"].to_numpy()
        if len(np.unique(self.ep)) != 50 or not np.array_equal(np.unique(self.ep), np.arange(50)):
            raise ValueError("Expected episode indices 0..49")
        starts = np.searchsorted(self.ep, np.arange(50))
        last = np.searchsorted(self.ep, np.arange(50), side="right") - 1
        if not np.array_equal(self.frame, np.arange(len(self.ep)) - starts[self.ep]):
            raise ValueError("frame_index is not continuous within episodes")
        if not np.array_equal(table["index"].to_numpy(), np.arange(len(self.ep))):
            raise ValueError("Dataset index is not continuous")
        held = np.isin(self.ep, VAL_EPISODES)
        self.train = torch.from_numpy(np.flatnonzero(~held))
        self.val = torch.from_numpy(np.flatnonzero(held & (self.frame % 5 == 0)))
        self.last = torch.tensor(last[self.ep], device=device)
        self.stats: dict[str, dict[str, list[float]]] = {}

        for key in (OBS_STATE, ACTION):
            raw = torch.tensor(table[key].to_pylist(), dtype=torch.float32)
            part = raw[self.train]
            self.stats[key] = {
                "mean": part.mean(0).tolist(),
                "std": part.std(0, correction=0).tolist(),
                "q01": part.quantile(0.01, dim=0).tolist(),
                "q99": part.quantile(0.99, dim=0).tolist(),
            }
            st = {k: torch.tensor(v) for k, v in self.stats[key].items()}
            shift = (st["q99"] + st["q01"]) / 2
            scale = (st["q99"] - st["q01"]) / 2
            if not torch.all(scale > 0):
                raise ValueError(f"Degenerate normalization scale for {key}")
            norm = (raw - shift) / scale
            if key == OBS_STATE:
                self.state = norm.to(device)
                ids, mask = _tokens(base, self.text, norm.numpy())
                self.ids = ids.to(device)
                self.mask = mask.to(device)
            else:
                self.action = norm.to(device)
                self.raw = raw.to(device)
                self.shift = shift.to(device)
                self.scale = scale.to(device)
                self.std = st["std"].to(device)

        rgb = np.load(cache_path, mmap_mode="r")
        expected = (2, len(self.ep), 192, 256, 3)
        if rgb.shape != expected or rgb.dtype != np.uint8:
            raise ValueError(f"RGB cache has {rgb.shape}/{rgb.dtype}; expected {expected}/uint8")
        # The A800 has enough headroom for the ~10 GB cache and this avoids video IO in the loop.
        self.rgb = torch.from_numpy(np.asarray(rgb)).to(device)
        self.offsets = torch.arange(50, device=device)

    def __len__(self):
        return len(self.ep)

    def batch(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        images = self.rgb[:, rows].float().div_(255).movedim(-1, -3)
        return {
            OBS_STATE: self.state[rows],
            OBS_LANGUAGE_TOKENS: self.ids[rows],
            OBS_LANGUAGE_ATTENTION_MASK: self.mask[rows],
            **dict(zip(CAMS, images.unbind(), strict=True)),
        }

    def targets(self, rows: torch.Tensor, n: int):
        idx = rows[:, None] + self.offsets[:n]
        last = self.last[rows, None]
        return idx.minimum(last), idx <= last

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        return y.float() * self.scale + self.shift


def loss(policy, data: InsertDataset, rows: torch.Tensor) -> torch.Tensor:
    x = data.batch(rows)
    idx, valid = data.targets(rows, 50)
    actions = policy.prepare_action({ACTION: data.action[idx]})
    text = (x[OBS_LANGUAGE_TOKENS], x[OBS_LANGUAGE_ATTENTION_MASK])
    losses = policy.model(*policy._preprocess_images(x), *text, actions)
    return (losses[:, :, :6] * valid.unsqueeze(-1)).sum() / (6 * valid.sum())


@torch.no_grad()
def predict(policy, data: InsertDataset, rows: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    policy.reset()
    return data.decode(policy.predict_action_chunk(data.batch(rows), noise=noise))


def save_expert(policy, path: Path) -> None:
    values = {k: p.detach().cpu().contiguous() for k, p in policy.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    save_file(values, str(tmp))
    tmp.replace(path)


def load_expert(policy, path: Path) -> None:
    weights = load_file(str(path))
    params = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError("Adapter tensor names do not match the current Pi0.5 policy")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(weights[key].to(param.device))


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)

