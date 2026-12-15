"""Shared SO-101 data, tokenization and action-expert adapters. No Hub uploads."""

import hashlib
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from safetensors.torch import load_file, save_file
from transformers.modeling_utils import no_init_weights

VAL = list(range(4, 50, 5))
CAMS = ["observation.images.front", "observation.images.wrist"]
SHA = {
    "smolvla": "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb",
    "pi05": "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Bad SHA-256 for {path}. Check base model revision and download.")


def build(name, base, device="cuda"):
    folder = base / name
    verify(folder / "model.safetensors", SHA[name])
    return _load_policy(name, folder, base, device)


def load_merged(folder, device="cuda"):
    """Load a complete export. The tokenizer and statistics live beside the weights."""
    meta = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    name = meta["model"]
    if meta["format"] != "so101-merged-v1" or meta["base_sha256"] != SHA[name]:
        raise ValueError("Unknown merged checkpoint format or base revision")
    files = meta["files"]
    if not {"model.safetensors", "config.json", "normalization.json"} <= files.keys():
        raise ValueError("Incomplete export manifest")
    for relative, digest in files.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Invalid path in export manifest")
        verify(path, digest)
    policy = _load_policy(name, folder, folder, device)
    stats = json.loads((folder / "normalization.json").read_text(encoding="utf-8"))
    return policy.eval(), stats, meta


def _load_policy(name, folder, base, device):
    if name == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
    else:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Policy
    weights = folder / "model.safetensors"
    cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    cfg.device, cfg.push_to_hub = "cpu", False
    cfg.freeze_vision_encoder = cfg.train_expert_only = True
    cfg.input_features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (6,))}
    cfg.input_features.update({k: PolicyFeature(FeatureType.VISUAL, (3, 192, 256)) for k in CAMS})
    cfg.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (6,))}
    if name == "smolvla":
        cfg.vlm_model_name = str((base / "smolvlm").resolve())
        cfg.load_vlm_weights = False  # All backbone tensors are already present in smolvla_base.
    # On Windows a private mapping of the 14.47 GB archive also reserves commit space.
    # Build parameter placeholders so we do not need two host copies at the same time.
    lazy = name == "pi05" and sys.platform == "win32"
    with no_init_weights():
        if lazy:
            from accelerate import init_empty_weights

            # LeRobot ends construction with model.to(config.device). Leave meta tensors
            # in place until load_state_dict assigns the real tensors. Keep buffers real.
            cfg.device = None
            with init_empty_weights(include_buffers=False):
                policy = Policy(cfg)
            cfg.device = "cpu"
        else:
            policy = Policy(cfg)
    raw = load_file(str(weights))
    if name == "pi05":
        raw = {"model." + k: v for k, v in raw.items()}
        # The official safetensors file stores only the output side of this tied embedding.
        vlm = policy.model.paligemma_with_expert.paligemma
        vlm.model.language_model.embed_tokens.weight = vlm.lm_head.weight
        raw["model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = raw[
            "model.paligemma_with_expert.paligemma.lm_head.weight"
        ]
        policy.model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
    policy.load_state_dict(raw, strict=True, assign=lazy)
    if lazy:
        # assign=True replaces parameter objects, including the tied embedding.
        vlm.model.language_model.embed_tokens.weight = vlm.lm_head.weight
    del raw
    return policy.to(device)


def save_expert(policy, path):
    values = {k: p.detach().cpu().contiguous() for k, p in policy.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    save_file(values, str(tmp))
    tmp.replace(path)


def load_expert(policy, path):
    weights = load_file(str(path))
    params = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError("Expert tensor names do not match the selected policy.")
    with torch.no_grad():
        for key, p in params.items():
            p.copy_(weights[key])


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def tokens(policy, base, text, states):
    if policy.config.type == "smolvla":
        tok = policy.model.vlm_with_expert.processor.tokenizer
        enc = tok(text.strip() + "\n", return_tensors="pt", padding="max_length", max_length=48)
        if enc.input_ids.shape[1] != 48:
            raise ValueError("Instruction exceeds 48 tokens.")
        return enc.input_ids.expand(len(states), -1), enc.attention_mask.bool().expand(len(states), -1)
    import sentencepiece as spm

    model = base / "paligemma/tokenizer.model"
    verify(model, "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6")
    sp = spm.SentencePieceProcessor(model_file=str(model))
    bins = np.digitize(states.clip(-1, 1), np.linspace(-1, 1, 257)[:-1]) - 1
    bins = np.pad(bins, [(0, 0), (0, 26)], constant_values=128)
    prompts = [f"Task: {text.strip()}, State: {' '.join(map(str, row))};\nAction: " for row in bins]
    ids = sp.encode(prompts, add_bos=True, num_threads=4)
    if max(map(len, ids)) > 200:
        raise ValueError("Prompt exceeds 200 tokens.")
    result = torch.full((len(ids), 200), sp.pad_id(), dtype=torch.long)
    for i, row in enumerate(ids):
        result[i, : len(row)] = torch.tensor(row)
    return result, result != sp.pad_id()


class Dataset:
    def __init__(self, data, cache, base, policy, device="cuda", gpu_cache=True, stats=None, text=None):
        table = pq.read_table(data / "data").sort_by("index")
        tasks = pq.read_table(data / "meta/tasks.parquet").to_pylist()
        if len(tasks) != 1 or set(table["task_index"].to_pylist()) != {0}:
            raise ValueError("Expected the single-task SO-101 charger dataset.")
        self.text = text or tasks[0]["__index_level_0__"]
        ep = self.ep = table["episode_index"].to_numpy()
        frame = self.frame = table["frame_index"].to_numpy()
        start = np.searchsorted(ep, np.arange(50))
        last = np.searchsorted(ep, np.arange(50), side="right") - 1
        assert len(ep) == 27919 and np.all(last >= start) and np.all(np.diff(ep) >= 0)
        assert np.array_equal(table["index"].to_numpy(), np.arange(len(ep)))
        assert np.array_equal(frame, np.arange(len(ep)) - start[ep])
        held = np.isin(ep, VAL)
        self.train = torch.from_numpy(np.flatnonzero(~held))
        self.val = torch.from_numpy(np.flatnonzero(held & (frame % 5 == 0)))
        assert len(self.val) == 1155 and not set(ep[self.train]).intersection(VAL)
        self.last = torch.tensor(last[ep], device=device)
        self.stats = {} if stats is None else stats
        for k in (OBS_STATE, ACTION):
            raw = torch.tensor(table[k].to_pylist(), dtype=torch.float32)
            if stats is None:
                part = raw[self.train]
                self.stats[k] = dict(
                    mean=part.mean(0).tolist(),
                    std=part.std(0, correction=0).tolist(),
                    q01=part.quantile(0.01, dim=0).tolist(),
                    q99=part.quantile(0.99, dim=0).tolist(),
                )
            st = {a: torch.tensor(v) for a, v in self.stats[k].items()}
            if policy.config.type == "smolvla":
                shift, scale = st["mean"], st["std"]
            else:
                shift, scale = (st["q99"] + st["q01"]) / 2, (st["q99"] - st["q01"]) / 2
            if not (scale > 0).all():
                raise ValueError(f"Degenerate scale for {k}")
            norm = (raw - shift) / scale
            if k == OBS_STATE:
                self.state = norm.to(device)
                ids, mask = tokens(policy, base, self.text, norm.numpy())
                self.ids, self.mask = ids.to(device), mask.to(device)
            else:
                self.action, self.raw = norm.to(device), raw.to(device)
                self.shift, self.scale, self.std = (
                    shift.to(device),
                    scale.to(device),
                    st["std"].to(device),
                )
        # CPU replay reads only the requested rows. A read-only memory map avoids
        # reserving Windows commit space for a writable copy of the entire video.
        rgb = np.load(cache / "rgb.npy", mmap_mode="c" if gpu_cache else "r")
        assert rgb.dtype == np.uint8 and rgb.shape == (2, len(ep), 192, 256, 3)
        self.rgb = torch.from_numpy(rgb).to(device) if gpu_cache else rgb
        self.offsets = torch.arange(50, device=device)

    def batch(self, rows):
        if isinstance(self.rgb, np.ndarray):
            images = torch.from_numpy(self.rgb[:, rows.cpu().numpy()]).to(rows.device)
        else:
            images = self.rgb[:, rows]
        images = images.float().div_(255).movedim(-1, -3)
        return {
            OBS_STATE: self.state[rows],
            OBS_LANGUAGE_TOKENS: self.ids[rows],
            OBS_LANGUAGE_ATTENTION_MASK: self.mask[rows],
            **dict(zip(CAMS, images.unbind(), strict=True)),
        }

    def targets(self, rows, n):
        ix = rows[:, None] + self.offsets[:n]
        last = self.last[rows, None]
        return ix.minimum(last), ix <= last

    def decode(self, y):
        return y.float() * self.scale + self.shift


def loss(policy, data, rows):
    x = data.batch(rows)
    idx, valid = data.targets(rows, 50)
    actions = policy.prepare_action({ACTION: data.action[idx]})
    text = (x[OBS_LANGUAGE_TOKENS], x[OBS_LANGUAGE_ATTENTION_MASK])
    if policy.config.type == "smolvla":
        losses = policy.model(*policy.prepare_images(x), *text, policy.prepare_state(x), actions)
    else:
        losses = policy.model(*policy._preprocess_images(x), *text, actions)
    # Average over valid rows and the six physical joints only.
    return (losses[:, :, :6] * valid.unsqueeze(-1)).sum() / (6 * valid.sum())


@torch.no_grad()
def predict(policy, data, rows, noise):
    policy.reset()
    y = policy.predict_action_chunk(data.batch(rows), noise=noise)
    if y.shape != (len(rows), 50, 6):
        raise ValueError(f"Unexpected output {y.shape}")
    return data.decode(y)
