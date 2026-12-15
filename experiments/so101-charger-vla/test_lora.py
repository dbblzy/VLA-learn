"""CPU checks for zero initialization, gradients and adapter round trips."""

import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from lora import LoRALinear, attach_lora, restore_layout


def tiny_policy(model):
    policy = nn.Module()
    policy.config = SimpleNamespace(type=model)
    policy.model = m = nn.Module()
    m.vision = nn.Linear(4, 4)
    m.action_in_proj = nn.Linear(4, 4)
    m.action_out_proj = nn.Linear(4, 4)
    if model == "smolvla":
        m.state_proj = nn.Linear(4, 4)
        m.action_time_mlp_in = nn.Linear(4, 4)
        m.action_time_mlp_out = nn.Linear(4, 4)
        m.vlm_with_expert = nn.Module()
        m.vlm_with_expert.lm_expert = expert = nn.Module()
    else:
        m.time_mlp_in = nn.Linear(4, 4)
        m.time_mlp_out = nn.Linear(4, 4)
        m.paligemma_with_expert = nn.Module()
        m.paligemma_with_expert.gemma_expert = nn.Module()
        m.paligemma_with_expert.gemma_expert.model = expert = nn.Module()
    expert.layers = nn.ModuleList([nn.Module()])
    expert.layers[0].self_attn = attn = nn.Module()
    attn.q_proj = nn.Linear(4, 4)
    attn.v_proj = nn.Linear(4, 4)
    attn.k_proj = nn.Linear(4, 4)
    return policy


class AdapterTest(unittest.TestCase):
    def test_linear(self):
        torch.manual_seed(42)
        x = torch.randn(3, 5, 4)
        layer = LoRALinear(nn.Linear(4, 7), rank=2, alpha=4)
        self.assertTrue(torch.equal(layer(x), layer.base(x)))
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNone(layer.base.bias.grad)
        self.assertGreater(layer.lora_B.grad.abs().sum().item(), 0)
        with torch.no_grad():
            layer.lora_B.normal_()
        merged = layer.weight + 2 * layer.lora_B @ layer.lora_A
        torch.testing.assert_close(layer(x), nn.functional.linear(x, merged, layer.base.bias))

    def test_layout_and_reload(self):
        for model, count in [("smolvla", 7), ("pi05", 6)]:
            with self.subTest(model=model):
                p = tiny_policy(model)
                original = copy.deepcopy(p)
                meta = {"lora": attach_lora(p, 2, 4)}
                self.assertEqual(len(meta["lora"]["targets"]), count)
                trainable = {k: v for k, v in p.named_parameters() if v.requires_grad}
                self.assertEqual(len(trainable), count * 2)
                self.assertTrue(all(k.endswith((".lora_A", ".lora_B")) for k in trainable))
                with torch.no_grad():
                    for value in trainable.values():
                        value.normal_()
                restore_layout(original, meta)
                missing, unexpected = original.load_state_dict(trainable, strict=False)
                self.assertFalse(unexpected)
                self.assertFalse(set(missing).intersection(trainable))
                x = torch.randn(2, 4)
                for target in meta["lora"]["targets"]:
                    torch.testing.assert_close(original.get_submodule(target)(x), p.get_submodule(target)(x))

    def test_bad_config(self):
        for rank, alpha in ((0, 2), (2, 0), (2, float("nan"))):
            with self.assertRaises(ValueError):
                attach_lora(tiny_policy("pi05"), rank, alpha)
        with self.assertRaises(ValueError):
            restore_layout(tiny_policy("pi05"), {"lora": {"rank": 2, "alpha": 4, "targets": []}})


if __name__ == "__main__":
    unittest.main()
