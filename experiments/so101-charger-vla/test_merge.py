"""CPU tests for exporting the two SO-101 checkpoint formats."""

import unittest

import torch
from torch import nn

from lora import LoRALinear
from merge import merge_weights


class MergeTest(unittest.TestCase):
    def test_pi05_replaces_expert_only(self):
        state = {"action.bias": torch.ones(3), "frozen": torch.ones(1)}
        update = {"model.action.bias": torch.arange(3).float()}
        n = merge_weights(state, update, dict(model="pi05", trainable=3, lora=None))
        self.assertEqual(n, 1)
        torch.testing.assert_close(state["action.bias"], update["model.action.bias"])
        torch.testing.assert_close(state["frozen"], torch.ones(1))

    def test_smolvla_folds_adapters(self):
        torch.manual_seed(42)
        module = LoRALinear(nn.Linear(7, 4), rank=2, alpha=5)
        with torch.no_grad():
            module.lora_B.normal_()
        x = torch.randn(1, 50, 7)
        state = {"model.layer.weight": module.weight}
        cfg = dict(rank=2, alpha=5, targets=["model.layer"])
        meta = dict(model="smolvla", trainable=22, lora=cfg)
        updates = {"model.layer.lora_A": module.lora_A, "model.layer.lora_B": module.lora_B}
        self.assertEqual(merge_weights(state, updates, meta), 1)
        out = nn.functional.linear(x, state["model.layer.weight"], module.base.bias)
        torch.testing.assert_close(out, module(x))
        state = {"model.layer.weight": module.weight.bfloat16()}
        merge_weights(state, updates, meta)
        self.assertEqual(state["model.layer.weight"].dtype, torch.bfloat16)
        cfg["targets"].append("model.layer")
        with self.assertRaises(ValueError):
            merge_weights(state, updates, meta)

    def test_rejects_corrupt_checkpoint(self):
        for value in (torch.ones(3, 1), torch.full((3,), torch.nan), torch.ones(2)):
            with self.assertRaises(ValueError):
                merge_weights({"q": torch.ones(3)}, {"model.q": value}, dict(model="pi05", trainable=3))


if __name__ == "__main__":
    unittest.main()
