"""Independent checks of packed bytes, quantization error and dense execution."""

import copy
import os
from unittest.mock import patch
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from dvllm.layers.quantization import PackedLinear, quantize_model


def reference_weight(layer):
    # Deliberately unpack scalar bytes independently of dequantize().
    raw = layer.codes.cpu().tolist()
    if layer.bits == 4:
        raw = [value for byte in raw for value in (byte % 16 - 8, byte // 16 - 8)]
    values = torch.empty(layer.out_features, layer.in_features)
    for row in range(layer.out_features):
        for col in range(layer.in_features):
            index = row * layer.groups * layer.group_size + col
            values[row, col] = (
                raw[index] * layer.scales[row, col // layer.group_size].cpu()
            )
    return values


class QuantizationTests(unittest.TestCase):
    def test_exact_bytes_and_zero_group(self):
        linear = nn.Linear(3, 1, bias=False)
        linear.weight.data.copy_(torch.tensor([[-7.0, 0.0, 7.0]]))
        packed = PackedLinear.from_linear(linear, bits=4, group_size=3)
        self.assertEqual(packed.codes.tolist(), [0x81, 0x8F])
        torch.testing.assert_close(packed.dequantize(), linear.weight)
        linear.weight.data.zero_()
        for bits in (4, 8):
            packed = PackedLinear.from_linear(linear, bits=bits, group_size=2)
            self.assertTrue(torch.isfinite(packed.scales).all())
            torch.testing.assert_close(packed.dequantize(), linear.weight)

    def test_reconstruction_bound_and_reference_output(self):
        torch.manual_seed(12)
        for bits in (4, 8):
            for shape in ((3, 5), (1, 1), (7, 9)):
                for group in (1, 3, 64):
                    with self.subTest(bits=bits, shape=shape, group=group):
                        linear = nn.Linear(shape[1], shape[0])
                        packed = PackedLinear.from_linear(linear, bits, group)
                        reference = reference_weight(packed)
                        torch.testing.assert_close(packed.dequantize(), reference)
                        error = (reference - linear.weight).abs()
                        bounds = (
                            packed.scales.repeat_interleave(group, dim=1)[:, : shape[1]]
                            / 2
                        )
                        self.assertTrue(torch.all(error <= bounds + 1e-7))
                        inputs = torch.randn(2, 4, shape[1])
                        torch.testing.assert_close(
                            packed(inputs), F.linear(inputs, reference, linear.bias)
                        )

    def test_buffers_round_trip_dtype_and_size(self):
        linear = nn.Linear(128, 64)
        for bits in (4, 8):
            packed = PackedLinear.from_linear(linear, bits, 64)
            self.assertEqual(list(packed.parameters()), [])
            storage = sum(t.numel() * t.element_size() for t in packed.buffers())
            self.assertLess(
                storage, linear.weight.numel() * linear.weight.element_size()
            )
            restored = PackedLinear(128, 64, bits, 64, bias=True)
            restored.load_state_dict(copy.deepcopy(packed.state_dict()))
            inputs = torch.randn(2, 128)
            torch.testing.assert_close(packed(inputs), restored(inputs))
            restored = restored.to(dtype=torch.float64)
            self.assertEqual(
                restored.codes.dtype, torch.int8 if bits == 8 else torch.uint8
            )
            self.assertEqual(restored(inputs.double()).dtype, torch.float64)
            bad = PackedLinear(128, 64, bits, 32, bias=True)
            with self.assertRaises((ValueError, RuntimeError)):
                bad.load_state_dict(packed.state_dict())

    def test_model_excludes_heads_aliases_and_custom_linears(self):
        class CustomLinear(nn.Linear):
            pass

        model = nn.Module()
        model.embedding = nn.Embedding(11, 5)
        model.lm_head = nn.Linear(5, 11, bias=False)
        model.lm_head.weight = model.embedding.weight
        model.layers = nn.Sequential(nn.Linear(5, 7), nn.Linear(7, 5))
        model.shared = nn.Linear(5, 5)
        model.alias = nn.Linear(5, 5)
        model.alias.weight = nn.Parameter(model.shared.weight.detach().view(5, 5))
        model.custom = CustomLinear(5, 5)
        model.eval()
        head = model.lm_head.weight
        self.assertEqual(quantize_model(model, 4, 3), 2)
        self.assertIs(model.lm_head.weight, head)
        self.assertIs(model.embedding.weight, head)
        self.assertIs(type(model.shared), nn.Linear)
        self.assertIs(type(model.alias), nn.Linear)
        self.assertIs(type(model.custom), CustomLinear)
        self.assertFalse(model.layers[0].training)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            quantize_model(model)

    def test_duplicate_weight_registration_on_one_module_is_excluded(self):
        model = nn.Module()
        model.shared = nn.Linear(3, 2)
        model.shared.register_parameter("alias", model.shared.weight)
        model.eligible = nn.Linear(3, 2)
        weight = model.shared.weight
        self.assertEqual(quantize_model(model), 1)
        self.assertIsInstance(model.eligible, PackedLinear)
        self.assertIs(model.shared.weight, weight)
        self.assertIs(model.shared.alias, weight)
        self.assertIn("shared.weight", model.state_dict())
        self.assertIn("shared.alias", model.state_dict())

    def test_module_and_ancestor_aliases_preserved(self):
        model = nn.Module()
        model.nested = nn.Module()
        model.nested.layers = nn.ModuleList([nn.Linear(5, 7)])
        model.layers = model.nested.layers
        model.other = model.layers[0]
        self.assertEqual(quantize_model(model, 4, 3), 1)
        self.assertIs(model.layers, model.nested.layers)
        self.assertIs(model.layers[0], model.other)
        self.assertIsInstance(model.other, PackedLinear)

    def test_real_qwen3_module_aliases(self):
        from transformers import Qwen3Config
        from dvllm.models.qwen3_v2 import Qwen3ForCausalLM_V2

        config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
        model = Qwen3ForCausalLM_V2(config)
        # The real loader initializes weights before packing.
        for parameter in model.parameters():
            nn.init.uniform_(parameter, -0.1, 0.1)
        self.assertEqual(quantize_model(model, 8, 3), 5)
        self.assertIs(model.layers, model.model.layers)
        self.assertIs(model.layers[0].qkv_proj, model.model.layers[0].qkv_proj)
        self.assertIsInstance(model.layers[0].qkv_proj, PackedLinear)
        self.assertFalse(isinstance(model.lm_head, PackedLinear))

    @unittest.skipUnless(os.environ.get("SLC_TEST_MPS") == "1", "opt-in MPS check")
    def test_mps_packing_and_execution(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS unavailable")
        torch.manual_seed(7)
        for bits in (4, 8):
            for dtype in (torch.float32, torch.bfloat16):
                linear = nn.Linear(9, 7).to(dtype=dtype)
                packed = PackedLinear.from_linear(linear, bits, 3)
                reference = reference_weight(packed).to(dtype)
                inputs = torch.randn(2, 9, dtype=dtype)
                expected = F.linear(inputs, reference, linear.bias)
                moved = packed.to("mps")
                actual = moved(inputs.to("mps")).cpu()
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.005)
                on_device = PackedLinear.from_linear(linear.to("mps"), bits, 3)
                torch.testing.assert_close(on_device(inputs.to("mps")).cpu(), actual)
                self.assertEqual(on_device.codes.device.type, "mps")

    def test_config_and_cli_validate_before_loading(self):
        from dvllm.config import Config
        from dvllm.server.cli import parse_args

        for options in (
            {"weight_bits": 3},
            {"weight_bits": True},
            {"weight_group_size": 0},
            {"weight_group_size": 1.5},
            {"weight_bits": 4, "tensor_parallel_size": 2},
            {"weight_bits": 8, "device_type": "cuda"},
        ):
            with patch("dvllm.config.AutoConfig.from_pretrained") as load:
                with self.assertRaises(ValueError):
                    Config("/does/not/exist", **options)
                load.assert_not_called()
        options = parse_args(
            ["--model", "/unused", "--weight-bits", "4", "--weight-group-size", "3"]
        )
        self.assertEqual((options.weight_bits, options.weight_group_size), (4, 3))

    def test_float64_weights_must_remain_finite_in_float32(self):
        linear = nn.Linear(3, 1, bias=False, dtype=torch.float64)
        nn.init.constant_(linear.weight, 1e40)
        self.assertTrue(torch.isfinite(linear.weight).all())
        for bits in (4, 8):
            with self.subTest(bits=bits):
                with self.assertRaisesRegex(ValueError, "float32"):
                    PackedLinear.from_linear(linear, bits, group_size=3)
        nn.init.constant_(linear.weight, 1.0)
        inputs = torch.ones(1, 3, dtype=torch.float64)
        for bits in (4, 8):
            packed = PackedLinear.from_linear(linear, bits, group_size=3)
            torch.testing.assert_close(packed(inputs), linear(inputs))

    def test_overflow_in_float32_reconstruction_is_rejected(self):
        linear = nn.Linear(1, 1, bias=False, dtype=torch.float32)
        nn.init.constant_(linear.weight, torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError, "reconstruct.*float32"):
            PackedLinear.from_linear(linear, bits=8, group_size=1)

    def test_invalid_options_and_nonfinite(self):
        for bits, group in ((0, 64), (3, 64), (True, 64), (4, 0), (8, -1), (8, 1.5)):
            with self.assertRaises(ValueError):
                PackedLinear(5, 3, bits, group)
        linear = nn.Linear(3, 2)
        linear.weight.data[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            PackedLinear.from_linear(linear)


if __name__ == "__main__":
    unittest.main()
