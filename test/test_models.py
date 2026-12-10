"""Offline HF parity on real tiny safetensors, including actual paged decode.

Run on CPU by default; DVLLM_TEST_DEVICE=mps selects the same cases on MPS.
No network access or gated checkpoint credentials are needed.
"""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    LlamaConfig,
    Qwen2Config,
    Qwen3Config,
)

from dvllm.layers.attention import Attention
from dvllm.utils.context import reset_context, set_context
from dvllm.utils.loader import load_model
from dvllm.utils.model_registry import create_model


def tiny_configs():
    common = dict(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    yield "qwen3", Qwen3Config(**common, head_dim=12, tie_word_embeddings=True)
    yield "qwen3_untied", Qwen3Config(**common, head_dim=8, tie_word_embeddings=False)
    yield "qwen2", Qwen2Config(**common, tie_word_embeddings=True)
    yield "qwen2_untied", Qwen2Config(**common, tie_word_embeddings=False)
    yield "llama", LlamaConfig(**common, tie_word_embeddings=False)
    yield "llama3_scaled", LlamaConfig(
        **common,
        tie_word_embeddings=True,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 16,
        },
    )
    yield "llama_linear", LlamaConfig(
        **common, rope_scaling={"rope_type": "linear", "factor": 2.0}
    )
    yield "qwen2_window", Qwen2Config(
        **common, use_sliding_window=True, sliding_window=4, max_window_layers=1
    )


class ModelParity(unittest.TestCase):
    device = os.environ.get("DVLLM_TEST_DEVICE", "cpu")

    def tearDown(self):
        reset_context()

    def assert_logits(self, actual, expected):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=2e-4, atol=3e-5)

    def exercise(self, config, sharded=False):
        torch.manual_seed(17)
        hf = (
            AutoModelForCausalLM.from_config(config, attn_implementation="eager")
            .float()
            .eval()
        )
        # Nonzero biases make missing projections observable in the parity test.
        with torch.no_grad():
            for name, param in hf.named_parameters():
                if name.endswith(".bias"):
                    param.uniform_(-0.15, 0.15)
        with tempfile.TemporaryDirectory() as directory:
            hf.save_pretrained(
                directory,
                safe_serialization=True,
                max_shard_size="10KB" if sharded else "5GB",
            )
            loaded_config = AutoConfig.from_pretrained(directory, local_files_only=True)
            model = create_model(loaded_config).float().to(self.device).eval()
            load_model(model, directory, device=torch.device(self.device))
        hf = hf.to(self.device)
        head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        # Non-contiguous/reversed physical block IDs prevent accidental linear
        # reads from passing. Both prompts and subsequent decode cross blocks.
        block_size = 4
        tables = torch.tensor(
            [[5, 1, 7, 3, 9, 0, 11], [4, 8, 2, 6, 10, 12, 13]],
            device=self.device,
            dtype=torch.int32,
        )
        for module in model.modules():
            if isinstance(module, Attention):
                shape = (14, block_size, config.num_key_value_heads, head_dim)
                module.k_cache = torch.full(shape, float("nan"), device=self.device)
                module.v_cache = torch.full(shape, float("nan"), device=self.device)
        tokens = [
            torch.randint(3, config.vocab_size, (19,), device=self.device),
            torch.randint(3, config.vocab_size, (7,), device=self.device),
        ]

        def slots_for(seq, positions):
            return [
                int(tables[seq, p // block_size]) * block_size + p % block_size
                for p in positions
            ]

        cu = torch.tensor([0, 19, 26], dtype=torch.int32, device=self.device)
        slots = torch.tensor(
            slots_for(0, range(19)) + slots_for(1, range(7)),
            device=self.device,
            dtype=torch.int32,
        )
        set_context(
            True,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=19,
            max_seqlen_k=19,
            slot_mapping=slots,
            block_tables=tables,
        )
        with torch.inference_mode():
            hidden = model(
                torch.cat(tokens),
                torch.cat(
                    [
                        torch.arange(19, device=self.device),
                        torch.arange(7, device=self.device),
                    ]
                ),
            )
            logits = model.compute_logits(hidden, all_tokens=True)
            self.assertEqual(logits.shape, (26, config.vocab_size))
            for i, (start, end) in enumerate(((0, 19), (19, 26))):
                expected = hf(tokens[i].unsqueeze(0), use_cache=False).logits[0]
                self.assert_logits(logits[start:end], expected)
            selected = model.compute_logits(hidden, indices=cu[1:].long() - 1)
            self.assert_logits(selected, logits[[18, 25]])
            # Rebuild from a cached prefix, then compare suffix-only prefill.
            # Empty future cache slots expose reads beyond the causal history.
            for module in model.modules():
                if isinstance(module, Attention):
                    module.k_cache.fill_(float("nan"))
                    module.v_cache.fill_(float("nan"))
            prefix_cu = torch.tensor([0, 4, 8], device=self.device, dtype=torch.int32)
            set_context(
                True,
                cu_seqlens_q=prefix_cu,
                cu_seqlens_k=prefix_cu,
                max_seqlen_q=4,
                max_seqlen_k=4,
                block_tables=tables,
                slot_mapping=torch.tensor(
                    slots_for(0, range(4)) + slots_for(1, range(4)),
                    device=self.device,
                    dtype=torch.int32,
                ),
            )
            model(
                torch.cat([t[:4] for t in tokens]),
                torch.arange(4, device=self.device).repeat(2),
            )
            suffix_cu = torch.tensor([0, 15, 18], device=self.device, dtype=torch.int32)
            set_context(
                True,
                cu_seqlens_q=suffix_cu,
                cu_seqlens_k=cu,
                max_seqlen_q=15,
                max_seqlen_k=19,
                block_tables=tables,
                slot_mapping=torch.tensor(
                    slots_for(0, range(4, 19)) + slots_for(1, range(4, 7)),
                    device=self.device,
                    dtype=torch.int32,
                ),
            )
            suffix_hidden = model(
                torch.cat([t[4:] for t in tokens]),
                torch.cat(
                    [torch.arange(4, len(t), device=self.device) for t in tokens]
                ),
            )
            suffix_logits = model.compute_logits(suffix_hidden, all_tokens=True)
            self.assert_logits(suffix_logits, torch.cat([logits[4:19], logits[23:26]]))
            # Four iterations include a decode write at a new physical block.
            for step in range(4):
                new_tokens = [
                    torch.tensor([5 + step], device=self.device),
                    torch.tensor([21 + step], device=self.device),
                ]
                lengths = [len(t) for t in tokens]
                tokens = [torch.cat((old, new)) for old, new in zip(tokens, new_tokens)]
                slots = torch.tensor(
                    [slots_for(i, [lengths[i]])[0] for i in range(2)],
                    device=self.device,
                    dtype=torch.int32,
                )
                set_context(
                    False,
                    slot_mapping=slots,
                    block_tables=tables,
                    context_lens=torch.tensor(
                        [len(t) for t in tokens], device=self.device, dtype=torch.int32
                    ),
                )
                hidden = model(
                    torch.cat(new_tokens), torch.tensor(lengths, device=self.device)
                )
                decoded = model.compute_logits(hidden, all_tokens=True)
                self.assertEqual(decoded.shape, (2, config.vocab_size))
                for i in range(2):
                    self.assert_logits(
                        decoded[i],
                        hf(tokens[i].unsqueeze(0), use_cache=False).logits[0, -1],
                    )

    def test_hf_prefill_and_paged_decode(self):
        for name, config in tiny_configs():
            with self.subTest(architecture=name, device=self.device):
                self.exercise(config, sharded=name in {"qwen3", "qwen2", "qwen2_window"})

    def test_legacy_logits_remain_single_sequence_compatible(self):
        for name, config in tiny_configs():
            model = create_model(config)
            # Qwen3's embedding is uninitialized until a checkpoint is loaded.
            torch.nn.init.normal_(model.lm_head.weight)
            hidden = torch.randn(1, 5, config.hidden_size)
            set_context(True)
            logits = model.compute_logits(hidden)
            self.assertEqual(logits.numel(), config.vocab_size)
            self.assert_logits(
                logits.reshape(-1),
                model.compute_logits(hidden, indices=torch.tensor([4]))[0],
            )
            set_context(False)
            self.assertEqual(
                model.compute_logits(hidden).shape, (1, 5, config.vocab_size)
            )


class StrictLoading(unittest.TestCase):
    def checkpoint(self, directory, config_type=Qwen2Config):
        config = config_type(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
            tie_word_embeddings=True,
        )
        hf = AutoModelForCausalLM.from_config(config)
        hf.save_pretrained(directory, safe_serialization=True)
        return config, load_file(str(Path(directory) / "model.safetensors"))

    def test_missing_unexpected_and_shape_mismatches_fail(self):
        for failure in (
            "missing",
            "unexpected",
            "shape",
            "qwen_bias_missing",
            "integer",
        ):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
            ):
                config, weights = self.checkpoint(directory)
                name = "model.layers.0.self_attn.o_proj.weight"
                if failure == "missing":
                    del weights[name]
                elif failure == "unexpected":
                    weights["made_up.weight"] = torch.zeros(1)
                elif failure == "shape":
                    weights[name] = torch.cat((weights[name], weights[name]), 1)
                elif failure == "qwen_bias_missing":
                    del weights["model.layers.0.self_attn.q_proj.bias"]
                else:
                    weights[name] = weights[name].to(torch.int8)
                save_file(weights, str(Path(directory) / "model.safetensors"))
                with self.assertRaisesRegex(
                    ValueError, "Missing|Unexpected|shape mismatch|non-floating"
                ):
                    load_model(create_model(config), directory)

    def test_tied_alias_is_complete_but_conflicts_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            config, weights = self.checkpoint(directory)
            embedding = weights.pop("model.embed_tokens.weight")
            weights["lm_head.weight"] = embedding
            save_file(weights, str(Path(directory) / "model.safetensors"))
            model = create_model(config)
            load_model(model, directory)
            torch.testing.assert_close(model.model.embed_tokens.weight, embedding)
            weights["model.embed_tokens.weight"] = embedding + 1
            save_file(weights, str(Path(directory) / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "Conflicting tied"):
                load_model(create_model(config), directory)

    def test_empty_duplicate_and_bad_index_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No safetensors"):
                load_model(create_model(next(tiny_configs())[1]), directory)
            config, weights = self.checkpoint(directory)
            save_file(weights, str(Path(directory) / "duplicate.safetensors"))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_model(create_model(config), directory)
            (Path(directory) / "duplicate.safetensors").unlink()
            (Path(directory) / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"missing": "absent.safetensors"}})
            )
            with self.assertRaisesRegex(ValueError, "Missing safetensors shard"):
                load_model(create_model(config), directory)


    def test_hub_cache_symlinked_shards_load(self):
        # A hub-cache snapshot holds symlinks into a sibling blobs directory.
        with tempfile.TemporaryDirectory() as directory:
            blobs, snapshot = Path(directory, "blobs"), Path(directory, "snapshot")
            blobs.mkdir()
            snapshot.mkdir()
            config, weights = self.checkpoint(blobs)
            (blobs / "model.safetensors").unlink()
            weight_map = {}
            for i, (name, weight) in enumerate(weights.items()):
                shard = f"model-{i}.safetensors"
                save_file({name: weight}, str(blobs / f"blob{i}"))
                (snapshot / shard).symlink_to(blobs / f"blob{i}")
                weight_map[name] = shard
            index = snapshot / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": weight_map}))
            model = create_model(config)
            load_model(model, snapshot)
            torch.testing.assert_close(
                model.model.embed_tokens.weight, weights["model.embed_tokens.weight"]
            )
            for outside in ("../blobs/blob0", str(blobs / "blob0"), ".."):
                with self.subTest(outside=outside):
                    index.write_text(
                        json.dumps({"weight_map": dict.fromkeys(weight_map, outside)})
                    )
                    with self.assertRaisesRegex(ValueError, "inside the checkpoint"):
                        load_model(create_model(config), snapshot)

    def test_only_valid_legacy_llama_inv_freq_is_ignored(self):
        legacy = "model.layers.0.self_attn.rotary_emb.inv_freq"
        with tempfile.TemporaryDirectory() as directory:
            config, weights = self.checkpoint(directory, LlamaConfig)
            file = str(Path(directory) / "model.safetensors")
            model = create_model(config)
            derived = model.model.rotary_emb.inv_freq.clone()
            # Older weights can store the floating-point buffer, but it does
            # not replace the runtime model's config-derived frequencies.
            save_file({**weights, legacy: derived.to(torch.float16)}, file)
            load_model(model, directory)
            torch.testing.assert_close(model.model.rotary_emb.inv_freq, derived)
            for name, value, error in (
                (legacy + "_extra", derived, "Unexpected"),
                ("model.rotary_emb.inv_freq", derived, "Unexpected"),
                (legacy.replace("layers.0", "layers.99"), derived, "Unexpected"),
                (legacy.replace("layers.0", "layers.00"), derived, "Unexpected"),
                (legacy, derived.unsqueeze(0), "shape mismatch"),
                (legacy, derived.to(torch.int64), "non-floating"),
            ):
                with self.subTest(name=name, shape=value.shape, dtype=value.dtype):
                    save_file({**weights, name: value}, file)
                    with self.assertRaisesRegex(ValueError, error):
                        load_model(create_model(config), directory)

    def test_qwen2_rejects_legacy_llama_inv_freq(self):
        with tempfile.TemporaryDirectory() as directory:
            config, weights = self.checkpoint(directory)
            file = str(Path(directory) / "model.safetensors")
            for layer, dtype in ((0, torch.float32), (99, torch.int64)):
                name = f"model.layers.{layer}.self_attn.rotary_emb.inv_freq"
                with self.subTest(name=name, dtype=dtype):
                    save_file({**weights, name: torch.ones(4, dtype=dtype)}, file)
                    with self.assertRaisesRegex(ValueError, "Unexpected"):
                        load_model(create_model(config), directory)


class StartupRestoration(unittest.TestCase):
    def test_bad_architecture_and_missing_weights_restore_torch_defaults(self):
        from dvllm.engine.run_model import RunModel

        original_dtype = torch.get_default_dtype()
        original_device = torch.get_default_device()
        supported = next(tiny_configs())[1]
        supported.dtype = torch.float64
        unsupported = SimpleNamespace(model_type="qwen3_5", torch_dtype=torch.float64)
        with tempfile.TemporaryDirectory() as directory:
            for hf_config in (unsupported, supported):
                config = SimpleNamespace(
                    hf_config=hf_config,
                    kvcache_block_size=4,
                    enforce_eager=True,
                    tensor_parallel_size=1,
                    device_type="cpu",
                    model=directory,
                )
                with self.assertRaises(ValueError):
                    RunModel(config, 0, None)
                self.assertEqual(torch.get_default_dtype(), original_dtype)
                self.assertEqual(torch.get_default_device(), original_device)


class Registry(unittest.TestCase):
    def test_explicit_unsupported_architectures(self):
        for model_type in (
            "qwen3_5", "qwen3_next", "qwen3_moe", "gemma3", "gemma3_text", "unknown"
        ):
            with (
                self.subTest(model_type=model_type),
                self.assertRaisesRegex(ValueError, "Unsupported model_type"),
            ):
                create_model(SimpleNamespace(model_type=model_type))
        config = next(tiny_configs())[1]
        config.quantization_config = {"quant_method": "gptq"}
        with self.assertRaisesRegex(ValueError, "Quantized"):
            create_model(config)

    def test_qwen3_rejects_non_silu_activation(self):
        _, config = next(tiny_configs())
        self.assertEqual(config.hidden_act, "silu")
        self.assertEqual(len(create_model(config).layers), config.num_hidden_layers)
        config.hidden_act = "gelu"
        with self.assertRaisesRegex(ValueError, "Qwen3.*hidden_act.*gelu"):
            create_model(config)

    def test_other_dense_families_allow_gelu(self):
        for name, config in tiny_configs():
            if name in {"qwen2", "llama"}:
                with self.subTest(model_type=name):
                    config.hidden_act = "gelu"
                    self.assertEqual(len(create_model(config).layers), config.num_hidden_layers)

    def test_qwen3_sliding_layers_are_rejected(self):
        for options in (
            {"max_window_layers": 1},
            {"layer_types": ["full_attention", "sliding_attention", "full_attention"]},
        ):
            with self.subTest(options=options):
                config = Qwen3Config(
                    vocab_size=97, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=8, use_sliding_window=True, sliding_window=4, **options,
                )
                self.assertIn("sliding_attention", config.layer_types)
                with self.assertRaisesRegex(ValueError, "Qwen3 sliding-window"):
                    create_model(config)

    def test_qwen3_full_attention_allows_unused_window_fields(self):
        for options in (
            {"use_sliding_window": False, "max_window_layers": 1},
            {"use_sliding_window": True, "max_window_layers": 3},
            {"use_sliding_window": True, "layer_types": ["full_attention"] * 3},
        ):
            with self.subTest(options=options):
                config = Qwen3Config(
                    vocab_size=97, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=8, sliding_window=4, **options,
                )
                self.assertEqual(config.layer_types, ["full_attention"] * 3)
                self.assertEqual(len(create_model(config).layers), 3)

    def test_qwen3_larger_config_shapes_without_weight_allocation(self):
        # Public dense profiles; this is shape compatibility, not real-weight
        # certification or a claim that the checkpoint fits this machine.
        for hidden, intermediate, layers, q_heads, kv_heads in (
            (2048, 6144, 28, 16, 8),
            (2560, 9728, 36, 32, 8),
        ):
            config = Qwen3Config(
                vocab_size=151936,
                hidden_size=hidden,
                intermediate_size=intermediate,
                num_hidden_layers=layers,
                num_attention_heads=q_heads,
                num_key_value_heads=kv_heads,
                head_dim=128,
                max_position_embeddings=40960,
            )
            with torch.device("meta"):
                model = create_model(config)
            self.assertEqual(
                model.layers[0].qkv_proj.weight.shape,
                ((q_heads + 2 * kv_heads) * 128, hidden),
            )
            self.assertEqual(
                model.layers[0].o_proj.weight.shape, (hidden, q_heads * 128)
            )


if __name__ == "__main__":
    unittest.main()
