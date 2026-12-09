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
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    Gemma3TextConfig,
    GenerationConfig,
    LlamaConfig,
    Qwen2Config,
    Qwen3Config,
)

from dvllm.layers.attention import Attention
from dvllm.models.dense import WindowAttention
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
    yield "gemma3_text", Gemma3TextConfig(
        **common,
        head_dim=8,
        query_pre_attn_scalar=16,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        final_logit_softcapping=3.0,
        tie_word_embeddings=True,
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
        # HF initializes biases and Gemma norm offsets to zero. Nonzero values
        # make these architectural differences observable in the parity test.
        with torch.no_grad():
            for name, param in hf.named_parameters():
                if name.endswith(".bias") or (
                    config.model_type == "gemma3_text" and "norm" in name
                ):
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
                self.exercise(config, sharded=name in {"qwen3", "qwen2", "gemma3_text"})

    def test_window_softcap_matches_explicit_reference(self):
        torch.manual_seed(5)
        q = torch.randn(9, 4, 8, device=self.device) * 3
        k = torch.randn(9, 2, 8, device=self.device) * 3
        v = torch.randn(9, 2, 8, device=self.device)
        attention = WindowAttention(4, 8, 0.25, 2, window=4, softcap=1.5)
        set_context(True)
        actual = attention(q, k, v)
        scores = torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(2, 1)) * 0.25
        scores = scores.div(1.5).tanh().mul(1.5)
        delta = (
            torch.arange(9, device=self.device)[:, None]
            - torch.arange(9, device=self.device)[None, :]
        )
        scores.masked_fill_(~((delta >= 0) & (delta < 4)), -torch.inf)
        expected = torch.einsum(
            "hqk,khd->qhd", scores.softmax(-1), v.repeat_interleave(2, 1)
        )
        self.assert_logits(actual, expected)

    def test_window_attention_scale_ignores_earlier_calls(self):
        # On MPS, SDPA reuses the first scale it saw for a given set of shapes.
        # Two models in one process (Gemma's scale, then Llama's) exposed it.
        torch.manual_seed(5)
        q = torch.randn(9, 4, 8, device=self.device) * 3
        k = torch.randn(9, 2, 8, device=self.device) * 3
        v = torch.randn(9, 2, 8, device=self.device)
        keys, values = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
        position = torch.arange(9, device=self.device)
        delta = position[:, None] - position[None, :]
        blocked = ~((delta >= 0) & (delta < 4))
        set_context(True)
        for scale in (0.25, 0.5, 8**-0.5):
            with self.subTest(scale=scale, device=self.device):
                actual = WindowAttention(4, 8, scale, 2, window=4)(q, k, v)
                scores = torch.einsum("qhd,khd->hqk", q, keys) * scale
                probs = scores.masked_fill(blocked, -torch.inf).softmax(-1)
                self.assert_logits(actual, torch.einsum("hqk,khd->qhd", probs, values))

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
    def checkpoint(self, directory):
        config = Qwen2Config(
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


    def test_indexed_hub_snapshot_loads_only_local_or_repo_blobs(self):
        def write_index(entries):
            index.write_text(json.dumps({"weight_map": entries}))

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "models--example--tiny"
            blobs = repo / "blobs"
            snapshot = repo / "snapshots" / ("a" * 40)
            blobs.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            config, weights = self.checkpoint(snapshot)
            (snapshot / "model.safetensors").unlink()
            keys = sorted(weights)
            filenames = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
            index = snapshot / "model.safetensors.index.json"
            weight_map = {}
            for i, shard in enumerate(filenames):
                tensors = {key: weights[key] for key in keys[i::2]}
                weight_map.update(dict.fromkeys(tensors, shard))
                blob = f"blob-{i}"
                save_file(tensors, str(blobs / blob))
                (snapshot / shard).symlink_to(Path("../../blobs") / blob)
            write_index(weight_map)
            model = create_model(config)
            load_model(model, snapshot)
            torch.testing.assert_close(
                model.model.embed_tokens.weight, weights["model.embed_tokens.weight"]
            )

            for name in (str(blobs / "blob-0"), "../../blobs/blob-0", ".."):
                with self.subTest(name=name):
                    write_index(dict.fromkeys(keys, name))
                    with self.assertRaisesRegex(ValueError, "Safetensors index"):
                        load_model(create_model(config), snapshot)

            write_index(weight_map)
            shard = snapshot / filenames[0]
            shard.unlink()
            outside = Path(directory) / "outside.safetensors"
            (blobs / "blob-0").rename(outside)
            shard.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "Safetensors index"):
                load_model(create_model(config), snapshot)


class StartupRestoration(unittest.TestCase):
    def test_tensor_parallel_rejected_before_config_loading_or_spawn(self):
        from dvllm.engine.llm_engine import LLMEngine

        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "dvllm.config.AutoConfig.from_pretrained",
                side_effect=AssertionError("configuration loaded before rank validation"),
            ) as load_config,
            patch("dvllm.engine.llm_engine.mp.get_context") as get_context,
            patch("dvllm.engine.llm_engine.RunModel") as run_model,
        ):
            for device in ("cpu", "mps", "cuda", "auto"):
                with self.subTest(device=device):
                    with self.assertRaisesRegex(ValueError, "tensor_parallel_size=1"):
                        LLMEngine(directory, device_type=device, tensor_parallel_size=2)
            load_config.assert_not_called()
            get_context.assert_not_called()
            run_model.assert_not_called()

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


class GenerationEOS(unittest.TestCase):
    def test_zero_generation_config_eos_stops_for_scalar_and_list(self):
        from dvllm.engine.llm_engine import LLMEngine
        from dvllm.sparams import SParams

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("dvllm.engine.llm_engine.RunModel") as run_model,
            patch("dvllm.engine.llm_engine.AutoTokenizer.from_pretrained") as load_tokenizer,
            patch("dvllm.engine.llm_engine.atexit.register"),
        ):
            next(tiny_configs())[1].save_pretrained(directory)
            load_tokenizer.return_value.eos_token_id = 2
            run_model.return_value.call.return_value = [0]
            for eos in (0, [0]):
                with self.subTest(eos=eos):
                    GenerationConfig(eos_token_id=eos).save_pretrained(directory)
                    engine = LLMEngine(directory, device_type="cpu", num_kvcache_blocks=1)
                    try:
                        [output] = engine.generate(
                            [[7]], SParams(max_tokens=3), use_tqdm=False
                        )
                        self.assertEqual(output["token_ids"], [0])
                    finally:
                        engine.exit()


class Registry(unittest.TestCase):
    def test_explicit_unsupported_architectures(self):
        for model_type in ("qwen3_5", "qwen3_next", "qwen3_moe", "gemma3", "unknown"):
            with (
                self.subTest(model_type=model_type),
                self.assertRaisesRegex(ValueError, "Unsupported model_type"),
            ):
                create_model(SimpleNamespace(model_type=model_type))
        config = next(tiny_configs())[1]
        config.quantization_config = {"quant_method": "gptq"}
        with self.assertRaisesRegex(ValueError, "Quantized"):
            create_model(config)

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
