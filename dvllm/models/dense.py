"""Readable dense decoder families with HF parameter names and paged attention."""

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from dvllm.layers.attention import Attention
from dvllm.utils.context import get_context


class ModelRMSNorm(nn.Module):
    def __init__(self, size, eps, gemma=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size) if gemma else torch.ones(size))
        self.eps = eps
        self.gemma = gemma

    def forward(self, x):
        norm = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        if self.gemma:
            return (norm * (1 + self.weight.float())).to(x.dtype)
        return norm.to(x.dtype) * self.weight


class ModelRotaryEmbedding(nn.Module):
    """Compute only requested positions; never allocate a context-length RoPE table."""

    def __init__(self, config, local=False):
        super().__init__()
        config = copy.deepcopy(config)
        if local:
            config.rope_theta = config.rope_local_base_freq
            config.rope_scaling = None
        scaling = getattr(config, "rope_scaling", None) or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        # Dynamic/YaRN/LongRoPE need separate cache and long-context parity gates.
        if rope_type not in {"default", "linear", "llama3"}:
            raise ValueError(
                f"Unsupported RoPE type {rope_type!r}; supported: default, linear, llama3"
            )
        inv_freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](
            config, device="cpu"
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions, q, k):
        freq = positions.reshape(-1, 1).float() * self.inv_freq.float().unsqueeze(0)
        angles = torch.cat((freq, freq), dim=-1)
        cos = (angles.cos() * self.attention_scaling).to(q.dtype).unsqueeze(1)
        sin = (angles.sin() * self.attention_scaling).to(q.dtype).unsqueeze(1)

        def rotate(x):
            left, right = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-right, left), dim=-1) * sin

        return rotate(q), rotate(k)


class WindowAttention(Attention):
    """Paged causal attention with local windows and optional score softcapping.

    Uses the same SDPA path on CPU/MPS/CUDA, since the base Flash path does
    not apply these architecture-specific masks. Query chunking bounds the
    temporary attention matrix, including when score softcapping is requested.
    """

    def __init__(self, *args, window=None, softcap=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window
        self.softcap = softcap

    def _attend(self, q, k, v, query_start):
        q = q.transpose(0, 1).unsqueeze(0)
        factor = self.num_heads // self.num_kv_heads
        k = k.transpose(0, 1).unsqueeze(0).repeat_interleave(factor, dim=1)
        v = v.transpose(0, 1).unsqueeze(0).repeat_interleave(factor, dim=1)
        pieces = []
        for start in range(0, q.shape[2], 256):
            end = min(start + 256, q.shape[2])
            # Trim history as well as query rows so sliding layers stay bounded.
            key_start = (
                max(0, query_start + start - self.window + 1) if self.window else 0
            )
            key_end = query_start + end
            keys, values = k[:, :, key_start:key_end], v[:, :, key_start:key_end]
            qp = torch.arange(query_start + start, query_start + end, device=q.device)[
                :, None
            ]
            kp = torch.arange(key_start, key_end, device=q.device)[None, :]
            mask = kp <= qp
            if self.window:
                mask = mask & (kp > qp - self.window)
            queries = q[:, :, start:end]
            if self.softcap:
                scores = (queries @ keys.transpose(-2, -1)) * self.scale
                scores = torch.tanh(scores / self.softcap) * self.softcap
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
                out = probs @ values
            else:
                out = F.scaled_dot_product_attention(
                    queries, keys, values, attn_mask=mask, scale=self.scale
                )
            pieces.append(out)
        return torch.cat(pieces, dim=2).squeeze(0).transpose(0, 1)

    def forward(self, q, k, v, prefill_chunk_size=None):
        context = get_context()
        cached = bool(self.k_cache.numel())
        if cached:
            slots = context.slot_mapping.long()
            valid = slots >= 0
            self.k_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                0, slots[valid], k[valid]
            )
            self.v_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                0, slots[valid], v[valid]
            )
        if context.is_prefill:
            cu = (
                context.cu_seqlens_q.tolist()
                if context.cu_seqlens_q is not None
                else [0, q.shape[0]]
            )
        else:
            cu = list(range(q.shape[0] + 1))
        outputs = []
        for i, (start, end) in enumerate(zip(cu, cu[1:])):
            if start == end:
                continue
            if context.is_prefill:
                length = (
                    int(context.cu_seqlens_k[i + 1] - context.cu_seqlens_k[i])
                    if context.cu_seqlens_k is not None
                    else end - start
                )
            else:
                length = int(context.context_lens[i])
            if cached and context.block_tables is not None:
                block_size = self.k_cache.shape[1]
                blocks = context.block_tables[
                    i, : math.ceil(length / block_size)
                ].long()
                keys = self.k_cache[blocks].reshape(
                    -1, self.num_kv_heads, self.head_dim
                )[:length]
                values = self.v_cache[blocks].reshape(
                    -1, self.num_kv_heads, self.head_dim
                )[:length]
            else:
                if length != end - start:
                    raise ValueError(
                        "Cached attention history requires allocated KV cache and block tables"
                    )
                keys, values = k[start:end], v[start:end]
            outputs.append(
                self._attend(q[start:end], keys, values, length - (end - start))
            )
        return torch.cat(outputs)


class DenseSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        gemma = config.model_type == "gemma3_text"
        qkv_bias = config.model_type == "qwen2" or getattr(
            config, "attention_bias", False
        )
        out_bias = (
            getattr(config, "attention_bias", False)
            if config.model_type != "qwen2"
            else False
        )
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=qkv_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=out_bias
        )
        if gemma:
            self.q_norm = ModelRMSNorm(self.head_dim, config.rms_norm_eps, gemma=True)
            self.k_norm = ModelRMSNorm(self.head_dim, config.rms_norm_eps, gemma=True)
        layer_types = getattr(config, "layer_types", None)
        local = (
            layer_types is not None and layer_types[layer_idx] == "sliding_attention"
        )
        window = config.sliding_window if local else None
        softcap = getattr(config, "attn_logit_softcapping", None)
        scale = (config.query_pre_attn_scalar if gemma else self.head_dim) ** -0.5
        cls = WindowAttention if gemma or window or softcap else Attention
        extras = (
            {"window": window, "softcap": softcap} if cls is WindowAttention else {}
        )
        self.attn = cls(
            self.num_heads, self.head_dim, scale, self.num_kv_heads, **extras
        )
        self.local_rope = local and gemma

    def forward(self, x, positions, global_rope, local_rope):
        q = self.q_proj(x).view(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        rope = local_rope if self.local_rope else global_rope
        q, k = rope(positions, q, k)
        out = self.attn(
            q, k, v, prefill_chunk_size=256 if x.device.type == "mps" else None
        )
        return self.o_proj(out.reshape(-1, self.num_heads * self.head_dim))


class DenseMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        bias = getattr(config, "mlp_bias", False)
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=bias
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=bias
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=bias
        )
        activation = getattr(config, "hidden_activation", None) or config.hidden_act
        self.activation = ACT2FN[activation]

    def forward(self, x):
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))


class DenseDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.gemma = config.model_type == "gemma3_text"
        self.self_attn = DenseSelfAttention(config, layer_idx)
        self.mlp = DenseMLP(config)
        self.input_layernorm = ModelRMSNorm(
            config.hidden_size, config.rms_norm_eps, self.gemma
        )
        self.post_attention_layernorm = ModelRMSNorm(
            config.hidden_size, config.rms_norm_eps, self.gemma
        )
        if self.gemma:
            self.pre_feedforward_layernorm = ModelRMSNorm(
                config.hidden_size, config.rms_norm_eps, True
            )
            self.post_feedforward_layernorm = ModelRMSNorm(
                config.hidden_size, config.rms_norm_eps, True
            )

    def forward(self, x, positions, global_rope, local_rope):
        attention = self.self_attn(
            self.input_layernorm(x), positions, global_rope, local_rope
        )
        if self.gemma:
            x = x + self.post_attention_layernorm(attention)
            return x + self.post_feedforward_layernorm(
                self.mlp(self.pre_feedforward_layernorm(x))
            )
        x = x + attention
        return x + self.mlp(self.post_attention_layernorm(x))


class DenseModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            DenseDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = ModelRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.model_type == "gemma3_text"
        )
        self.rotary_emb = ModelRotaryEmbedding(config)
        self.rotary_emb_local = (
            ModelRotaryEmbedding(config, local=True)
            if config.model_type == "gemma3_text"
            else None
        )

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids.reshape(-1))
        if self.config.model_type == "gemma3_text":
            # Match Gemma's dtype rounding of sqrt(hidden_size), including bf16.
            scale = torch.tensor(
                self.config.hidden_size**0.5, dtype=x.dtype, device=x.device
            )
            x = x * scale
        for layer in self.layers:
            x = layer(x, positions, self.rotary_emb, self.rotary_emb_local)
        return self.norm(x)


class DenseForCausalLM(nn.Module):
    """Model interface shared by Qwen2/Qwen2.5, Llama and text-only Gemma3."""

    supports_cuda_graphs = False

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DenseModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def layers(self):
        return self.model.layers

    def forward(self, input_ids, positions=None, dump_path=None):
        if positions is None:
            positions = torch.arange(input_ids.numel(), device=input_ids.device)
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states, indices=None, all_tokens=False, **kwargs):
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        explicit = indices is not None or all_tokens
        if indices is not None:
            hidden = hidden[indices]
        elif not all_tokens and get_context().is_prefill:
            hidden = hidden[-1:]
        logits = F.linear(hidden, self.lm_head.weight)
        softcap = getattr(self.config, "final_logit_softcapping", None)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        # Keep the existing runner working until it explicitly selects rows.
        return logits if explicit else logits.unsqueeze(0)
