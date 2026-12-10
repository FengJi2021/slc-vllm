import inspect

import torch
from torch import nn
import torch.nn.functional as F

# lazy imports for optional accel libs
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    HAS_FLASH_ATTN = True
except Exception:
    flash_attn_varlen_func = None
    flash_attn_with_kvcache = None
    HAS_FLASH_ATTN = False

from dvllm.utils.context import get_context

# Only define Triton kernel if triton is present
if HAS_TRITON:

    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        idx = tl.program_id(0)
        slot = tl.load(slot_mapping_ptr + idx)
        if slot == -1:
            return
        key_offsets = idx * key_stride + tl.arange(0, D)
        value_offsets = idx * value_stride + tl.arange(0, D)
        key = tl.load(key_ptr + key_offsets)
        value = tl.load(value_ptr + value_offsets)
        cache_offsets = slot * D + tl.arange(0, D)
        tl.store(k_cache_ptr + cache_offsets, key)
        tl.store(v_cache_ptr + cache_offsets, value)

    def store_kvcache_triton(key, value, k_cache, v_cache, slot_mapping):
        N, num_heads, head_dim = key.shape
        D = num_heads * head_dim
        store_kvcache_kernel[(N,)](
            key,
            key.stride(0),
            value,
            value.stride(0),
            k_cache,
            v_cache,
            slot_mapping,
            D,
        )

else:

    def store_kvcache_triton(*args, **kwargs):
        raise RuntimeError("triton not available")


def sdpa(q, k, v, scale, mask=None, is_causal=False):
    """Scaled dot-product attention over [batch, heads, length, head_dim]."""
    rows = q.shape[2]
    if q.device.type == "mps" and rows <= 8 and k.shape[2] >= 1024:
        # With torch 2.9, Metal attention for a few queries over a long history
        # can produce garbage. More than 8 query rows avoids that kernel, so
        # repeat the queries and drop the copies.
        copies = 8 // rows + 1
        q = q.repeat(1, 1, copies, 1)
        mask = mask.repeat(copies, 1) if mask is not None else None
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale
    )
    return out[:, :, :rows]


class Attention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def _gather_cache(self, k_cache, v_cache, block_table, length):
        block_size = k_cache.size(1)
        num_blocks = (length + block_size - 1) // block_size
        blocks = block_table[:num_blocks].long()
        shape = (-1, self.num_kv_heads, self.head_dim)
        return (
            k_cache[blocks].reshape(shape)[:length],
            v_cache[blocks].reshape(shape)[:length],
        )

    def _fallback_prefill_attention(
        self, q, k, v, context, chunk_size: int | None = None
    ):
        # cu_k counts full histories; cu_q counts only this step's suffixes.
        cu_q = context.host_values("cu_seqlens_q")
        if cu_q is None:
            cu_q = (0, q.shape[0])
        cu_k = context.host_values("cu_seqlens_k")
        if cu_k is None:
            cu_k = cu_q
        outs = []
        for s, (start, end) in enumerate(zip(cu_q, cu_q[1:])):
            if end <= start:
                continue
            kv_len = cu_k[s + 1] - cu_k[s]
            offset = kv_len - (end - start)
            if offset < 0:
                raise ValueError("Prefill KV length must cover every query token")
            if offset:
                if context.block_tables is None or not self.k_cache.numel():
                    raise ValueError(
                        "Cached prefill requires block tables and KV cache"
                    )
                k_s, v_s = self._gather_cache(
                    self.k_cache, self.v_cache, context.block_tables[s], kv_len
                )
            else:
                # Warmup has no cache. Fresh prefill also avoids an unnecessary
                # gather even when input preparation supplies block tables.
                k_s, v_s = k[start:end], v[start:end]
            q_s = q[start:end].permute(1, 0, 2).unsqueeze(0)
            k_s = k_s.permute(1, 0, 2).unsqueeze(0)
            v_s = v_s.permute(1, 0, 2).unsqueeze(0)
            out = self._fallback_chunked_prefill_sequence(
                q_s, k_s, v_s, chunk_size or end - start, query_offset=offset
            )
            outs.append(out.squeeze(0).permute(1, 0, 2))
        return torch.cat(outs, dim=0) if outs else torch.empty_like(q)

    def _fallback_chunked_prefill_sequence(
        self, q, k, v, chunk_size: int, query_offset: int = 0
    ):
        """Causal suffix attention, with positions relative to the full history."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        seq_len = q.shape[2]
        factor = q.shape[1] // k.shape[1]
        out_chunks = []
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            history_end = query_offset + end
            q_chunk = q[:, :, start:end, :]
            k_chunk = k[:, :, :history_end, :]
            v_chunk = v[:, :, :history_end, :]
            if factor > 1:
                k_chunk = k_chunk.repeat_interleave(factor, dim=1)
                v_chunk = v_chunk.repeat_interleave(factor, dim=1)
            # SDPA's unequal Q/K causal mask is upper-left aligned; cached
            # suffix queries need their actual absolute position in history.
            offset = query_offset + start
            mask = None
            if offset:
                query_positions = torch.arange(
                    offset, query_offset + end, device=q.device
                ).unsqueeze(1)
                key_positions = torch.arange(history_end, device=q.device).unsqueeze(0)
                mask = key_positions <= query_positions
            out_chunks.append(
                sdpa(q_chunk, k_chunk, v_chunk, self.scale, mask, mask is None)
            )
        return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)

    @staticmethod
    def _read_history(cache, runs):
        """One sequence's history as [1, kv_heads, length, head_dim]."""
        # Slices avoid indexing whole pages. Transposing before the cat leaves
        # a contiguous result, so SDPA doesn't copy the history a second time.
        flat = cache.flatten(0, 1)
        parts = [flat[start:end].transpose(0, 1) for start, end in runs]
        history = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return history.unsqueeze(0)

    def _fallback_decode_attention(self, q, k_cache, v_cache, context):
        # Decode input preparation leaves the block table on device; the
        # Context copies it once and shares the validated runs across layers.
        num_blocks = min(k_cache.size(0), v_cache.size(0))
        histories = context.history_runs(k_cache.size(1), num_blocks)
        if len(histories) != q.size(0):
            raise ValueError("decode queries and KV histories must have the same batch size")
        outs = []
        for i, runs in enumerate(histories):
            # Query heads that share a KV head become extra query rows of that
            # head. Decode has one token and no mask, so this equals repeating
            # the KV heads without copying the whole history per group.
            out = sdpa(
                q[i].reshape(1, self.num_kv_heads, -1, self.head_dim),
                self._read_history(k_cache, runs),
                self._read_history(v_cache, runs),
                self.scale,
            )
            outs.append(out.reshape(self.num_heads, self.head_dim))
        return torch.stack(outs, dim=0)

    def _store_kvcache(self, k, v, context):
        runs = context.cache_write_runs()
        rows = len(context.host_values("slot_mapping"))
        if k.shape[0] != rows or v.shape[0] != rows:
            raise ValueError("slot_mapping needs one entry per key and value row")
        # Copy slices rather than index_copy_: on MPS index_copy_ rewrites the
        # whole cache layer, so even a one-token decode write costs O(cache).
        k_flat, v_flat = self.k_cache.flatten(0, 1), self.v_cache.flatten(0, 1)
        capacity = min(k_flat.size(0), v_flat.size(0))
        # Slices clamp out-of-range ends; reject the whole write before copying.
        if any(slot + end - start > capacity for start, end, slot in runs):
            raise IndexError("slot_mapping references a slot outside the KV cache")
        for start, end, slot in runs:
            k_flat[slot : slot + end - start].copy_(k[start:end])
            v_flat[slot : slot + end - start].copy_(v[start:end])

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        prefill_chunk_size: int | None = None,
    ):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        if k_cache.numel() and v_cache.numel():
            if HAS_TRITON and q.device.type == "cuda":
                store_kvcache_triton(k, v, k_cache, v_cache, context.slot_mapping)
            else:
                self._store_kvcache(k, v, context)

        use_flash = (q.device.type == "cuda") and HAS_FLASH_ATTN

        if context.is_prefill:
            # Paged flash-prefill requires rank-4 cache K/V and a supported
            # interface/page size. Older flash-attn versions safely use SDPA.
            paged = context.block_tables is not None
            if use_flash and paged:
                try:
                    supports_paged = (
                        "block_table"
                        in inspect.signature(flash_attn_varlen_func).parameters
                    )
                except (TypeError, ValueError):
                    supports_paged = False
                use_flash = (
                    supports_paged
                    and k_cache.numel() > 0
                    and k_cache.size(1) % 256 == 0
                )
            if use_flash:
                kwargs = {}
                if paged:
                    kwargs["block_table"] = context.block_tables
                return flash_attn_varlen_func(
                    q,
                    k_cache if paged else k,
                    v_cache if paged else v,
                    max_seqlen_q=context.max_seqlen_q,
                    cu_seqlens_q=context.cu_seqlens_q,
                    max_seqlen_k=context.max_seqlen_k,
                    cu_seqlens_k=context.cu_seqlens_k,
                    softmax_scale=self.scale,
                    causal=True,
                    **kwargs,
                )
            else:
                return self._fallback_prefill_attention(
                    q, k, v, context, chunk_size=prefill_chunk_size
                )
        else:
            if use_flash:
                return flash_attn_with_kvcache(
                    q.unsqueeze(1),
                    k_cache,
                    v_cache,
                    cache_seqlens=context.context_lens,
                    block_table=context.block_tables,
                    softmax_scale=self.scale,
                    causal=True,
                )
            else:
                return self._fallback_decode_attention(q, k_cache, v_cache, context)
