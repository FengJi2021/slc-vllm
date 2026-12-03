from dataclasses import dataclass, field
import torch


@dataclass
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Input preparation already has these values on the host. Supplying them
    # avoids device synchronization; legacy callers copy at most once per step.
    cu_seqlens_q_host: tuple[int, ...] | None = None
    cu_seqlens_k_host: tuple[int, ...] | None = None
    context_lens_host: tuple[int, ...] | None = None
    slot_mapping_host: tuple[int, ...] | None = None
    _write_indices: tuple | None = field(default=None, init=False, repr=False)

    def host_values(self, name):
        host_name = name + "_host"
        values = getattr(self, host_name)
        if values is None:
            tensor = getattr(self, name)
            if tensor is None:
                return None
            values = tuple(tensor.detach().cpu().tolist())
            setattr(self, host_name, values)
        return values

    def cache_write_indices(self):
        """Return physical slots and optional source rows, shared by all layers.

        Nonnegative slots must be unique within a step. -1 denotes padding.
        The metadata and tensors are immutable for the lifetime of a Context.
        """
        if self._write_indices is None:
            slots = self.host_values("slot_mapping")
            if slots is None:
                raise ValueError("KV cache writes require slot_mapping")
            device = self.slot_mapping.device
            rows = [i for i, slot in enumerate(slots) if slot >= 0]
            source = None
            if len(rows) != len(slots):
                source = torch.tensor(rows, device=device, dtype=torch.long)
                slots = [slots[i] for i in rows]
            self._write_indices = (
                torch.tensor(slots, device=device, dtype=torch.long),
                source,
            )
        return self._write_indices


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    cu_seqlens_q_host=None,
    cu_seqlens_k_host=None,
    context_lens_host=None,
    slot_mapping_host=None,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        cu_seqlens_q_host=cu_seqlens_q_host,
        cu_seqlens_k_host=cu_seqlens_k_host,
        context_lens_host=context_lens_host,
        slot_mapping_host=slot_mapping_host,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
