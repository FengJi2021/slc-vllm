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
    block_tables_host: tuple[list[int], ...] | None = None
    _write_runs: tuple | None = field(default=None, init=False, repr=False)
    _history_runs: tuple | None = field(default=None, init=False, repr=False)
    _history_layout: tuple[int, int] | None = field(default=None, init=False, repr=False)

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

    def cache_write_runs(self):
        """Return (source_start, source_end, first_slot) copies, shared by all layers.

        Each run is contiguous in both the projected rows and the physical
        cache, so it is one slice copy. -1 denotes padding and is skipped.
        Nonnegative slots must be unique within a step; the metadata is
        immutable for the lifetime of a Context.
        """
        if self._write_runs is None:
            slots = self.host_values("slot_mapping")
            if slots is None:
                raise ValueError("KV cache writes require slot_mapping")
            valid = [slot for slot in slots if slot != -1]
            if any(slot < 0 for slot in valid) or len(set(valid)) != len(valid):
                raise ValueError(
                    "slot_mapping must hold unique physical slots, or -1 for padding"
                )
            runs = []
            for row, slot in enumerate(slots):
                if slot == -1:
                    continue
                if runs:
                    start, end, first = runs[-1]
                    if end == row and first + (end - start) == slot:
                        runs[-1] = (start, row + 1, first)
                        continue
                runs.append((row, row + 1, slot))
            self._write_runs = tuple(runs)
        return self._write_runs

    def history_runs(self, block_size, num_blocks):
        """Return each sequence's KV history as (first_slot, end_slot) slices.

        Neighbouring pages merge into one slice. Freed pages are reused in
        reverse order, so a history often needs several. Shared by all layers.
        """
        layout = (block_size, num_blocks)
        if self._history_layout != layout:
            histories = []
            tables = self.host_values("block_tables")
            lengths = self.host_values("context_lens")
            if tables is None or lengths is None or len(tables) != len(lengths):
                raise ValueError("decode block tables and context lengths must have the same batch size")
            for table, length in zip(tables, lengths):
                runs = []
                for offset in range(0, length, block_size):
                    page = table[offset // block_size]
                    # Slices can silently discard invalid pages. Check the pages
                    # actually read, leaving unused -1 padding alone.
                    if not 0 <= page < num_blocks:
                        raise IndexError("block_tables references a history page outside the KV cache")
                    start = page * block_size
                    end = start + min(block_size, length - offset)
                    if runs and runs[-1][1] == start:
                        runs[-1] = (runs[-1][0], end)
                    else:
                        runs.append((start, end))
                # CUDA graph capture runs with empty histories; keep one slice.
                histories.append(tuple(runs) or ((0, 0),))
            self._history_runs = tuple(histories)
            self._history_layout = layout
        return self._history_runs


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
    block_tables_host=None,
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
        block_tables_host=block_tables_host,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
