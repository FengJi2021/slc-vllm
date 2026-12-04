import torch
from torch import nn

from dvllm.sparams import SParams


class Sampler(nn.Module):
    """One next-token row and independent sampling settings per sequence."""

    @torch.inference_mode()
    def forward(self, logits, temperatures=None, *, seqs=None):
        if logits.ndim != 2:
            raise ValueError("sampler expects [num_sequences, vocab] logits")
        if seqs is not None and len(seqs) != len(logits):
            raise ValueError("one sequence is required for every logit row")
        if temperatures is not None and len(temperatures) != len(logits):
            raise ValueError("one temperature is required for every logit row")
        sampled = []
        for row, logits_row in enumerate(logits):
            cfg = (
                seqs[row].sampling_params
                if seqs is not None
                else SParams(
                    temperature=(
                        float(temperatures[row]) if temperatures is not None else 1.0
                    )
                )
            )
            x = logits_row.float()
            if seqs is not None and (cfg.presence_penalty or cfg.frequency_penalty):
                hist = seqs[row].completion_token_ids
                if hist:
                    counts = torch.bincount(
                        torch.tensor(hist, device=x.device), minlength=x.numel()
                    ).to(x.dtype)
                    x = x - cfg.frequency_penalty * counts
                    x = x - cfg.presence_penalty * (counts > 0).to(x.dtype)
            if cfg.temperature < 1e-4:
                sampled.append(x.argmax())
                continue
            x = x / cfg.temperature
            if 0 < cfg.top_k < x.numel():
                vals, indices = torch.topk(x, cfg.top_k)
            else:
                vals, indices = torch.sort(x, descending=True)
            if cfg.top_p < 1.0:
                probs = torch.softmax(vals, dim=-1)
                vals = vals.masked_fill(
                    (probs.cumsum(-1) - probs) > cfg.top_p, float("-inf")
                )
            choice = torch.multinomial(torch.softmax(vals, dim=-1), 1)
            sampled.append(indices[choice].squeeze(0))
        return (
            torch.stack(sampled)
            if sampled
            else logits.new_empty((0,), dtype=torch.long)
        )
