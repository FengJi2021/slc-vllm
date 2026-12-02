#!/usr/bin/env python3
"""Greedy-decode parity against HF transformers, including paged-cache edges.

The short prompts check ordinary generation. Two longer cases exercise a
prefilled multi-block cache and decode crossing the first 256-token block
boundary. A boundary case that ends before reaching the next block fails
coverage rather than silently passing.

    uv run python test/parity.py --model ~/huggingface/Qwen3-0.6B --device cpu
"""
import argparse
from dataclasses import dataclass
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dvllm import LLM, SParams
from dvllm.engine.seq import Sequence
from dvllm.server.worker import RequestSampler, SamplingConfig

BLOCK_SIZE = 256
MAX_MODEL_LEN = 1024
PROMPTS = [
    "What is the capital of France?",
    "List the first ten prime numbers.",
    "Explain what a KV cache is in one sentence.",
]


@dataclass
class Case:
    name: str
    prompt_ids: list[int]
    min_generated: int = 1


def build_cases(tokenizer):
    cases = [
        Case(p, tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        ))
        for p in PROMPTS
    ]
    # Construct exact input-token lengths while preserving the model's chat
    # wrapper and final question. HF and dvllm receive these identical IDs.
    marker = "BACKGROUND_PLACEHOLDER"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content":
          "Background context:\n" + marker +
          "\nNow list the integers from 1 to 100, separated by commas."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix, suffix = template.split(marker)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    filler = tokenizer.encode("The sky is blue and the grass is green. ", add_special_tokens=False)
    for name, length in (("decode crosses first KV block", 250),
                         ("prefill spans four KV blocks", 773)):
        budget = length - len(prefix_ids) - len(suffix_ids)
        if budget < 1 or not filler:
            raise ValueError("chat template is too large for the cache-boundary cases")
        body = (filler * ((budget + len(filler) - 1) // len(filler)))[:budget]
        # Two tokens past the boundary ensure a decode step reads the new
        # block, rather than merely writing the last slot of the old one.
        minimum = BLOCK_SIZE - length + 2 if length < BLOCK_SIZE else 1
        cases.append(Case(name, prefix_ids + body + suffix_ids, minimum))
    return cases


def reference(model_dir, prompt_ids, max_tokens, dtype):
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model.eval()
    out = []
    with torch.inference_mode():
        for ids in prompt_ids:
            x = torch.tensor([ids])
            y = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=model.config.eos_token_id,
            )
            out.append(y[0, len(ids):].tolist())
    del model
    return out


def dvllm_greedy(model_dir, prompt_ids, max_tokens, device):
    llm = LLM(model_dir, enforce_eager=True, tensor_parallel_size=1,
              device_type=device, max_model_len=MAX_MODEL_LEN,
              kvcache_block_size=BLOCK_SIZE, num_kvcache_blocks=8)
    sampler = RequestSampler()
    sampler.cfg = SamplingConfig(temperature=0.0)
    llm.model_runner.sampler = sampler
    out = []
    # Serving is serialized. Prefix reuse and batched sampling are separate
    # correctness work; this gate does not claim coverage of those paths.
    for ids in prompt_ids:
        llm.scheduler.block_manager.hash_to_block_id.clear()
        seq = Sequence(ids, SParams(temperature=1e-5, max_tokens=max_tokens))
        sampler.seq = seq
        llm.scheduler.add(seq)
        while not seq.is_finished:
            llm.step()
        out.append(seq.completion_token_ids)
    return out, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--min-match", type=int, default=16,
                    help="tokens that must match the reference exactly")
    args = ap.parse_args()
    if args.min_match < 1 or args.max_tokens < args.min_match:
        ap.error("require max-tokens >= min-match >= 1")
    model_dir = os.path.expanduser(args.model)

    tok = AutoTokenizer.from_pretrained(model_dir)
    cases = build_cases(tok)
    if any(args.max_tokens < c.min_generated for c in cases):
        ap.error("max-tokens is too small to exercise decode across a KV block")
    if any(len(c.prompt_ids) + args.max_tokens > MAX_MODEL_LEN for c in cases):
        ap.error(f"prompt + max-tokens must fit the {MAX_MODEL_LEN}-token test context")
    prompt_ids = [c.prompt_ids for c in cases]
    got, llm = dvllm_greedy(model_dir, prompt_ids, args.max_tokens, args.device)
    dtype = llm.model_runner.model.lm_head.weight.dtype
    want = reference(model_dir, prompt_ids, args.max_tokens, dtype)

    failed = False
    for case, g, w in zip(cases, got, want, strict=True):
        n = next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w)))
        required = max(case.min_generated, min(args.min_match, len(w)))
        covered = min(len(g), len(w)) >= case.min_generated
        ok = covered and n >= required
        failed |= not ok
        print(f"[{'ok' if ok else 'FAIL'}] {n}/{len(w)} tokens match "
              f"prompt={len(case.prompt_ids)}  {case.name!r}")
        if not covered:
            print("    generation ended before the required cache-boundary coverage")
        if not ok:
            print(f"    dvllm: {tok.decode(g)!r}")
            print(f"    ref:   {tok.decode(w)!r}")
    print(f"dtype={dtype} device={args.device}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
