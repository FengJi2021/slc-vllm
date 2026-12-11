#!/usr/bin/env python3
"""Greedy-decode parity against HF transformers, including paged-cache edges.

The short prompts check ordinary generation. Longer cases exercise a
prefilled multi-block cache, decode crossing the first 256-token block
boundary, and a history past 1,024 tokens, where Metal attention has failed.
A boundary case that ends before reaching the next block fails coverage
rather than silently passing.

    uv run python test/parity.py --model ~/huggingface/Qwen3-0.6B --device cpu

Set SLC_ENGINE_ROOT to check the engine in another checkout. Exit status: 0
passed, 1 failed, 2 the engine lacks the requested feature.
"""
import argparse
import importlib.util
from dataclasses import dataclass
import os
from pathlib import Path
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Import the harness's own tools before the engine checkout joins the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import (Unsupported, close_engine, engine_root, metadata, native_prompt,
                                release_memory, verification_lock, write_evidence)

# Python can fall through to the harness or an installed engine if the
# requested checkout has no package. Reject that before importing any engine.
ENGINE_ROOT = engine_root()
sys.path.insert(0, str(ENGINE_ROOT))
engine_spec = importlib.util.find_spec("dvllm")
if not (engine_spec and engine_spec.origin and
        Path(engine_spec.origin).resolve().is_relative_to(ENGINE_ROOT / "dvllm")):
    raise SystemExit(f"dvllm does not resolve inside the selected engine checkout: {ENGINE_ROOT}")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dvllm import LLM, SParams
from dvllm.config import Config
from dvllm.engine.seq import Sequence

BLOCK_SIZE = 256
MAX_MODEL_LEN = 1536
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
    # Text from the first KV block that the reference answer has to repeat.
    recall: str = ""


def build_cases(tokenizer):
    cases = [Case(p, native_prompt(tokenizer, p)) for p in PROMPTS]
    # The answer must depend on early-block content. Repeated filler plus a
    # standalone counting question let corrupted prefill writes pass parity.
    # Keep exact lengths and the chat wrapper; both engines receive these IDs.
    marker = "BACKGROUND_PLACEHOLDER"
    template = native_prompt(
        tokenizer, "Inventory:\n" + marker +
        "\nRepeat the first eight inventory items exactly, one per line.", tokenize=False,
    )
    prefix, suffix = template.split(marker)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    rng = random.Random(0)
    colors = ["red", "blue", "green", "amber", "violet", "silver", "black", "white", "golden", "pink"]
    animals = ["fox", "owl", "whale", "tiger", "otter", "crow", "moose", "eel", "lynx", "heron"]
    items, inventory = [], []
    while len(inventory) < MAX_MODEL_LEN:
        items.append(f"{rng.choice(colors)} {rng.choice(animals)}")
        lines = "".join(f"Item {i + 1}: {item}.\n" for i, item in enumerate(items))
        inventory = tokenizer.encode(lines, add_special_tokens=False)
    for name, length in (("decode crosses first KV block (inventory recall)", 250),
                         ("prefill spans four KV blocks (inventory recall)", 773),
                         ("history passes 1,024 tokens (inventory recall)", 1300)):
        budget = length - len(prefix_ids) - len(suffix_ids)
        if budget < 1:
            raise ValueError("chat template is too large for the cache-boundary cases")
        # Two tokens past the boundary ensure a decode step reads the new
        # block, rather than merely writing the last slot of the old one.
        minimum = BLOCK_SIZE - length + 2 if length < BLOCK_SIZE else 1
        if length > 1024:
            # Prefill emits the first token; require a long-history decode step.
            minimum = 2
        cases.append(Case(name, prefix_ids + inventory[:budget] + suffix_ids, minimum, items[0]))
    return cases


def reference(model_dir, prompt_ids, max_tokens, dtype, device="cpu", logits=False):
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device)
    model.eval()
    tokens, scores = [], []
    with torch.inference_mode():
        for ids in prompt_ids:
            x = torch.tensor([ids], device=device)
            y = model.generate(
                x, attention_mask=torch.ones_like(x), max_new_tokens=max_tokens,
                # Some checkpoints (Qwen2.5) set a repetition penalty in their
                # generation config; HF applies it even to greedy decoding.
                do_sample=False, repetition_penalty=1.0,
                pad_token_id=model.config.eos_token_id,
                return_dict_in_generate=True, output_logits=logits,
            )
            tokens.append(y.sequences[0, len(ids):].tolist())
            scores.append([s[0].float().cpu() for s in y.logits] if logits else [])
    return {"tokens": tokens, "logits": scores}


class GreedySampler(torch.nn.Module):
    """Argmax for one running sequence, optionally keeping each step's logits."""

    def __init__(self, keep_logits):
        super().__init__()
        self.keep_logits = keep_logits
        self.logits = []

    def forward(self, logits, *args, **kwargs):
        last = logits.reshape(-1, logits.shape[-1])[-1]
        if self.keep_logits:
            self.logits[-1].append(last.float().cpu())
        return last.argmax().view(1)


def require_mode(mode, chunk_size):
    fields = Config.__dataclass_fields__
    if mode == "batch" and "top_k" not in SParams.__dataclass_fields__:
        raise Unsupported("batch parity needs per-sequence sampling settings")
    if mode == "prefix" and "enable_prefix_cache" not in fields:
        raise Unsupported("prefix parity needs enable_prefix_cache")
    if chunk_size and "prefill_chunk_size" not in fields:
        raise Unsupported("chunk parity needs prefill_chunk_size")


def dvllm_greedy(model_dir, prompt_ids, max_tokens, device, mode="serial", logits=False, chunk_size=0):
    """Generate every prompt, then free the engine so HF never shares memory with it."""
    options = dict(enforce_eager=True, tensor_parallel_size=1, device_type=device,
                   max_model_len=MAX_MODEL_LEN, kvcache_block_size=BLOCK_SIZE,
                   max_num_seqs=len(prompt_ids) if mode == "batch" else 1,
                   num_kvcache_blocks=8 if mode == "serial" else 32)
    if "enable_prefix_cache" in Config.__dataclass_fields__:
        options["enable_prefix_cache"] = mode == "prefix"
    if chunk_size:
        options["prefill_chunk_size"] = chunk_size
    llm = LLM(model_dir, **options)

    # A feature that silently did nothing must not count as covered.
    observed = {"max_batch": 0, "cached_prefill_tokens": 0, "max_prefill_tokens": 0}
    run = llm.model_runner.run

    def observed_run(seqs, is_prefill, *args, **kwargs):
        observed["max_batch"] = max(observed["max_batch"], len(seqs))
        if is_prefill:
            for s in seqs:
                scheduled = getattr(s, "num_scheduled_tokens", 0) or len(s) - s.num_cached_tokens
                observed["cached_prefill_tokens"] += s.num_cached_tokens
                observed["max_prefill_tokens"] = max(observed["max_prefill_tokens"], scheduled)
        return run(seqs, is_prefill, *args, **kwargs)

    llm.model_runner.run = observed_run
    sampler = GreedySampler(logits)

    def generate_one(ids):
        seq = Sequence(ids, SParams(temperature=1e-5, max_tokens=max_tokens))
        sampler.logits.append([])
        llm.scheduler.add(seq)
        while not seq.is_finished:
            llm.step()
        return list(seq.completion_token_ids)

    try:
        dtype = llm.model_runner.model.lm_head.weight.dtype
        if mode == "batch":
            # top_k=1 makes every temperature greedy, so the engine's own
            # sampler runs with different settings per sequence.
            params = [SParams(temperature=0.7 * (i % 2), top_k=1, max_tokens=max_tokens)
                      for i in range(len(prompt_ids))]
            outputs = llm.generate(prompt_ids, params, use_tqdm=False)
            runs = {"batch": [o["token_ids"] for o in outputs]}
        else:
            llm.model_runner.sampler = sampler
            runs = {"serial": []} if mode == "serial" else {"cold": [], "warm": []}
            for ids in prompt_ids:
                llm.scheduler.block_manager.hash_to_block_id.clear()
                for tokens in runs.values():
                    tokens.append(generate_one(ids))
    finally:
        llm.model_runner.run = run
        close_engine(llm)
    if mode == "batch" and observed["max_batch"] < 2:
        raise Unsupported("the engine never ran two sequences in one step")
    if mode == "prefix" and not observed["cached_prefill_tokens"]:
        raise Unsupported("the repeated prompts never hit the prefix cache")
    if chunk_size and observed["max_prefill_tokens"] > chunk_size:
        raise Unsupported("the engine ignored the prefill chunk size")
    return {"runs": runs, "logits": sampler.logits, "dtype": dtype, "observed": observed}


def compare_case(case, got, want, min_match=None):
    """Compare the first min_match tokens, or all of them for a recall case.

    Other prompts default to 16: in bf16 the top two candidates can be one
    rounding step apart, and then either choice is correct.
    """
    if case.recall:
        min_match = len(want)
    elif min_match is None:
        min_match = 16
    matching = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    covered = min(len(got), len(want)) >= case.min_generated
    same = matching >= max(case.min_generated, min(min_match, len(want)))
    if matching == len(want):
        same &= len(got) == len(want)  # must also stop where the reference does
    return {"name": case.name, "prompt_tokens": len(case.prompt_ids), "matching_tokens": matching,
            "reference_tokens": len(want), "coverage": covered, "passed": covered and same}


def compare_logits(got, want, atol, rtol):
    if got.shape != want.shape or not got.numel():
        return {"passed": False, "error": "empty or mismatched logit shapes"}
    if not (torch.isfinite(got).all() and torch.isfinite(want).all()):
        return {"passed": False, "finite": False}
    return {"passed": torch.allclose(got, want, atol=atol, rtol=rtol), "finite": True,
            "max_absolute_error": (got - want).abs().max().item()}


def compare_logit_steps(got, want, steps, atol, rtol):
    if not steps or min(len(got), len(want)) < steps:
        return {"passed": False, "expected_steps": steps, "engine_steps": len(got),
                "reference_steps": len(want), "error": "missing comparable logits"}
    rows = [compare_logits(got[i], want[i], atol, rtol) for i in range(steps)]
    return {"passed": all(row["passed"] for row in rows), "expected_steps": steps, "steps": rows}


def case_logits(result, index):
    cases = result.get("logits", [])
    return cases[index] if index < len(cases) else []


def check(args):
    model_dir = os.path.expanduser(args.model)
    tok = AutoTokenizer.from_pretrained(model_dir)
    cases = build_cases(tok)
    if any(args.max_tokens < c.min_generated for c in cases):
        raise ValueError("max-tokens is too small to exercise decode across a KV block")
    if any(len(c.prompt_ids) + args.max_tokens > MAX_MODEL_LEN for c in cases):
        raise ValueError(f"prompt + max-tokens must fit the {MAX_MODEL_LEN}-token test context")
    prompt_ids = [c.prompt_ids for c in cases]
    got = dvllm_greedy(model_dir, prompt_ids, args.max_tokens, args.device,
                       args.mode, args.logits, args.prefill_chunk_size)
    release_memory(args.device)
    want = reference(model_dir, prompt_ids, args.max_tokens, got["dtype"],
                     args.reference_device, args.logits)
    rows = []
    for run, outputs in got["runs"].items():
        for i, (case, g, w) in enumerate(zip(cases, outputs, want["tokens"], strict=True)):
            row = dict(compare_case(case, g, w, args.min_match), run=run)
            if case.recall and (case.recall not in tok.decode(w) or case.recall not in tok.decode(g)):
                # Without the recalled item, a corrupt first block could pass.
                row.update(coverage=False, passed=False)
            if args.logits:
                # Include the first divergent choice, but no steps after it.
                # Identical completions have no extra step after EOS.
                steps = min(len(g), len(w), row["matching_tokens"] + 1)
                row["logits"] = compare_logit_steps(case_logits(got, i), case_logits(want, i),
                                                    steps, args.logit_atol, args.logit_rtol)
                row["passed"] &= row["logits"]["passed"]
                if "error" in row["logits"]:
                    print(f"    logit coverage: {row['logits']}")
            rows.append(row)
            print(f"[{'ok' if row['passed'] else 'FAIL'}] {run}: {row['matching_tokens']}/{len(w)} tokens match "
                  f"prompt={len(case.prompt_ids)}  {case.name!r}")
            if not row["coverage"]:
                print("    generation ended before the required cache-boundary coverage,"
                      " or a completion did not recall the first block")
            if not row["passed"]:
                print(f"    dvllm: {tok.decode(g)!r}\n    ref:   {tok.decode(w)!r}")
    print(f"dtype={got['dtype']} device={args.device}")
    return {"status": "passed" if all(r["passed"] for r in rows) else "failed",
            "dtype": str(got["dtype"]), "observed": got["observed"], "cases": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--reference-device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--min-match", type=int, default=None,
                    help="tokens that must match on ordinary prompts (default: 16); recall always needs all")
    ap.add_argument("--mode", choices=["serial", "batch", "prefix"], default="serial")
    ap.add_argument("--prefill-chunk-size", type=int, default=0)
    ap.add_argument("--logits", action="store_true", help="also compare logits (serial mode only)")
    ap.add_argument("--logit-atol", type=float, default=0.1)
    ap.add_argument("--logit-rtol", type=float, default=0.02)
    ap.add_argument("--output", help="write the result as JSON")
    args = ap.parse_args()
    if args.max_tokens < 1 or (args.min_match is not None and not 1 <= args.min_match <= args.max_tokens):
        ap.error("require max-tokens >= min-match >= 1")
    if args.logits and args.mode != "serial":
        ap.error("--logits needs --mode serial")
    try:
        require_mode(args.mode, args.prefill_chunk_size)
        with verification_lock():
            result = check(args)
    except Unsupported as exc:
        print(f"unsupported: {exc}", file=sys.stderr)
        result = {"status": "unsupported", "error": str(exc)}
    if args.output:
        write_evidence(args.output, {**metadata(vars(args)), **result})
    sys.exit({"passed": 0, "failed": 1, "unsupported": 2}[result["status"]])


if __name__ == "__main__":
    main()
