#!/usr/bin/env python3
"""Greedy-decode parity against HF transformers, including paged-cache edges.

The short prompts check ordinary generation. Two longer cases exercise a
prefilled multi-block cache and decode crossing the first 256-token block
boundary. A boundary case that ends before reaching the next block fails
coverage rather than silently passing.

    uv run python test/parity.py --model ~/huggingface/Qwen3-0.6B --device cpu
"""
import argparse
from pathlib import Path
from dataclasses import dataclass
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("SLC_ENGINE_ROOT"):
    sys.path.insert(0, os.environ["SLC_ENGINE_ROOT"])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dvllm import LLM, SParams
from dvllm.engine.seq import Sequence
from dvllm.config import Config
from tools.verification import (Unsupported, close_engine, metadata, native_prompt,
                                release_memory, verification_lock, write_evidence)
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
        Case(p, native_prompt(tokenizer, p))
        for p in PROMPTS
    ]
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
    lines, inventory = [], []
    while len(inventory) < MAX_MODEL_LEN:
        lines.append(f"Item {len(lines) + 1}: {rng.choice(colors)} {rng.choice(animals)}.\n")
        inventory = tokenizer.encode("".join(lines), add_special_tokens=False)
    for name, length in (("decode crosses first KV block (inventory recall)", 250),
                         ("prefill spans four KV blocks (inventory recall)", 773)):
        budget = length - len(prefix_ids) - len(suffix_ids)
        if budget < 1:
            raise ValueError("chat template is too large for the cache-boundary cases")
        body = inventory[:budget]
        # Two tokens past the boundary ensure a decode step reads the new
        # block, rather than merely writing the last slot of the old one.
        minimum = BLOCK_SIZE - length + 2 if length < BLOCK_SIZE else 1
        cases.append(Case(name, prefix_ids + body + suffix_ids, minimum))
    return cases


def reference(model_dir, prompt_ids, max_tokens, dtype, device="cpu", logits=False):
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device)
    model.eval()
    tokens, scores = [], []
    try:
        with torch.inference_mode():
            for ids in prompt_ids:
                x = torch.tensor([ids], device=device)
                y = model.generate(
                    x, attention_mask=torch.ones_like(x), max_new_tokens=max_tokens,
                    do_sample=False, pad_token_id=model.config.eos_token_id,
                    return_dict_in_generate=True, output_scores=logits,
                )
                tokens.append(y.sequences[0, len(ids):].tolist())
                scores.append([s[0].float().cpu() for s in y.scores] if logits else [])
                del y, x
    finally:
        del model
        release_memory(device)
    return {"tokens": tokens, "logits": scores}


def require_mode(mode, chunk_size):
    fields = Config.__dataclass_fields__
    if mode == "batch":
        try:
            SParams(temperature=0, top_k=1)
        except (TypeError, AssertionError) as exc:
            raise Unsupported("batch parity requires native greedy and per-sequence sampling") from exc
    if mode == "prefix" and "enable_prefix_cache" not in fields:
        raise Unsupported("prefix parity requires explicit enable_prefix_cache support")
    if chunk_size and "prefill_chunk_size" not in fields:
        raise Unsupported("chunk parity requires explicit prefill_chunk_size support")


def dvllm_greedy(model_dir, prompt_ids, max_tokens, device, mode="serial", logits=False, chunk_size=0):
    require_mode(mode, chunk_size)
    options = dict(enforce_eager=True, tensor_parallel_size=1, device_type=device,
                   max_model_len=MAX_MODEL_LEN, max_num_batched_tokens=4096,
                   max_num_seqs=len(prompt_ids) if mode == "batch" else 1,
                   kvcache_block_size=BLOCK_SIZE, num_kvcache_blocks=32 if mode == "batch" else 8)
    if "enable_prefix_cache" in Config.__dataclass_fields__:
        options["enable_prefix_cache"] = mode == "prefix"
    if chunk_size:
        options["prefill_chunk_size"] = chunk_size
    llm = LLM(model_dir, **options)
    out, scores, serial, warm = [], [], [], []
    observed = {"max_batch": 0, "cached_prefill_tokens": 0, "max_prefill_query_tokens": 0}
    original_run = llm.model_runner.run

    def observed_run(seqs, is_prefill, *args, **kwargs):
        observed["max_batch"] = max(observed["max_batch"], len(seqs))
        if is_prefill:
            observed["cached_prefill_tokens"] += sum(s.num_cached_tokens for s in seqs)
            observed["max_prefill_query_tokens"] = max(observed["max_prefill_query_tokens"], max(
                getattr(s, "num_scheduled_tokens", len(s) - s.num_cached_tokens) for s in seqs))
        return original_run(seqs, is_prefill, *args, **kwargs)

    llm.model_runner.run = observed_run
    sampler = RequestSampler()
    sampler.cfg = SamplingConfig(temperature=0.0)

    class CaptureSampler(torch.nn.Module):
        def forward(self, values, temperatures=None):
            if logits:
                scores[-1].append(values.reshape(-1, values.shape[-1])[-1].float().cpu())
            return sampler(values, temperatures)

    def one(ids, clear):
        if clear:
            llm.scheduler.block_manager.hash_to_block_id.clear()
        seq = Sequence(ids, SParams(temperature=1e-5, max_tokens=max_tokens))
        sampler.seq = seq
        scores.append([])
        llm.scheduler.add(seq)
        while not seq.is_finished:
            llm.step()
        return list(seq.completion_token_ids)

    try:
        dtype = llm.model_runner.model.lm_head.weight.dtype
        native_sampler = llm.model_runner.sampler
        llm.model_runner.sampler = CaptureSampler()
        for ids in prompt_ids:
            out.append(one(ids, True))
            if mode == "prefix":
                warm.append(one(ids, False))
        if mode == "batch":
            serial = out
            llm.model_runner.sampler = native_sampler
            llm.scheduler.block_manager.hash_to_block_id.clear()
            params = [SParams(temperature=0 if i % 2 == 0 else 0.7, top_k=1,
                              max_tokens=max_tokens) for i in range(len(prompt_ids))]
            out = [item["token_ids"] for item in llm.generate(prompt_ids, params, use_tqdm=False)]
            if observed["max_batch"] < 2:
                raise Unsupported("batch request did not execute a multi-sequence step")
        if chunk_size and observed["max_prefill_query_tokens"] > chunk_size:
            raise Unsupported("engine did not honor requested prefill chunk bound")
        if mode == "prefix" and not observed["cached_prefill_tokens"]:
            raise Unsupported("prefix request did not observe a cache hit")
        return {"tokens": out, "logits": scores, "dtype": dtype, "serial_tokens": serial,
                "warm_tokens": warm, "observed": observed, "engine_config": options}
    finally:
        llm.model_runner.run = original_run
        # No HF allocation happens until this function and its closures return.
        close_engine(llm)


def compare_case(case, got, want, min_match):
    matching = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    required = max(case.min_generated, min(min_match, len(want)))
    covered = min(len(got), len(want)) >= case.min_generated
    return {"name": case.name, "prompt_tokens": len(case.prompt_ids), "matching_tokens": matching,
            "reference_tokens": len(want), "generated_tokens": len(got),
            "coverage": covered, "passed": covered and matching >= required}


def compare_logits(got, want, atol, rtol):
    if got.shape != want.shape:
        return {"passed": False, "reason": "logit shapes differ"}
    finite = bool(torch.isfinite(got).all() and torch.isfinite(want).all())
    if not finite:
        return {"passed": False, "finite": False}
    error = (got - want).abs()
    top = want.topk(min(2, want.numel())).values
    return {"passed": bool(torch.allclose(got, want, atol=atol, rtol=rtol)), "finite": True,
            "max_absolute_error": error.max().item(), "mean_absolute_error": error.mean().item(),
            "reference_top_two_margin": (top[0] - top[-1]).item(),
            "argmax_matches": bool(got.argmax() == want.argmax())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--reference-device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--min-match", type=int, default=None,
                    help="diagnostic matching prefix; default checks all reference tokens")
    ap.add_argument("--mode", choices=["serial", "batch", "prefix"], default="serial")
    ap.add_argument("--prefill-chunk-size", type=int, default=0)
    ap.add_argument("--logits", action="store_true", help="compare every common-history next-token logit")
    ap.add_argument("--logit-atol", type=float, default=0.1)
    ap.add_argument("--logit-rtol", type=float, default=0.02)
    ap.add_argument("--output")
    args = ap.parse_args()
    minimum = args.max_tokens if args.min_match is None else args.min_match
    if minimum < 1 or args.max_tokens < minimum or args.prefill_chunk_size < 0:
        ap.error("require max-tokens >= min-match >= 1 and nonnegative chunk size")
    if args.logit_atol < 0 or args.logit_rtol < 0:
        ap.error("logit tolerances must be nonnegative")
    payload = metadata(vars(args))
    payload["cases"] = []
    try:
        require_mode(args.mode, args.prefill_chunk_size)
        if args.logits and args.mode != "serial":
            raise Unsupported("numerical logit checking currently requires serial mode")
        with verification_lock():
            model_dir = os.path.expanduser(args.model)
            tok = AutoTokenizer.from_pretrained(model_dir)
            cases = build_cases(tok)
            if any(args.max_tokens < c.min_generated for c in cases):
                raise ValueError("max-tokens is too small to exercise decode across a KV block")
            if any(len(c.prompt_ids) + args.max_tokens > MAX_MODEL_LEN for c in cases):
                raise ValueError(f"prompt + max-tokens must fit the {MAX_MODEL_LEN}-token test context")
            ids = [c.prompt_ids for c in cases]
            got = dvllm_greedy(model_dir, ids, args.max_tokens, args.device,
                               args.mode, args.logits, args.prefill_chunk_size)
            release_memory(args.device)
            unchunked = None
            if args.prefill_chunk_size:
                unchunked = dvllm_greedy(model_dir, ids, args.max_tokens, args.device, args.mode)
                release_memory(args.device)
            want = reference(model_dir, ids, args.max_tokens, got["dtype"], args.reference_device, args.logits)
            payload.update(dtype=str(got["dtype"]), observed=got["observed"], engine_config=got["engine_config"])
            for i, case in enumerate(cases):
                g, w = got["tokens"][i], want["tokens"][i]
                row = compare_case(case, g, w, minimum)
                if args.min_match is None:
                    row["passed"] &= g == w
                if unchunked is not None:
                    row["chunked_matches_unchunked"] = g == unchunked["tokens"][i]
                    row["passed"] &= row["chunked_matches_unchunked"]
                if args.mode == "batch":
                    row["batch_matches_serial"] = g == got["serial_tokens"][i]
                    row["passed"] &= row["batch_matches_serial"]
                if args.mode == "prefix":
                    row["warm_matches_cold"] = g == got["warm_tokens"][i]
                    row["passed"] &= row["warm_matches_cold"]
                if args.logits:
                    steps = min(row["matching_tokens"] + 1, len(got["logits"][i]), len(want["logits"][i]))
                    row["logits"] = [compare_logits(a, b, args.logit_atol, args.logit_rtol)
                                     for a, b in zip(got["logits"][i][:steps], want["logits"][i][:steps], strict=True)]
                    row["passed"] &= bool(row["logits"]) and all(s["passed"] for s in row["logits"])
                payload["cases"].append(row)
                print(f"[{'ok' if row['passed'] else 'FAIL'}] {row['matching_tokens']}/{len(w)} tokens match "
                      f"prompt={len(case.prompt_ids)} {case.name!r}")
                if not row["coverage"]:
                    print("    generation ended before the required cache-boundary coverage")
                if not row["passed"]:
                    print(f"    dvllm: {tok.decode(g)!r}\n    ref:   {tok.decode(w)!r}")
            payload["status"] = "passed" if all(c["passed"] for c in payload["cases"]) and payload["cases"] else "failed"
    except Unsupported as exc:
        payload.update(status="unsupported", error=str(exc))
    except Exception as exc:
        payload.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    if args.output:
        write_evidence(args.output, payload)
    if "error" in payload:
        print(payload["error"], file=sys.stderr)
    sys.exit(0 if payload["status"] == "passed" else 2 if payload["status"] == "unsupported" else 1)


if __name__ == "__main__":
    main()
