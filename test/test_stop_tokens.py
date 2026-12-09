"""Stop tokens from the model's configs reach the scheduler and the server.

The config can list a stop token in addition to the tokenizer's EOS. The tiny
checkpoint always generates that token; without the stop ID, generation
continues to max_tokens.
"""

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    GenerationConfig,
    PreTrainedTokenizerFast,
    Qwen2Config,
)

from dvllm import LLM, SParams
from dvllm.server.app import create_app
from dvllm.server.worker import EngineWorker

PAD, EOS, END_OF_TURN = 0, 1, 4
VOCAB = ["<pad>", "<eos>", "<bos>", "<unk>", "<end_of_turn>", "hello", "world"]


def save_checkpoint(directory, config_eos, generation_eos, emitted_token):
    config = Qwen2Config(
        vocab_size=len(VOCAB),
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
        max_position_embeddings=256,
        eos_token_id=config_eos,
        pad_token_id=PAD,
        bos_token_id=2,
    )
    model = AutoModelForCausalLM.from_config(config).float()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        # Keep the embedding through the residual path and final RMSNorm.
        # The tied head ranks tokens by that same first embedding column.
        model.model.norm.weight.fill_(1.0)
        model.model.embed_tokens.weight[:, 0] = 1.0
        model.model.embed_tokens.weight[emitted_token, 0] = 2.0
    model.save_pretrained(directory, safe_serialization=True)
    Path(directory, "generation_config.json").unlink(missing_ok=True)
    if generation_eos is not None:
        GenerationConfig(eos_token_id=generation_eos).save_pretrained(directory)
    tokenizer = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>"
    )
    fast.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    fast.save_pretrained(directory)


async def chat(app, body):
    """POST a chat completion straight to the ASGI app (no HTTP client needed)."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    async with app.router.lifespan_context(app):
        await app(scope, receive, send)
    return json.loads(b"".join(m.get("body", b"") for m in sent))


class StopTokens(unittest.TestCase):
    def test_configured_eos_stops_engine_and_server(self):
        for source, config_eos, generation_eos, emitted_token in (
            ("generation config", EOS, [EOS, END_OF_TURN], END_OF_TURN),
            ("model config", [EOS, END_OF_TURN], None, END_OF_TURN),
            ("generation config scalar zero", EOS, PAD, PAD),
            ("generation config list with zero", EOS, [PAD], PAD),
        ):
            with (
                self.subTest(source=source),
                tempfile.TemporaryDirectory() as directory,
            ):
                save_checkpoint(directory, config_eos, generation_eos, emitted_token)
                llm = LLM(
                    directory,
                    enforce_eager=True,
                    device_type=os.environ.get("DVLLM_TEST_DEVICE", "cpu"),
                    max_model_len=256,
                    max_num_batched_tokens=256,
                    num_kvcache_blocks=2,
                )
                sparams = SParams(temperature=1e-5, max_tokens=6)
                [output] = llm.generate([[5, 6]], sparams, use_tqdm=False)
                self.assertEqual(output["token_ids"], [emitted_token])

                app = create_app(EngineWorker(llm), "tiny", 256, 6)
                body = {
                    "messages": [{"role": "user", "content": "hello world"}],
                    "temperature": 0,
                    "max_tokens": 6,
                }
                [choice] = asyncio.run(chat(app, body))["choices"]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["content"], "")


if __name__ == "__main__":
    unittest.main()
