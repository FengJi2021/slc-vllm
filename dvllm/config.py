import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    prefill_chunk_size: int = 0
    enable_prefix_cache: bool = False
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    weight_bits: int = 0  # 0 disables experimental packed weights; 4 or 8 enables them
    weight_group_size: int = 64

    device_type: str = "auto"  # "cuda" | "mps" | "cpu" | "auto"

    def __post_init__(self):
        if type(self.weight_bits) is not int or self.weight_bits not in (0, 4, 8):
            raise ValueError("weight_bits must be 0 (disabled), 4, or 8")
        if type(self.weight_group_size) is not int or self.weight_group_size <= 0:
            raise ValueError("weight_group_size must be a positive integer")
        if self.weight_bits and (
            self.tensor_parallel_size != 1 or self.device_type == "cuda"
        ):
            raise ValueError("experimental packed weights require one CPU/MPS device")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        if self.tensor_parallel_size != 1:
            raise ValueError("Dense model loading currently supports tensor_parallel_size=1 only")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )

        # 针对 MPS (Apple Metal) 的内存优化
        if self.device_type == "mps":
            # MPS 内存受限，减小批处理大小和序列长度
            self.max_num_batched_tokens = min(self.max_num_batched_tokens, 2048)  # 减半
            self.max_num_seqs = min(self.max_num_seqs, 16)  # 大幅减小
            self.max_model_len = min(self.max_model_len, 2048)  # 限制上下文长度

        assert self.max_num_batched_tokens >= 1
        assert self.max_num_seqs >= 1
        assert self.prefill_chunk_size >= 0
