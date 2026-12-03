import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from dvllm.config import Config
from dvllm.utils.model_registry import create_model
from dvllm.utils.context import set_context, get_context, reset_context
from dvllm.utils.loader import load_model
from dvllm.layers.sampler import Sampler
from dvllm.layers.quantization import quantize_model
from dvllm.engine.seq import Sequence
import logging

logger = logging.getLogger(__name__)


class RunModel:
    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # ------------------------
        # 1. 设备选择
        # ------------------------
        if config.device_type == "auto":
            if torch.cuda.is_available():
                self.device = torch.device(f"cuda:{rank}")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device_type)

        if config.weight_bits and self.device.type not in ("cpu", "mps"):
            raise ValueError("experimental packed weights support CPU/MPS only")

        # ------------------------
        # 2. NCCL 多卡，仅在 CUDA 下启用
        # ------------------------
        if self.device.type == "cuda" and self.world_size > 1:
            dist.init_process_group(
                "nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank
            )
            torch.cuda.set_device(rank)

        # ------------------------
        # 3. 保存默认 dtype / device
        # ------------------------
        default_dtype = torch.get_default_dtype()
        default_device = torch.get_default_device()
        try:
            torch.set_default_dtype(hf_config.torch_dtype)
            if self.device.type == "cuda":
                torch.set_default_device("cuda")
            elif self.device.type == "mps":
                torch.set_default_device("mps")
            else:
                torch.set_default_device("cpu")

            # ------------------------
            # 4. 构建模型并加载权重
            # ------------------------
            self.model = create_model(hf_config).to(self.device)
            if not getattr(self.model, "supports_cuda_graphs", True):
                self.enforce_eager = True
            load_model(self.model, config.model, device=self.device)
            if config.weight_bits:
                count = quantize_model(
                    self.model, config.weight_bits, config.weight_group_size
                )
                logger.warning(
                    "Experimental int%d weight storage: packed %d layers; dense weights "
                    "are reconstructed per forward, and loading peak is unchanged",
                    config.weight_bits,
                    count,
                )

            # 如果用户通过环境变量要求某些层开启 debug 打点（用于逐层对比）
            # 格式: DV_DEBUG_LAYERS="25,26,27" 或者 "25-27"
            try:
                import os

                dbg = os.environ.get("DV_DEBUG_LAYERS", None)
                if dbg:
                    ids = []
                    for part in dbg.split(","):
                        part = part.strip()
                        if "-" in part:
                            a, b = part.split("-", 1)
                            ids.extend(list(range(int(a), int(b) + 1)))
                        else:
                            ids.append(int(part))
                    # 将对应层的 debug 打开
                    for i in ids:
                        if 0 <= i < len(self.model.layers):
                            try:
                                self.model.layers[i].debug = True
                                logging.info(f"Enabled DEBUG on layer {i}")
                            except Exception:
                                logger.exception(f"Failed to enable debug on layer {i}")
            except Exception:
                logger.exception("Error while parsing DV_DEBUG_LAYERS")

            # ------------------------
            # 5. 采样器 & KV cache & cudagraph
            # ------------------------
            self.sampler = Sampler()
            self.warmup_model()

            self.allocate_kv_cache()

            if not self.enforce_eager and self.device.type == "cuda":
                self.capture_cudagraph()

        finally:
            # Failed warmup/cache allocation must restore caller defaults too.
            torch.set_default_device(default_device)
            torch.set_default_dtype(default_dtype)

        # ------------------------
        # 6. 多卡共享内存逻辑，仅在 CUDA 下启用
        # ------------------------
        if self.device.type == "cuda" and self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            if hasattr(self, "shm"):
                try:
                    self.shm.close()
                except Exception:
                    pass
            try:
                dist.barrier()
            except Exception:
                pass
            if self.rank == 0 and hasattr(self, "shm"):
                try:
                    self.shm.unlink()
                except Exception:
                    pass
        self.__dict__.pop("graphs", None)
        self.__dict__.pop("graph_pool", None)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        try:
            dist.destroy_process_group()
        except Exception:
            pass

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4 : n + 4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4 : n + 4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        device = self.device.type
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        # Only CUDA sizes its KV cache from the warmup's peak memory, so only it
        # needs a full batch. On a CPU that batch took minutes.
        full_batch = device == "cuda"
        max_tokens = self.config.max_num_batched_tokens
        warmup_seq_len = min(
            512 if full_batch else 256, self.config.max_model_len, max_tokens
        )
        num_seqs = 1
        if full_batch:
            num_seqs = min(max_tokens // warmup_seq_len, self.config.max_num_seqs)

        seqs = [Sequence(token_ids=[0] * warmup_seq_len) for _ in range(num_seqs)]

        logger.info(
            f"Warmup model with {num_seqs} sequences of length {warmup_seq_len} on {device}"
        )

        # 4. 执行 warmup
        self.run(seqs, is_prefill=True)
        # 5. 清理 CUDA 内存
        if device == "cuda":
            torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        device = self.device

        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(
            hf_config,
            "head_dim",
            hf_config.hidden_size // hf_config.num_attention_heads,
        )

        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            # Keep modest headroom in addition to the measured warmup peak.
            # A fixed 10 GiB reserve made every smaller GPU's budget negative.
            safety_buffer = min(total // 20, 1024**3)
            used = total - free
            peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
            current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            block_bytes = (
                2
                * hf_config.num_hidden_layers
                * self.block_size
                * num_kv_heads
                * head_dim
                * hf_config.torch_dtype.itemsize
            )

            # Only reserve additional transient memory above live allocations;
            # an allocator-stat discrepancy must not increase the cache budget.
            transient = max(0, peak - current)
            available = int(
                total * config.gpu_memory_utilization - used - safety_buffer - transient
            )
            config.num_kvcache_blocks = available // block_bytes
            if config.num_kvcache_blocks < 1:
                raise RuntimeError(
                    "Insufficient CUDA memory for one KV-cache block: "
                    f"budget={available} bytes, block={block_bytes} bytes. "
                    "Use a smaller model or reduce other GPU memory use."
                )
        elif config.num_kvcache_blocks > 0:
            # 显式指定了 KV cache 块数（例如 server 的 --kv-blocks），直接使用
            logger.info(
                f"{device.type} device: using configured KV cache blocks "
                f"{config.num_kvcache_blocks}"
            )
        elif device.type == "mps":
            # MPS (Apple Metal) 内存受限，使用较小的 KV cache
            # Qwen3-0.6B 模型，block_size=256，约 2 个块就够了
            config.num_kvcache_blocks = min(4, config.max_model_len // self.block_size)
            logging.info(
                f"MPS device: limiting KV cache blocks to {config.num_kvcache_blocks}"
            )
        else:
            # CPU 直接固定大小
            config.num_kvcache_blocks = min(64, config.max_model_len // self.block_size)

        assert config.num_kvcache_blocks > 0

        self.kv_cache = torch.empty(
            2,
            hf_config.num_hidden_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=hf_config.torch_dtype,
        )

        # log kv cache size
        total_bytes = self.kv_cache.numel() * self.kv_cache.element_size()
        logger.info(
            f"Allocated KV cache: {config.num_kvcache_blocks} blocks, "
            f"{total_bytes / (1024**3):.2f} GB on {device}"
        )

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [
            seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs
        ]

        # 根据 device 决定 pin_memory 和 non_blocking
        pin_memory = self.device.type == "cuda"
        non_blocking = self.device.type == "cuda"

        block_tables = torch.tensor(
            block_tables, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        pin_memory = self.device.type == "cuda"
        non_blocking = self.device.type == "cuda"

        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None

        for seq in seqs:
            count = seq.num_scheduled_tokens or (len(seq) - seq.num_cached_tokens)
            seqlen = seq.num_cached_tokens + count
            input_ids.extend(seq[seq.num_cached_tokens : seqlen])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if not seq.block_table:  # warmup
                continue
            for position in range(seq.num_cached_tokens, seqlen):
                block_id = seq.block_table[position // self.block_size]
                slot_mapping.append(
                    block_id * self.block_size + position % self.block_size
                )
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            # Only a suffix reads cached pages. Fresh prefills keep the plain
            # flash-attn path, which older versions need (no paged prefill).
            block_tables = self.prepare_block_tables(seqs)

        cu_seqlens_q_host = tuple(cu_seqlens_q)
        cu_seqlens_k_host = tuple(cu_seqlens_k)
        slot_mapping_host = tuple(slot_mapping)
        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            cu_seqlens_q_host=cu_seqlens_q_host,
            cu_seqlens_k_host=cu_seqlens_k_host,
            slot_mapping_host=slot_mapping_host,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        pin_memory = self.device.type == "cuda"
        non_blocking = self.device.type == "cuda"

        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []

        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )

        block_tables = self.prepare_block_tables(seqs)

        context_lens_host = tuple(context_lens)
        slot_mapping_host = tuple(slot_mapping)
        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        context_lens = torch.tensor(
            context_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)

        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            context_lens_host=context_lens_host,
            slot_mapping_host=slot_mapping_host,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]

        # 只有 CUDA 时使用 pin_memory / non_blocking
        pin_memory = self.device.type == "cuda"
        non_blocking = self.device.type == "cuda"

        temperatures = torch.tensor(
            temperatures, dtype=torch.float32, pin_memory=pin_memory
        ).to(self.device, non_blocking=non_blocking)
        return temperatures

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        dump_path: str = None,
    ):
        device_type = self.device.type  # 根据初始化的 device 判断

        # 如果是 prefill、强制 eager、batch 太大，或者不是 CUDA，则直接推理
        if (
            is_prefill
            or self.enforce_eager
            or input_ids.size(0) > 512
            or device_type != "cuda"
        ):
            hidden = self.model(input_ids, positions, dump_path=dump_path)
            if is_prefill:
                indices = (get_context().cu_seqlens_q[1:] - 1).long()
                return self.model.compute_logits(hidden, indices=indices)
            return self.model.compute_logits(hidden, all_tokens=True)

        # 只有 CUDA 才走 cudagraph
        bs = input_ids.size(0)
        context = get_context()
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        graph_vars = self.graph_vars

        # 将输入复制到 graph 变量
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][
            :bs, : context.block_tables.size(1)
        ] = context.block_tables

        # replay cudagraph
        graph.replay()

        # 返回 logits
        return self.model.compute_logits(graph_vars["outputs"][:bs], all_tokens=True)

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool, dump_path=None):
        if not seqs:
            return []
        try:
            inputs, positions = (
                self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            )
            logits = self.run_model(inputs, positions, is_prefill, dump_path=dump_path)
            if logits is None or logits.ndim != 2 or logits.shape[0] != len(seqs):
                raise RuntimeError(
                    "model must return one next-token logit row per sequence"
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("model produced nonfinite logits")
            if self.rank != 0:
                return None
            ready = [
                i
                for i, seq in enumerate(seqs)
                if not is_prefill
                or seq.num_cached_tokens
                + (seq.num_scheduled_tokens or len(seq) - seq.num_cached_tokens)
                == len(seq)
            ]
            result = [None] * len(seqs)
            if ready:
                tokens = self.sampler(
                    logits[ready], seqs=[seqs[i] for i in ready]
                ).tolist()
                if len(tokens) != len(ready):
                    raise RuntimeError("sampler omitted a sequence")
                for i, token in zip(ready, tokens):
                    result[i] = token
            return result
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
