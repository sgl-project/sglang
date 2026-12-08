"""Single-GPU harness for Ergo layer tests against `ergo_naive_reference`.

Builds Ergo modules (attention, feed-forward, whole blocks) at TP1 or as one
rank of an all-reduce EP group, loads checkpoint-format weights into them
(random, or a layer of a real checkpoint directory), runs attention on the
Triton backend over a hybrid sliding-window pool, and builds the naive
reference's state for the same weights. MXFP4 expert stacks reach the reference
dequantized one expert at a time.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Optional

import torch

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    _dequant_mxfp4_to_bf16_torch,
    quantize_to_mxfp4,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import ergo
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test import ergo_naive_reference as naive

# Env var naming a checkpoint directory that holds at least the shards of
# layers 0-3 (plus config.json and model.safetensors.index.json).
PARTIAL_CHECKPOINT_ENV = "SGLANG_ERGO_PARTIAL_CKPT"

SMALL_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 1024,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-12,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 64,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 256,
    "moe_routed_scaling_factor": 2.0,
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
}


# --------------------------------------------------------------------------- #
# Configs and contexts
# --------------------------------------------------------------------------- #


def ergo_config(config: dict) -> ErgoConfig:
    return ErgoConfig(**config)


def naive_config(config: dict) -> naive.NaiveErgoConfig:
    return naive.NaiveErgoConfig(config)


@contextlib.contextmanager
def ergo_context(*, ep_size: int = 1, ep_rank: int = 0):
    """Module construction and forward as one rank of TP = EP = ``ep_size``
    with all-reduce EP (``--moe-a2a-backend none``) on the Triton MoE runner;
    the caller sums the ranks' routed outputs in place of the all-reduce."""
    groups = {}
    if ep_size > 1:
        # Stand-ins of the rank's groups: construction reads their widths, and
        # no collective runs (the caller does the all-reduce's sum).
        group = SimpleNamespace(world_size=ep_size, rank_in_group=ep_rank)
        groups = dict(tp_group=group, attn_tp_group=group, moe_ep_group=group)
    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.TRITON,
            a2a_backend=MoeA2ABackend.NONE,
        ),
        get_parallel().override(
            moe_ep_size=ep_size,
            moe_ep_rank=ep_rank,
            moe_tp_size=1,
            moe_tp_rank=0,
            tp_size=ep_size,
            tp_rank=ep_rank,
            attn_tp_size=ep_size,
            attn_tp_rank=ep_rank,
            attn_dcp_rank=0,
            enable_shared_experts_attn_tp=False,
            enable_dp_lm_head=False,
            **groups,
        ),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        yield


# --------------------------------------------------------------------------- #
# Checkpoint-format weights
# --------------------------------------------------------------------------- #


def _gaussian(gen, *shape, std):
    return torch.randn(shape, generator=gen) * std


def random_layer_weights(config: dict, layer_id: int, seed: int) -> dict:
    """Checkpoint-format tensors of one Ergo layer (names below `layers.<id>.`);
    routed experts as MXFP4 (packed E2M1 + UE8M0 `_scale`), the rest BF16 with
    fp32 norms, as `Amazon-FMR/Ergo` stores them."""
    gen = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    num_q = config["num_attention_heads"] * head_dim
    num_kv = config["num_key_value_heads"] * head_dim

    def bf16(*shape, fan_in):
        return _gaussian(gen, *shape, std=fan_in**-0.5).bfloat16()

    def norm(*shape):
        return (1.0 + 0.1 * torch.randn(shape, generator=gen)).float()

    w = {
        "attention_norm.weight": norm(hidden),
        "attention.wqkv.weight": bf16(num_q + 2 * num_kv, hidden, fan_in=hidden),
        "attention.wo.weight": bf16(hidden, num_q, fan_in=num_q),
        "attention.q_norm.weight": norm(head_dim),
        "attention.k_norm.weight": norm(head_dim),
        "post_attention_norm.weight": norm(hidden),
        "post_attention_residual.scale": torch.randn(hidden, generator=gen),
        "ffn_norm.weight": norm(hidden),
        "post_ffn_norm.weight": norm(hidden),
        "post_ffn_residual.scale": torch.randn(hidden, generator=gen),
    }
    if layer_id < config["num_dense_blocks"]:
        width = config["first_dense_intermediate_size"]
        w["feed_forward.up.weight"] = bf16(width, hidden, fan_in=hidden)
        w["feed_forward.down.weight"] = bf16(hidden, width, fan_in=width)
        return w
    num_experts = config["num_experts"]
    inter = config["moe_intermediate_size"]
    shared = config["shared_intermediate_size"]
    up, up_scale = quantize_to_mxfp4(
        _gaussian(gen, num_experts, inter, hidden, std=hidden**-0.5)
    )
    down, down_scale = quantize_to_mxfp4(
        _gaussian(gen, num_experts, hidden, inter, std=inter**-0.5)
    )
    w |= {
        # [hidden, num_experts], bf16-rounded as the trainer routes.
        "feed_forward.gate_kernel": bf16(hidden, num_experts, fan_in=hidden).float(),
        "feed_forward.router_bias": 0.1 * torch.randn(num_experts, generator=gen),
        "feed_forward.up_proj": up,
        "feed_forward.up_proj_scale": up_scale,
        "feed_forward.down_proj": down,
        "feed_forward.down_proj_scale": down_scale,
        "feed_forward.expert_output_norm.scale": norm(num_experts, hidden),
        # [in, out] in the checkpoint.
        "feed_forward.shared_up_proj": bf16(hidden, shared, fan_in=hidden),
        "feed_forward.shared_down_proj": bf16(shared, hidden, fan_in=shared),
        "feed_forward.shared_expert_output_norm.scale": norm(hidden),
    }
    return w


class Checkpoint:
    """Tensors of a (partial) sharded safetensors checkpoint, by name."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text())
        index = json.loads((self.path / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]

    def names(self, prefix: str) -> list[str]:
        return [n for n in self.weight_map if n.startswith(prefix)]

    def get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(
            str(self.path / self.weight_map[name]), framework="pt", device="cpu"
        ) as f:
            return f.get_tensor(name)

    def embedding_rows(self, token_ids: torch.Tensor) -> torch.Tensor:
        """fp32 rows of `tok_embeddings.weight` for these token ids."""
        from safetensors import safe_open

        name = "tok_embeddings.weight"
        with safe_open(
            str(self.path / self.weight_map[name]), framework="pt", device="cpu"
        ) as f:
            table = f.get_slice(name)
            return torch.stack([table[int(i) : int(i) + 1][0] for i in token_ids]).float()

    def layer_weights(self, layer_id: int) -> dict:
        """One layer's tensors by the name below `layers.<id>.`; an expert stack
        stored as slabs `<stack>[first:end]` is concatenated."""
        prefix = f"layers.{layer_id}."
        slabs: dict[str, list[tuple[int, torch.Tensor]]] = {}
        weights = {}
        for name in self.names(prefix):
            stack, first = ergo._split_expert_slab_name(name)
            if stack != name:
                slabs.setdefault(stack, []).append((first, self.get(name)))
            else:
                weights[name[len(prefix) :]] = self.get(name)
        for stack, parts in slabs.items():
            parts.sort(key=lambda p: p[0])
            weights[stack[len(prefix) :]] = torch.cat([t for _, t in parts])
        return weights


def partial_checkpoint() -> Optional[Checkpoint]:
    import os

    path = os.environ.get(PARTIAL_CHECKPOINT_ENV)
    return Checkpoint(path) if path else None


# --------------------------------------------------------------------------- #
# Loading weights into Ergo modules
# --------------------------------------------------------------------------- #


def load_into(block: torch.nn.Module, weights: dict, *, prefix: str = "") -> None:
    """Load checkpoint-format `weights` (names relative to `block`, `prefix`
    stripped) through the Ergo loader's own helpers, then, in the model
    loader's order, run the model's per-module post-load step (residual blend
    coefficients, routed-expert kernels) and the quant methods' post-load
    processing."""
    for name, weight in weights.items():
        if not name.startswith(prefix):
            continue
        name = name[len(prefix) :]
        module_name, _, leaf_name = name.rpartition(".")
        module = block.get_submodule(module_name) if module_name else block
        if isinstance(module, ergo.ErgoMoEFeedForward) and leaf_name in (
            ergo._expert_stack_params(module)
        ):
            ergo._load_experts(
                module, leaf_name=leaf_name, experts=weight, first_expert_id=0
            )
        else:
            ergo._load_checkpoint_weight(
                module, leaf_name=leaf_name, weight=weight.cuda()
            )
    for module in block.modules():
        ergo.post_load_module(module)
    DefaultModelLoader.postprocess_weights(block, torch.device("cuda"))


# --------------------------------------------------------------------------- #
# Naive reference state
# --------------------------------------------------------------------------- #


class LazyDequantExperts:
    """`stack[e]`: expert e of an MXFP4 [E, N, K/2] stack, dequantized to BF16
    and transposed to the naive reference's [K, N] (in, out) layout."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor):
        self.packed = packed
        self.scale = scale
        self.cache: dict[int, torch.Tensor] = {}

    def __getitem__(self, e: int) -> torch.Tensor:
        if e not in self.cache:
            self.cache[e] = (
                _dequant_mxfp4_to_bf16_torch(
                    self.packed[e].cuda(), self.scale[e].cuda()
                )
                .t()
                .contiguous()
            )
        return self.cache[e]


def naive_layer_state(layer_id: int, weights: dict) -> dict:
    """The naive reference's `layers.<id>.*` entries for one layer's
    checkpoint-format weights, on the GPU."""
    state = {}
    for name, weight in weights.items():
        if name.endswith(("up_proj_scale", "down_proj_scale")):
            continue
        if name in ("feed_forward.up_proj", "feed_forward.down_proj"):
            if weight.dtype == torch.uint8:
                value = LazyDequantExperts(weight, weights[f"{name}_scale"])
            else:
                value = weight.cuda()
        else:
            value = weight.cuda()
        state[f"layers.{layer_id}.{name}"] = value
    return state


def naive_param(state: dict, layer_id: int) -> Callable[[str], torch.Tensor]:
    return lambda name: state[f"layers.{layer_id}.{name}"]


def naive_block(
    config: naive.NaiveErgoConfig,
    state: dict,
    layer_id: int,
    residual: torch.Tensor,
    *,
    with_ffn_input: bool = False,
):
    """One decoder layer of `naive_forward_logits` on one sequence's fp32
    residual stream [L, H]; returns the new residual stream (and, with
    `with_ffn_input`, the feed-forward's input in the compute dtype)."""
    p = naive_param(state, layer_id)
    cd = config.compute_dtype
    freqs_cis = naive._precompute_freqs_cis(
        config.head_dim, config.max_position_embeddings, config.rope_theta
    ).to(residual.device)
    x = naive._rms_norm(residual, p("attention_norm.weight"), config.rms_norm_eps)
    attn_out = naive_attention(config, state, layer_id, x.to(cd), freqs_cis).float()
    attn_out = naive._rms_norm(
        attn_out, p("post_attention_norm.weight"), config.rms_norm_eps
    )
    h = naive._gated_residual(attn_out, residual, p("post_attention_residual.scale"))
    x = naive._rms_norm(h, p("ffn_norm.weight"), config.rms_norm_eps)
    ffn_out = naive._feed_forward(x.to(cd), config=config, layer=layer_id, p=p).float()
    ffn_out = naive._rms_norm(ffn_out, p("post_ffn_norm.weight"), config.rms_norm_eps)
    out = naive._gated_residual(ffn_out, h, p("post_ffn_residual.scale"))
    return (out, x.to(cd)) if with_ffn_input else out


def routing_ids(
    config: naive.NaiveErgoConfig, state: dict, layer_id: int, x: torch.Tensor
) -> torch.Tensor:
    """The naive router's experts for each row of the feed-forward input x,
    sorted: [rows, top_k]."""
    p = naive_param(state, layer_id)
    scores = torch.sigmoid(x.float() @ p("feed_forward.gate_kernel").float())
    if config.use_router_bias:
        scores = scores + p("feed_forward.router_bias").float()
    return scores.topk(config.top_k, dim=-1).indices.sort(dim=-1).values


def naive_attention(config, state, layer_id, x, freqs_cis=None) -> torch.Tensor:
    p = naive_param(state, layer_id)
    if freqs_cis is None:
        freqs_cis = naive._precompute_freqs_cis(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        ).to(x.device)
    return naive._attention(
        x,
        config=config,
        layer=layer_id,
        wqkv=p("attention.wqkv.weight"),
        wo=p("attention.wo.weight"),
        q_norm=p("attention.q_norm.weight"),
        k_norm=p("attention.k_norm.weight"),
        freqs_cis=freqs_cis,
    )


# --------------------------------------------------------------------------- #
# Hybrid sliding-window KV pool + Triton attention backend
# --------------------------------------------------------------------------- #


class HybridAttentionRig:
    """A unified pool with Ergo's split (global layers full, the others in one
    window sub-pool of `local_attention_window - 1`), the Triton backend over
    it, and requests whose ids it allocates. The cache holds `kv_cache_dtype`."""

    def __init__(
        self,
        config: dict,
        *,
        max_context: int,
        num_rows: int = 4,
        kv_cache_dtype: torch.dtype = torch.bfloat16,
    ):
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            WindowLayers,
            kv_layer_decls,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
            DenseAttentionCase,
            MockModelRunner,
            TinyModelConfig,
        )

        num_layers = config["num_hidden_layers"]
        every = config["global_attention_every_n_layers"]
        # The runner's window (pool and decode reads), as the model states it.
        window = ergo.ErgoForCausalLM.get_attention_sliding_window_size(
            SimpleNamespace(config=ergo_config(config))
        )
        heads = config["num_attention_heads"]
        kv_heads = config["num_key_value_heads"]
        head_dim = config["head_dim"]
        geometry = MHAGeometry(
            head_num=kv_heads,
            head_dim=head_dim,
            v_head_dim=head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
        decls = kv_layer_decls(
            full_layer_ids=tuple(i for i in range(num_layers) if (i + 1) % every == 0),
            full_geometry=geometry,
            windows=[
                WindowLayers(
                    layer_ids=tuple(
                        i for i in range(num_layers) if (i + 1) % every != 0
                    ),
                    geometry=geometry,
                    window=window,
                )
            ],
        )
        plan = plan_kv_storage(decls, page_size=1)
        tokens = num_rows * max_context + 16
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=tokens,
                window_tokens=tokens,
                state_slots=0,
                max_running_requests=num_rows,
                context_len=max_context,
                req_to_token_row_width=max_context,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cuda",
                start_layer=0,
                end_layer=num_layers,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=num_rows,
                lazy_compaction=True,
            ),
        )
        case = DenseAttentionCase(
            name="ergo",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=heads,
            num_kv_heads=kv_heads,
            page_size=1,
            prefix_lens=(0,) * num_rows,
            sliding_window_size=window,
        )
        runner = MockModelRunner(
            case=case,
            model_config=TinyModelConfig(
                num_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                hidden_size=config["hidden_size"],
                context_len=max_context,
                sliding_window_size=window,
            ),
            dtype=torch.bfloat16,
            device="cuda",
            max_context_len=max_context,
            head_dim=head_dim,
            runner_batch_size=num_rows,
        )
        self.allocator = storage.allocator
        runner.req_to_token_pool = storage.requests
        runner.token_to_kv_pool = self.allocator.get_kvcache()
        runner.token_to_kv_pool_allocator = self.allocator
        runner.sliding_window_size = window
        runner.kv_cache_dtype = kv_cache_dtype
        runner.init_runner_ids()
        self.runner = runner
        self.backend = TritonAttnBackend(runner)
        runner.runner_ids.bind_and_verify_backends([self.backend])
        self.ids: dict[int, torch.Tensor] = {}

    def add_request(self, row: int, length: int) -> None:
        self.ids[row] = self.allocator.alloc(length)
        self.runner.req_to_token_pool.req_to_token[row, :length] = self.ids[row].to(
            torch.int32
        )

    def batch(self, rows, prefix_lens, input_lens, *, decode: bool = False):
        """A ForwardBatch writing tokens [prefix, prefix + n) of each row, with
        its attention metadata built."""
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        mode = ForwardMode.DECODE if decode else ForwardMode.EXTEND
        seq_lens = [p + n for p, n in zip(prefix_lens, input_lens)]
        positions = [p + i for p, n in zip(prefix_lens, input_lens) for i in range(n)]
        out = torch.cat(
            [self.ids[r][p : p + n] for r, p, n in zip(rows, prefix_lens, input_lens)]
        )
        batch = ForwardBatch(
            forward_mode=mode,
            batch_size=len(rows),
            input_ids=torch.zeros(len(positions), dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.tensor(rows, dtype=torch.int32, device="cuda"),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            out_cache_loc=out,
            seq_lens_sum=sum(seq_lens),
            positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
        )
        self.runner.runner_ids.bind_own_plan(batch)
        if not decode:
            batch.extend_prefix_lens = torch.tensor(
                prefix_lens, dtype=torch.int32, device="cuda"
            )
            batch.extend_prefix_lens_cpu = list(prefix_lens)
            batch.extend_seq_lens = torch.tensor(
                input_lens, dtype=torch.int32, device="cuda"
            )
            batch.extend_seq_lens_cpu = list(input_lens)
            batch.extend_num_tokens = sum(input_lens)
        self.backend.init_forward_metadata(batch)
        return batch

    @contextlib.contextmanager
    def forward(self):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        with torch.no_grad(), forward_context(ForwardContext(attn_backend=self.backend)):
            yield


def schedule(lengths: dict[int, int], chunks: Iterable[int], decode_steps: int):
    """Steps (rows, prefix_lens, input_lens, decode) covering each row's first
    `length - decode_steps` tokens in extend chunks of the given sizes, then
    `decode_steps` decode steps of one token per row."""
    rows = sorted(lengths)
    done = {r: 0 for r in rows}
    steps = []
    for chunk in chunks:
        active = [r for r in rows if done[r] < lengths[r] - decode_steps]
        if not active:
            break
        n = [min(chunk, lengths[r] - decode_steps - done[r]) for r in active]
        steps.append((active, [done[r] for r in active], n, False))
        for r, k in zip(active, n):
            done[r] += k
    assert all(done[r] == lengths[r] - decode_steps for r in rows), done
    for _ in range(decode_steps):
        steps.append((rows, [done[r] for r in rows], [1] * len(rows), True))
        for r in rows:
            done[r] += 1
    return steps


def gather_rows(full: dict[int, torch.Tensor], rows, prefix_lens, input_lens):
    """Rows [prefix, prefix + n) of each row's [L, ...] tensor, concatenated."""
    return torch.cat(
        [full[r][p : p + n] for r, p, n in zip(rows, prefix_lens, input_lens)]
    )


# --------------------------------------------------------------------------- #
# Error metrics
# --------------------------------------------------------------------------- #


def errors(actual: torch.Tensor, expected: torch.Tensor) -> SimpleNamespace:
    """max abs error, max abs error / max |expected|, and cosine similarity."""
    a = actual.float().flatten()
    e = expected.float().flatten()
    max_abs = (a - e).abs().max().item()
    scale = e.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(a, e, dim=0).item()
    rows_a = actual.float().reshape(actual.shape[0], -1)
    rows_e = expected.float().reshape(expected.shape[0], -1)
    row_rel = (rows_a - rows_e).norm(dim=-1) / rows_e.norm(dim=-1).clamp_min(1e-30)
    return SimpleNamespace(
        max_abs=max_abs,
        max_rel=max_abs / scale if scale else math.inf,
        cos=cos,
        row_rel=row_rel,
        median_row_rel=row_rel.median().item(),
        max_row_rel=row_rel.max().item(),
    )


def mxfp4_config() -> Mxfp4Config:
    return Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
