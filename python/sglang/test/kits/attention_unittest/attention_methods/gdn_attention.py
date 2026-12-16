from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.selection import (
    LinearAttnFamily,
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    select_linear_attn_backends,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    MHATokenToKVPool,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    get_parallel,
    get_server_args,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

_parallel_override = get_parallel().override(attn_tp_size=1)
_parallel_override.__enter__()

DEFAULT_HEAD_K_DIM = 32
DEFAULT_HEAD_V_DIM = 32
DEFAULT_MAX_CONTEXT_LEN = 64
DEFAULT_DTYPE = torch.bfloat16
DEFAULT_DEVICE = "cuda"
GDN_ATOL = 3e-2
GDN_RTOL = 3e-2
GDN_TREE_ATOL = 5e-2


@dataclass(frozen=True)
class GDNAttentionCase:
    name: str
    backend: str
    forward_mode: ForwardMode
    num_k_heads: int
    num_v_heads: int
    page_size: int
    prefix_lens: tuple[int, ...]
    extend_lens: tuple[int, ...] = ()
    linear_attn_prefill_backend: str | None = None
    linear_attn_verify_backend: str | None = None
    mis_delimiter_indices: tuple[tuple[int, ...], ...] = ()
    conv_history_weight: float = 0.0
    enable_deterministic_inference: bool = False

    @property
    def batch_size(self) -> int:
        return len(self.prefix_lens)

    @property
    def input_lens(self) -> tuple[int, ...]:
        if self.forward_mode.is_decode():
            return (1,) * self.batch_size
        return self.extend_lens

    @property
    def seq_lens(self) -> tuple[int, ...]:
        return tuple(p + q for p, q in zip(self.prefix_lens, self.input_lens))

    @property
    def num_input_tokens(self) -> int:
        return sum(self.input_lens)


def make_gdn_cases(backend: str) -> tuple[GDNAttentionCase, ...]:
    common = dict(backend=backend, num_k_heads=2, num_v_heads=2)
    return (
        GDNAttentionCase(
            name="gdn_extend_page_size_1",
            forward_mode=ForwardMode.EXTEND,
            page_size=1,
            prefix_lens=(2, 4),
            extend_lens=(3, 1),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_zero_prefix_exact_page",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(0,),
            extend_lens=(16,),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_zero_prefix_input_page_edges",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(0, 0, 0),
            extend_lens=(15, 16, 17),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_prefix_exact_page",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(16,),
            extend_lens=(2,),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_total_exact_page",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(8,),
            extend_lens=(8,),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_cross_page_boundary",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(15,),
            extend_lens=(2,),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_ragged_page_boundary",
            forward_mode=ForwardMode.EXTEND,
            page_size=16,
            prefix_lens=(0, 8, 16),
            extend_lens=(15, 8, 1),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_extend_page32_cross_boundary",
            forward_mode=ForwardMode.EXTEND,
            page_size=32,
            prefix_lens=(31,),
            extend_lens=(2,),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_decode_page_boundary",
            forward_mode=ForwardMode.DECODE,
            page_size=16,
            prefix_lens=(14, 15, 16),
            **common,
        ),
        GDNAttentionCase(
            name="gdn_decode_bsz1_nonzero_prefix",
            forward_mode=ForwardMode.DECODE,
            page_size=16,
            prefix_lens=(7,),
            **common,
        ),
    )


class TinyGDNModelConfig:
    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        context_len: int,
    ):
        self.attention_arch = AttentionArch.MHA
        self.context_len = context_len
        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_heads
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        self.swa_v_head_dim = head_dim
        self.is_encoder_decoder = False
        self.is_multimodal = False
        self.model_is_mrope = False
        self.is_generation = True
        self.quantization = None
        self.is_hybrid_swa = False
        self.is_local_attention_model = False
        self.attention_chunk_size = None
        self.sliding_window_size = None
        self.hf_config = SimpleNamespace(architectures=["TinyGDNForCausalLM"])
        self.hf_config.get_text_config = lambda: self.hf_config
        self.hf_text_config = self.hf_config
        self.linear_attn_registry_result = None

    def get_max_num_attention_heads(self) -> int:
        return self.num_attention_heads

    def get_num_kv_heads(self, tp_size: int, dcp_size: int = 1) -> int:
        kv_tp_size = tp_size // dcp_size
        assert self.num_key_value_heads % kv_tp_size == 0
        return self.num_key_value_heads // kv_tp_size


class MockGDNModelRunner(ModelRunner):
    def __init__(
        self,
        *,
        case: GDNAttentionCase,
        model_config: TinyGDNModelConfig,
        dtype: torch.dtype,
        device: str,
        max_context_len: int,
        head_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        disable_cuda_graph: bool = True,
        disable_piecewise_cuda_graph: bool = True,
        runner_batch_size: int | None = None,
    ):
        pool_batch_size = runner_batch_size or case.batch_size
        self.device = device
        self.dtype = dtype
        self.kv_cache_dtype = dtype
        self.kv_cache_dtype_str = "auto"
        # This runner's own resolved backends (production stamps these in
        # ModelRunner.initialize); a draft runner would carry its own.
        self.prefill_attention_backend_str = case.backend
        self.decode_attention_backend_str = case.backend
        self.draft_attention_backend = None
        self.gpu_id = 0
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.canary_manager = None
        self.page_size = case.page_size
        self.model_config = model_config
        speculative_num_draft_tokens = (
            case.input_lens[0]
            if case.forward_mode.is_target_verify()
            or case.forward_mode.is_draft_extend_v2()
            else 0
        )
        self._server_args_override = get_context().override_server_args(
            attention_backend=case.backend,
            chunked_prefill_size=-1,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(
                    backend=Backend.DISABLED if disable_cuda_graph else Backend.FULL,
                ),
                prefill=PhaseConfig(
                    backend=(
                        Backend.DISABLED
                        if (disable_cuda_graph or disable_piecewise_cuda_graph)
                        else Backend.TC_PIECEWISE
                    ),
                ),
            ),
            dllm_algorithm=None,
            dllm_algorithm_config=None,
            enable_deterministic_inference=case.enable_deterministic_inference,
            enable_mis=bool(case.mis_delimiter_indices),
            linear_attn_backend="triton",
            linear_attn_decode_backend=None,
            linear_attn_prefill_backend=case.linear_attn_prefill_backend,
            linear_attn_verify_backend=case.linear_attn_verify_backend,
            max_running_requests=None,
            revision=None,
            speculative_algorithm=None,
            speculative_eagle_topk=1 if case.forward_mode.is_target_verify() else 0,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            speculative_num_steps=max(0, speculative_num_draft_tokens - 1),
            triton_attention_num_kv_splits=8,
            triton_attention_split_tile_size=None,
            # Pin the lazy mamba_cache_chunk_size property cache: production
            # derives it from hf_config + page_size, which needs a real model.
            _mamba_cache_chunk_size=64,
        )
        self._server_args_override.install()
        self.server_args = get_server_args()
        cache_shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=case.num_v_heads * head_v_dim,
            n_groups=case.num_k_heads,
            num_heads=case.num_v_heads,
            head_dim=head_v_dim,
            state_size=head_k_dim,
            conv_kernel=2,
        )
        temporal_state_dtype = (
            dtype
            if case.linear_attn_prefill_backend == "flashinfer"
            and torch.cuda.get_device_capability()[0] >= 10
            else torch.float32
        )
        cache_params = Mamba2CacheParams(
            shape=cache_shape,
            layers=[0],
            dtype=Mamba2StateDType(conv=dtype, temporal=temporal_state_dtype),
        )
        self.req_to_token_pool = HybridReqToTokenPool(
            size=pool_batch_size,
            mamba_size=pool_batch_size,
            mamba_spec_state_size=pool_batch_size,
            row_width=max_context_len,
            device=device,
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=[0],
            enable_mamba_extra_buffer=False,
            speculative_num_draft_tokens=speculative_num_draft_tokens or None,
            enable_overlap_schedule=False,
        )
        max_token_loc = case.page_size + pool_batch_size * max_context_len
        self.token_to_kv_pool = MHATokenToKVPool(
            size=max_token_loc + case.page_size,
            page_size=case.page_size,
            dtype=dtype,
            head_num=model_config.num_key_value_heads,
            head_dim=head_dim,
            layer_num=1,
            device=device,
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        self.req_to_token_pool.state.bind_routes(self.token_to_kv_pool.layer_router)
        # A static allocator: ids index the pools as they are.
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=case.page_size,
            get_kvcache=lambda: self.token_to_kv_pool,
            hands_out_virtual_ids=False,
            state_id_spaces=lambda: {},
            request_id_spaces=lambda: {},
        )
        self.is_draft_worker = False
        self.init_runner_ids()
        self.attention_chunk_size = None
        self.hisparse_coordinator = None
        self.init_new_workspace = False
        self.is_hybrid_swa = False
        self.sliding_window_size = None
        self.use_mla_backend = False
        self._kernel_warmed_up = True

    @property
    def hybrid_gdn_config(self):
        return None

    @property
    def hybrid_lightning_config(self):
        return None

    @property
    def kimi_linear_config(self):
        return None

    @property
    def linear_attn_model_spec(self):
        return None

    @property
    def mamba2_config(self):
        return None

    @property
    def mambaish_config(self):
        return None


class ProjectedGDNAttention(nn.Module):
    def __init__(
        self,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device: str,
        conv_history_weight: float = 0.0,
    ):
        super().__init__()
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        mixed_qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
        conv_weights = torch.zeros(mixed_qkv_dim, 2, dtype=dtype, device=device)
        conv_weights[:, 0] = conv_history_weight
        conv_weights[:, 1] = 1
        self.A_log = nn.Parameter(
            torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.1
        )
        self.dt_bias = nn.Parameter(
            torch.randn(num_v_heads, dtype=dtype, device=device) * 0.1
        )
        self.attn = RadixLinearAttention(
            layer_id=0,
            num_q_heads=num_k_heads,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_q_dim=head_k_dim,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_weights=conv_weights.contiguous(),
            bias=None,
            activation=None,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )

    @property
    def mixed_qkv_dim(self) -> int:
        return (
            2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim
        )

    def split_qkv(self, mixed_qkv: torch.Tensor):
        q, k, v = torch.split(
            mixed_qkv,
            [
                self.num_k_heads * self.head_k_dim,
                self.num_k_heads * self.head_k_dim,
                self.num_v_heads * self.head_v_dim,
            ],
            dim=-1,
        )
        q = q.view(1, mixed_qkv.shape[0], self.num_k_heads, self.head_k_dim)
        k = k.view(1, mixed_qkv.shape[0], self.num_k_heads, self.head_k_dim)
        v = v.view(1, mixed_qkv.shape[0], self.num_v_heads, self.head_v_dim)
        return q, k, v

    def forward(
        self,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ):
        return self.attn(forward_batch, mixed_qkv=mixed_qkv, a=a, b=b)


class ReferenceGDNAttention(nn.Module):
    def __init__(
        self,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device: str,
    ):
        super().__init__()
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.A_log = nn.Parameter(
            torch.empty(num_v_heads, dtype=torch.float32, device=device)
        )
        self.dt_bias = nn.Parameter(
            torch.empty(num_v_heads, dtype=dtype, device=device)
        )

    @property
    def mixed_qkv_dim(self) -> int:
        return (
            2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim
        )

    def split_qkv(self, mixed_qkv: torch.Tensor):
        q, k, v = torch.split(
            mixed_qkv,
            [
                self.num_k_heads * self.head_k_dim,
                self.num_k_heads * self.head_k_dim,
                self.num_v_heads * self.head_v_dim,
            ],
            dim=-1,
        )
        q = q.view(1, mixed_qkv.shape[0], self.num_k_heads, self.head_k_dim)
        k = k.view(1, mixed_qkv.shape[0], self.num_k_heads, self.head_k_dim)
        v = v.view(1, mixed_qkv.shape[0], self.num_v_heads, self.head_v_dim)
        return q, k, v


@dataclass
class GDNAttentionFixture:
    case: GDNAttentionCase
    runner: MockGDNModelRunner
    backend: HybridLinearAttnBackend
    actual_module: ProjectedGDNAttention
    reference_module: ReferenceGDNAttention
    forward_batch: ForwardBatch
    mixed_qkv: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


@dataclass
class GDNReferenceOutput:
    output: torch.Tensor
    final_states: torch.Tensor


def _token_loc(req_idx: int, pos: int, *, page_size: int, max_context_len: int) -> int:
    return page_size + req_idx * max_context_len + pos


def _make_forward_batch(
    case: GDNAttentionCase,
    runner: MockGDNModelRunner,
    *,
    max_context_len: int,
    device: str,
    loc_fn=None,
) -> ForwardBatch:
    seq_lens = case.seq_lens
    input_lens = case.input_lens
    req_pool_indices = torch.arange(case.batch_size, dtype=torch.int32, device=device)
    out_cache_locs: list[int] = []
    positions: list[int] = []

    if loc_fn is None:

        def loc_fn(req_idx: int, pos: int) -> int:
            return _token_loc(
                req_idx,
                pos,
                page_size=case.page_size,
                max_context_len=max_context_len,
            )

    mamba_indices = torch.arange(
        1, case.batch_size + 1, dtype=torch.int32, device=device
    )
    runner.req_to_token_pool.req_index_to_mamba_index_mapping[req_pool_indices] = (
        mamba_indices
    )

    for req_idx, seq_len in enumerate(seq_lens):
        for pos in range(seq_len):
            runner.req_to_token_pool.req_to_token[req_idx, pos] = loc_fn(req_idx, pos)

        if case.forward_mode.is_decode():
            positions.append(seq_len - 1)
            out_cache_locs.append(loc_fn(req_idx, seq_len - 1))
        else:
            prefix_len = case.prefix_lens[req_idx]
            for offset in range(input_lens[req_idx]):
                positions.append(prefix_len + offset)
                out_cache_locs.append(loc_fn(req_idx, prefix_len + offset))

    batch = ForwardBatch(
        forward_mode=case.forward_mode,
        batch_size=case.batch_size,
        input_ids=torch.arange(case.num_input_tokens, dtype=torch.int64, device=device),
        req_pool_indices=req_pool_indices,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32, device="cpu"),
        out_cache_loc=torch.tensor(out_cache_locs, dtype=torch.int64, device=device),
        seq_lens_sum=sum(seq_lens),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        is_prefill_only=bool(case.mis_delimiter_indices),
        multi_item_delimiter_indices=(
            [
                torch.tensor(indices, dtype=torch.int64)
                for indices in case.mis_delimiter_indices
            ]
            if case.mis_delimiter_indices
            else None
        ),
    )
    # Production batches take their KV ids from a plan (`init_new`).
    runner.runner_ids.bind_own_plan(batch)

    if case.forward_mode.is_extend(include_draft_extend_v2=True):
        extend_seq_lens = torch.tensor(input_lens, dtype=torch.int32, device=device)
        batch.extend_prefix_lens = torch.tensor(
            case.prefix_lens, dtype=torch.int32, device=device
        )
        batch.extend_prefix_lens_cpu = list(case.prefix_lens)
        batch.extend_seq_lens = extend_seq_lens
        batch.extend_seq_lens_cpu = list(input_lens)
        batch.extend_start_loc = torch.zeros_like(extend_seq_lens)
        if case.batch_size > 1:
            batch.extend_start_loc[1:] = torch.cumsum(extend_seq_lens[:-1], dim=0)
        batch.extend_num_tokens = case.num_input_tokens

    return batch


def build_gdn_attention_fixture(
    testcase,
    case: GDNAttentionCase,
    *,
    head_k_dim: int = DEFAULT_HEAD_K_DIM,
    head_v_dim: int = DEFAULT_HEAD_V_DIM,
    max_context_len: int = DEFAULT_MAX_CONTEXT_LEN,
    dtype: torch.dtype = DEFAULT_DTYPE,
    device: str = DEFAULT_DEVICE,
    disable_cuda_graph: bool = True,
    disable_piecewise_cuda_graph: bool = True,
    runner_batch_size: int | None = None,
    loc_layout: str = "shuffled_pages",
) -> GDNAttentionFixture:
    seed = 4096 + len(case.name)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_config = TinyGDNModelConfig(
        num_heads=case.num_k_heads,
        head_dim=head_k_dim,
        context_len=max_context_len,
    )
    runner = MockGDNModelRunner(
        case=case,
        model_config=model_config,
        dtype=dtype,
        device=device,
        max_context_len=max_context_len,
        head_dim=head_k_dim,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        disable_cuda_graph=disable_cuda_graph,
        disable_piecewise_cuda_graph=disable_piecewise_cuda_graph,
        runner_batch_size=runner_batch_size,
    )
    try:
        full_backend = ATTENTION_BACKENDS[case.backend](runner)
    except (AssertionError, ImportError, ModuleNotFoundError) as exc:
        testcase.skipTest(f"{case.backend} backend is not available: {exc}")

    # Standing in for a runner's model scope: the configured kernels, without
    # a model's auto-default.
    configured = select_linear_attn_backends(
        launch=LinearAttnLaunch.from_published(),
        model=LinearAttnModelFacts(family=LinearAttnFamily.OTHER),
        platform=LinearAttnPlatformFacts.probe(),
    )
    with get_model().override(linear_attn_backends=configured):
        linear_backend = GDNAttnBackend(runner)
    if case.linear_attn_prefill_backend == "flashinfer":
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            FlashInferGDNKernel,
        )

        testcase.assertIsInstance(
            linear_backend.kernel_dispatcher.extend_kernel, FlashInferGDNKernel
        )
    backend = HybridLinearAttnBackend(full_backend, linear_backend, full_attn_layers=[])
    actual_module = ProjectedGDNAttention(
        num_k_heads=case.num_k_heads,
        num_v_heads=case.num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        dtype=dtype,
        device=device,
        conv_history_weight=case.conv_history_weight,
    )
    reference_module = ReferenceGDNAttention(
        num_k_heads=case.num_k_heads,
        num_v_heads=case.num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        dtype=dtype,
        device=device,
    )
    _copy_gdn_parameters(actual_module, reference_module)
    if case.mis_delimiter_indices:
        # Keep recurrent history strong so cross-item state leakage cannot hide
        # behind the normal random gate decay in short focused test sequences.
        with torch.no_grad():
            actual_module.A_log.fill_(-4.0)
            actual_module.dt_bias.fill_(-4.0)
        _copy_gdn_parameters(actual_module, reference_module)
    from .dense_attention import make_loc_fn as _dense_make_loc_fn

    loc_fn = _dense_make_loc_fn(
        loc_layout,
        batch_size=case.batch_size,
        seq_lens=case.seq_lens,
        prefix_lens=case.prefix_lens,
        page_size=case.page_size,
        max_context_len=max_context_len,
        seed=seed,
    )
    forward_batch = _make_forward_batch(
        case,
        runner,
        max_context_len=max_context_len,
        device=device,
        loc_fn=loc_fn,
    )
    mixed_qkv = torch.randn(
        case.num_input_tokens,
        actual_module.mixed_qkv_dim,
        dtype=dtype,
        device=device,
    )
    a = torch.randn(case.num_input_tokens, case.num_v_heads, dtype=dtype, device=device)
    b = torch.randn(case.num_input_tokens, case.num_v_heads, dtype=dtype, device=device)

    fixture = GDNAttentionFixture(
        case=case,
        runner=runner,
        backend=backend,
        actual_module=actual_module,
        reference_module=reference_module,
        forward_batch=forward_batch,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
    )
    # Seed per-request SSM state for prefix_lens > 0 so both the actual and
    # reference paths start from a non-trivial initial state — without this
    # the pool's zero state would make any case with a "prefix" match the
    # zero-prefix case trivially regardless of backend correctness.
    _populate_gdn_prefix_state(fixture)
    return fixture


def _copy_gdn_parameters(
    actual: ProjectedGDNAttention,
    reference: ReferenceGDNAttention,
):
    with torch.no_grad():
        reference.A_log.copy_(actual.A_log)
        reference.dt_bias.copy_(actual.dt_bias)


def _ssm_states(fixture: GDNAttentionFixture) -> torch.Tensor:
    return fixture.runner.req_to_token_pool.mamba_pool.mamba2_layer_cache(0).temporal


def _conv_states(fixture: GDNAttentionFixture) -> torch.Tensor:
    return fixture.runner.req_to_token_pool.mamba_pool.mamba2_layer_cache(0).conv[0]


def _populate_gdn_prefix_state(fixture: GDNAttentionFixture) -> None:
    """Seed the recurrent SSM state buffer with deterministic non-zero values
    for requests that have `prefix_lens > 0`. Without this both the actual
    backend and the pure-PyTorch reference would start from the pool's
    default zero state and the test would match trivially regardless of
    whether the backend honors the per-request initial state.

    Uses a case-derived seed and save/restores the global RNG so this does
    not perturb downstream randomness consumers in `build_*_attention_fixture`.
    """
    case = fixture.case
    cache_indices = fixture.runner.req_to_token_pool.req_index_to_mamba_index_mapping[
        fixture.forward_batch.req_pool_indices
    ]
    temporal = _ssm_states(fixture)
    device = temporal.device

    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device=device)
    try:
        seed = 5101 + len(case.name) * 17
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Scale down the seeded state so the bf16 recurrent kernel's
        # accumulation noise stays within the GDN tolerance for tree-verify
        # cases (the per-step gate decay keeps a real prefix state bounded
        # below O(1) in production, so 0.05 is conservative).
        prefix_scale = 0.05
        for req_idx, prefix_len in enumerate(case.prefix_lens):
            if prefix_len <= 0:
                continue
            state_idx = int(cache_indices[req_idx].item())
            slot_shape = temporal[state_idx].shape
            temporal[state_idx] = (
                torch.randn(slot_shape, dtype=temporal.dtype, device=device)
                * prefix_scale
            )
    finally:
        torch.random.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state, device=device)


def _clone_gdn_cache(fixture: GDNAttentionFixture):
    return _conv_states(fixture).clone(), _ssm_states(fixture).clone()


def _restore_gdn_cache(fixture: GDNAttentionFixture, cache) -> None:
    conv_states, ssm_states = cache
    _conv_states(fixture).copy_(conv_states)
    _ssm_states(fixture).copy_(ssm_states)


def _cache_indices(fixture: GDNAttentionFixture) -> torch.Tensor:
    return fixture.runner.req_to_token_pool.get_mamba_indices(
        fixture.forward_batch.req_pool_indices
    )


def run_gdn_fixture_eager(fixture: GDNAttentionFixture) -> torch.Tensor:
    with torch.no_grad(), forward_context(ForwardContext(attn_backend=fixture.backend)):
        fixture.backend.init_forward_metadata(fixture.forward_batch)
        return fixture.actual_module(
            fixture.forward_batch,
            fixture.mixed_qkv,
            fixture.a,
            fixture.b,
        )


def _pure_torch_gdn_gating(
    module: ReferenceGDNAttention,
    a: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = -torch.exp(module.A_log.float()) * torch.nn.functional.softplus(
        a.float() + module.dt_bias.float()
    )
    beta = torch.sigmoid(b.float())
    return g, beta


def _pure_torch_gdn_reference(
    fixture: GDNAttentionFixture,
    initial_ssm_states: torch.Tensor,
) -> GDNReferenceOutput:
    module = fixture.reference_module
    mixed_qkv = _pure_torch_mis_conv_reference(fixture)
    q, k, v = module.split_qkv(mixed_qkv)
    cache_indices = _cache_indices(fixture)
    g, beta = _pure_torch_gdn_gating(module, fixture.a, fixture.b)
    q = q.float()
    k = k.float()
    v = v.float()

    outputs = torch.zeros(
        1,
        fixture.case.num_input_tokens,
        fixture.case.num_v_heads,
        module.head_v_dim,
        dtype=torch.float32,
        device=fixture.runner.device,
    )
    final_states = initial_ssm_states.clone()
    q_head_ratio = fixture.case.num_v_heads // fixture.case.num_k_heads
    start = 0

    for req_idx, input_len in enumerate(fixture.case.input_lens):
        state_idx = cache_indices[req_idx]
        state = initial_ssm_states[state_idx].float().clone()

        if fixture.case.mis_delimiter_indices:
            delimiters = fixture.case.mis_delimiter_indices[req_idx]
            segments = [(0, delimiters[0])]
            for start_pos, end_pos in zip(delimiters[:-1], delimiters[1:]):
                segments.append(
                    (start_pos + 1, end_pos)
                    if end_pos > start_pos + 1
                    else (start_pos, end_pos)
                )
        else:
            segments = [(0, input_len)]

        query_final_state = state.clone()
        for segment_idx, (segment_start, segment_end) in enumerate(segments):
            state = (
                query_final_state.clone()
                if segment_idx > 0
                else initial_ssm_states[state_idx].float().clone()
            )
            for offset in range(segment_start, segment_end):
                token_idx = start + offset
                for v_head in range(fixture.case.num_v_heads):
                    k_head = v_head // q_head_ratio
                    q_vec = q[0, token_idx, k_head]
                    k_vec = k[0, token_idx, k_head]
                    v_vec = v[0, token_idx, v_head]

                    q_norm = q_vec / torch.sqrt(torch.sum(q_vec * q_vec) + 1e-6)
                    k_norm = k_vec / torch.sqrt(torch.sum(k_vec * k_vec) + 1e-6)
                    q_norm = q_norm * (module.head_k_dim**-0.5)

                    head_state = state[v_head]
                    head_state = head_state * torch.exp(g[token_idx, v_head])
                    residual_v = v_vec - torch.sum(
                        head_state * k_norm.unsqueeze(0), dim=1
                    )
                    residual_v = residual_v * beta[token_idx, v_head]
                    head_state = head_state + residual_v.unsqueeze(
                        1
                    ) * k_norm.unsqueeze(0)
                    state[v_head] = head_state
                    outputs[0, token_idx, v_head] = torch.sum(
                        head_state * q_norm.unsqueeze(0), dim=1
                    )

            if segment_idx == 0:
                query_final_state = state.clone()

        final_states[state_idx] = (
            query_final_state if fixture.case.mis_delimiter_indices else state
        ).to(final_states.dtype)
        start += input_len

    return GDNReferenceOutput(
        output=outputs.to(fixture.mixed_qkv.dtype),
        final_states=final_states,
    )


def _pure_torch_mis_conv_reference(fixture: GDNAttentionFixture) -> torch.Tensor:
    """Token-by-token causal-conv reference with MIS query-state branching."""
    if fixture.case.conv_history_weight == 0:
        return fixture.mixed_qkv

    weights = fixture.actual_module.attn.conv_weights.float()
    width = weights.shape[1]
    result = torch.zeros_like(fixture.mixed_qkv)
    request_start = 0
    for request_idx, input_len in enumerate(fixture.case.input_lens):
        request_input = fixture.mixed_qkv[
            request_start : request_start + input_len
        ].float()
        delimiters = fixture.case.mis_delimiter_indices[request_idx]
        segments = [(0, delimiters[0])]
        for start_pos, end_pos in zip(delimiters[:-1], delimiters[1:]):
            segments.append(
                (start_pos + 1, end_pos)
                if end_pos > start_pos + 1
                else (start_pos, end_pos)
            )

        query_state = torch.zeros(
            width - 1,
            request_input.shape[1],
            dtype=torch.float32,
            device=request_input.device,
        )
        for segment_idx, (segment_start, segment_end) in enumerate(segments):
            state = query_state.clone()
            for token_offset in range(segment_start, segment_end):
                window = torch.cat(
                    [state, request_input[token_offset : token_offset + 1]]
                )
                result[request_start + token_offset] = torch.sum(
                    window.transpose(0, 1) * weights, dim=1
                ).to(result.dtype)
                state = window[1:]
            if segment_idx == 0:
                query_state = state
        request_start += input_len
    return result


def make_gdn_case_with_prefix_lens(
    case: GDNAttentionCase,
    name: str,
    prefix_lens: tuple[int, ...],
) -> GDNAttentionCase:
    extend_lens = ()
    if not case.forward_mode.is_decode():
        if not case.input_lens:
            raise ValueError("Non-decode cases require input lengths.")
        if len(prefix_lens) <= len(case.input_lens):
            extend_lens = case.input_lens[: len(prefix_lens)]
        else:
            extend_lens = case.input_lens + (case.input_lens[-1],) * (
                len(prefix_lens) - len(case.input_lens)
            )

    return GDNAttentionCase(
        name=name,
        backend=case.backend,
        forward_mode=case.forward_mode,
        num_k_heads=case.num_k_heads,
        num_v_heads=case.num_v_heads,
        page_size=case.page_size,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        mis_delimiter_indices=case.mis_delimiter_indices,
        conv_history_weight=case.conv_history_weight,
    )


def gdn_fixture_inputs(fixture: GDNAttentionFixture) -> dict[str, torch.Tensor]:
    return {
        "mixed_qkv": fixture.mixed_qkv,
        "a": fixture.a,
        "b": fixture.b,
    }


def make_gdn_random_inputs(
    case: GDNAttentionCase,
    fixture: GDNAttentionFixture,
    *,
    dtype: torch.dtype,
    device: str,
) -> dict[str, torch.Tensor]:
    return {
        "mixed_qkv": torch.randn(
            case.num_input_tokens,
            fixture.actual_module.mixed_qkv_dim,
            dtype=dtype,
            device=device,
        ),
        "a": torch.randn(
            case.num_input_tokens,
            case.num_v_heads,
            dtype=dtype,
            device=device,
        ),
        "b": torch.randn(
            case.num_input_tokens,
            case.num_v_heads,
            dtype=dtype,
            device=device,
        ),
    }


def make_gdn_replay_inputs(
    _case: GDNAttentionCase,
    fixture: GDNAttentionFixture,
    _pad_prefix_lens: tuple[int, ...],
    base_inputs: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype,
    device: str,
) -> dict[str, torch.Tensor]:
    del fixture, dtype, device
    return base_inputs


def make_gdn_token_padded_inputs(
    _case: GDNAttentionCase,
    fixture: GDNAttentionFixture,
    static_num_tokens: int,
    base_inputs: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype,
    device: str,
) -> dict[str, torch.Tensor]:
    del fixture
    raw_num_tokens = base_inputs["mixed_qkv"].shape[0]
    if static_num_tokens < raw_num_tokens:
        raise ValueError("static_num_tokens must cover the live input token count.")

    pad_num_tokens = static_num_tokens - raw_num_tokens
    return {
        "mixed_qkv": torch.cat(
            [
                base_inputs["mixed_qkv"],
                torch.randn(
                    pad_num_tokens,
                    base_inputs["mixed_qkv"].shape[1],
                    dtype=dtype,
                    device=device,
                ),
            ],
            dim=0,
        ),
        "a": torch.cat(
            [
                base_inputs["a"],
                torch.randn(
                    pad_num_tokens,
                    base_inputs["a"].shape[1],
                    dtype=dtype,
                    device=device,
                ),
            ],
            dim=0,
        ),
        "b": torch.cat(
            [
                base_inputs["b"],
                torch.randn(
                    pad_num_tokens,
                    base_inputs["b"].shape[1],
                    dtype=dtype,
                    device=device,
                ),
            ],
            dim=0,
        ),
    }


def prepare_gdn_runner_inputs(
    fixture: GDNAttentionFixture,
    case: GDNAttentionCase,
    batch: ForwardBatch,
    inputs: dict[str, torch.Tensor],
    *,
    max_context_len: int,
) -> None:
    del max_context_len
    fixture.case = case
    fixture.forward_batch = batch
    fixture.mixed_qkv = inputs["mixed_qkv"]
    fixture.a = inputs["a"]
    fixture.b = inputs["b"]


def run_gdn_forward(
    fixture: GDNAttentionFixture,
    batch: ForwardBatch,
    inputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    return fixture.actual_module(
        batch,
        inputs["mixed_qkv"],
        inputs["a"],
        inputs["b"],
    )


def gdn_attention_layers(fixture: GDNAttentionFixture) -> list[RadixLinearAttention]:
    return [fixture.actual_module.attn]


def expected_gdn_output_from_inputs(
    fixture: GDNAttentionFixture,
    _case: GDNAttentionCase,
    _inputs: dict[str, torch.Tensor],
    state,
) -> torch.Tensor:
    return _pure_torch_gdn_reference(fixture, state[1]).output


def _gdn_verify_parent_indices(draft_token_num: int, topk: int) -> tuple[int, ...]:
    if topk == 1:
        return tuple(range(-1, draft_token_num - 1))
    if draft_token_num != 3:
        raise ValueError("Tree GDN verify reference currently expects 3 draft tokens.")
    return (-1, 0, 0)


def expected_gdn_verify_output_from_inputs(
    fixture: GDNAttentionFixture,
    case: GDNAttentionCase,
    inputs: dict[str, torch.Tensor],
    state,
    *,
    topk: int,
) -> torch.Tensor:
    module = fixture.reference_module
    q, k, v = module.split_qkv(inputs["mixed_qkv"])
    cache_indices = _cache_indices(fixture)
    g, beta = _pure_torch_gdn_gating(module, inputs["a"], inputs["b"])
    q = q.float()
    k = k.float()
    v = v.float()

    initial_ssm_states = state[1]
    outputs = torch.empty(
        1,
        case.num_input_tokens,
        case.num_v_heads,
        module.head_v_dim,
        dtype=torch.float32,
        device=fixture.runner.device,
    )
    q_head_ratio = case.num_v_heads // case.num_k_heads
    start = 0

    for req_idx, input_len in enumerate(case.input_lens):
        parent_indices = _gdn_verify_parent_indices(input_len, topk)
        state_idx = cache_indices[req_idx]
        root_state = initial_ssm_states[state_idx].float().clone()
        token_states = []

        for offset, parent_idx in enumerate(parent_indices):
            token_idx = start + offset
            state_for_token = (
                root_state.clone()
                if parent_idx < 0
                else token_states[parent_idx].clone()
            )

            for v_head in range(case.num_v_heads):
                k_head = v_head // q_head_ratio
                q_vec = q[0, token_idx, k_head]
                k_vec = k[0, token_idx, k_head]
                v_vec = v[0, token_idx, v_head]

                q_norm = q_vec / torch.sqrt(torch.sum(q_vec * q_vec) + 1e-6)
                k_norm = k_vec / torch.sqrt(torch.sum(k_vec * k_vec) + 1e-6)
                q_norm = q_norm * (module.head_k_dim**-0.5)

                head_state = state_for_token[v_head]
                head_state = head_state * torch.exp(g[token_idx, v_head])
                residual_v = v_vec - torch.sum(head_state * k_norm.unsqueeze(0), dim=1)
                residual_v = residual_v * beta[token_idx, v_head]
                head_state = head_state + residual_v.unsqueeze(1) * k_norm.unsqueeze(0)
                state_for_token[v_head] = head_state
                outputs[0, token_idx, v_head] = torch.sum(
                    head_state * q_norm.unsqueeze(0), dim=1
                )

            token_states.append(state_for_token)

        start += input_len

    return outputs.to(inputs["mixed_qkv"].dtype)


def run_gdn_attention_case(
    testcase,
    case: GDNAttentionCase,
    *,
    head_k_dim: int = DEFAULT_HEAD_K_DIM,
    head_v_dim: int = DEFAULT_HEAD_V_DIM,
    max_context_len: int = DEFAULT_MAX_CONTEXT_LEN,
    dtype: torch.dtype = DEFAULT_DTYPE,
    device: str = DEFAULT_DEVICE,
    loc_layout: str = "shuffled_pages",
):
    fixture = build_gdn_attention_fixture(
        testcase,
        case,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        max_context_len=max_context_len,
        dtype=dtype,
        device=device,
        loc_layout=loc_layout,
    )
    initial_ssm_states = _ssm_states(fixture).clone()
    actual = run_gdn_fixture_eager(fixture)
    expected = _pure_torch_gdn_reference(fixture, initial_ssm_states)

    torch.testing.assert_close(actual, expected.output, atol=GDN_ATOL, rtol=GDN_RTOL)
    if case.forward_mode.is_decode() or case.mis_delimiter_indices:
        torch.testing.assert_close(
            _ssm_states(fixture)[_cache_indices(fixture)],
            expected.final_states[_cache_indices(fixture)],
            atol=GDN_ATOL,
            rtol=GDN_RTOL,
        )


def run_gdn_mixed_decode_tail_case(
    testcase,
    case: GDNAttentionCase,
    *,
    num_decode: int,
    max_context_len: int = DEFAULT_MAX_CONTEXT_LEN,
    device: str = DEFAULT_DEVICE,
):
    """Run `case` as a mixed batch whose last `num_decode` rows are decode
    tails, and check those rows against the same requests in a decode batch."""
    fixture = build_gdn_attention_fixture(
        testcase, case, max_context_len=max_context_len, device=device
    )
    fixture.forward_batch.num_mixed_decode_reqs = num_decode
    initial_cache = _clone_gdn_cache(fixture)
    mixed_output = run_gdn_fixture_eager(fixture)
    expected = _pure_torch_gdn_reference(fixture, initial_cache[1])
    torch.testing.assert_close(
        mixed_output, expected.output, atol=GDN_ATOL, rtol=GDN_RTOL
    )
    tail_slots = _cache_indices(fixture)[-num_decode:]
    mixed_conv = _conv_states(fixture)[tail_slots].clone()
    mixed_ssm = _ssm_states(fixture)[tail_slots].clone()

    # The same requests as one decode step, fed the tail rows' inputs.
    _restore_gdn_cache(fixture, initial_cache)
    decode_case = GDNAttentionCase(
        name=case.name,
        backend=case.backend,
        forward_mode=ForwardMode.DECODE,
        num_k_heads=case.num_k_heads,
        num_v_heads=case.num_v_heads,
        page_size=case.page_size,
        prefix_lens=case.prefix_lens,
        enable_deterministic_inference=case.enable_deterministic_inference,
    )
    decode_batch = _make_forward_batch(
        decode_case, fixture.runner, max_context_len=max_context_len, device=device
    )
    last_rows = torch.tensor(case.extend_lens, device=device).cumsum(0) - 1
    with torch.no_grad(), forward_context(ForwardContext(attn_backend=fixture.backend)):
        fixture.backend.init_forward_metadata(decode_batch)
        decode_output = fixture.actual_module(
            decode_batch,
            fixture.mixed_qkv[last_rows],
            fixture.a[last_rows],
            fixture.b[last_rows],
        )

    testcase.assertTrue(
        torch.equal(
            mixed_output.reshape(case.num_input_tokens, -1)[-num_decode:],
            decode_output.reshape(case.batch_size, -1)[-num_decode:],
        )
    )
    testcase.assertTrue(torch.equal(_conv_states(fixture)[tail_slots], mixed_conv))
    testcase.assertTrue(torch.equal(_ssm_states(fixture)[tail_slots], mixed_ssm))
