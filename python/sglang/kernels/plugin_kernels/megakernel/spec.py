# SPDX-License-Identifier: Apache-2.0
"""Megakernel spec contract and the lazy architecture and device-target registry."""

from __future__ import annotations

import enum
import importlib
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.kernel_plugins.nvidia.binding import PreparationView

# bumped on any breaking change to the contracts in this module
MEGAKERNEL_API_VERSION = 5

# The EAGLE draft graph runners run a draft model's capture check (Step).
EAGLE_DRAFT_CAPTURE_CHECK = True


class Requirements(msgspec.Struct, frozen=True):
    """Configuration a spec needs, checked on the resolved settings at startup; an
    empty field accepts any value."""

    device_targets: frozenset[str]  # e.g. "sm_103" or "trn3"
    tp_sizes: frozenset[int]
    resident_blocks: int = 0  # SMs the persistent grids need
    dtypes: frozenset[str] = frozenset()
    # the decode CUDA graph backends the served steps run under
    decode_graph_backends: frozenset[str] = frozenset({"full", "disabled"})
    # Override the startup default for a resolved argument. An empty set accepts
    # any value for that argument; an omitted key retains the startup default.
    server_args: Mapping[str, frozenset] = {}
    # an HF config field -> the value the kernels are built for
    hf_config: Mapping[str, Any] = {}
    # an SGLang environment variable in envs -> its required value
    env: Mapping[str, Any] = {}
    # Verify modes allowed when speculative decoding is enabled.
    ragged_verify_modes: frozenset[str] = frozenset({"static"})


class NumericsKind(enum.Enum):
    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


class Numerics(msgspec.Struct, frozen=True):
    """Declared agreement with the standard path on the same device, logged at build."""

    kind: NumericsKind
    tolerances: Mapping[str, float] = {}

    def __post_init__(self):
        if self.kind is NumericsKind.TOLERANCE and not self.tolerances:
            raise ValueError("a TOLERANCE spec must state its tolerances")


class BuildContext(msgspec.Struct, frozen=True):
    widths: tuple[int, ...]  # decode step rows to build, ascending
    tokens_per_request: int
    deadline_s: float  # every cross-device wait's deadline, below --watchdog-timeout
    # SGLang's runtime state for this model (sglang.srt.kernel_plugins.nvidia.binding)
    binding: Any = None


class WeightRelayout(msgspec.Struct, frozen=True):
    """Weights a build moves into one new 2-D storage (MegakernelBinding.relayout_weights):
    the parameters' rows concatenated along dim 0 in this order, each storage row
    row_pad elements longer than the parameters' (row stride cols + row_pad)."""

    params: tuple[str, ...]  # names in the built model's named_parameters()
    row_pad: int = 0


class MoeA2ATransport(Protocol):
    """One MoE all-to-all round (its dispatch, then its combine) run in place of
    FlashInfer's NVLinkOneSidedAlltoAll: the part of it FlashinferDispatcher calls."""

    # On an NVFP4 dispatch: takes the BF16 rows and input_global_scale, quantizes them
    # itself, and returns NVFP4 rows and scales as FlashInfer's dispatch does.
    quantizes_nvfp4: bool

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        hidden_states_scale: Optional[torch.Tensor],
        runtime_max_tokens_per_rank: int,
        input_global_scale: Optional[torch.Tensor] = None,
    ) -> Any:
        """The received rows: hidden_states, hidden_states_scale, topk_weights and
        topk_ids, as FlashInfer's dispatch returns them."""

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor: ...

    # Called only for a MoE runner that writes its output into the A2A workspace.
    def get_combine_input_buffer(self, dtype: torch.dtype) -> torch.Tensor: ...


class AttnTpCollectives(Protocol):
    """The attention-TP collectives of the layer boundaries (gather to the DP group's
    rows, reduce-scatter onto this rank's slice) run in place of SGLang's. Each
    returns None, before it communicates, to leave the collective to SGLang. Slices
    follow attn_tp_slice (tensor_split over the attention-TP size)."""

    def all_gather(self, out: torch.Tensor, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Gather this rank's slice x into out (the rows of every rank, in rank
        order), returning out."""

    def reduce_scatter(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """This rank's slice of the sum of x over attention TP."""

    def reduce_scatter_add_norm(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm: torch.nn.Module,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The reduce-scatter, the residual add and the norm of a stage's entry: its
        (input, residual) on this rank's slice. residual may still hold every row
        (the stack's first layer); the slice is this rank's part of it."""


class SharedOutputFold(Protocol):
    """A MoE call's combine that adds the routed output into the shared experts'
    output (shared_output.add_(routed)), read after the call returns."""

    # shared_output holds shared + routed, ready on the current stream.
    done: bool
    # The current stream has joined the shared experts' stream (when not done).
    joined: bool


class MegakernelSlots(msgspec.Struct, frozen=True):
    """The points where a covered step runs the megakernel's code inside SGLang's own
    forward. A plan returns it on Step.slots, and SGLang activates it as
    get_forward().megakernel_slots for exactly that step's forward, eager or captured.

    Each field is a slot that SGLang's code calls at one named point, or an option it
    reads there; the default leaves the point to SGLang. A slot returns None to decline
    before it launches anything, and SGLang's own code runs instead. The table must be
    the same on every rank and fixed per captured width: a graph replays the choice
    made at capture.
    """

    # FlashinferDispatcher.dispatch (a decode or verify round, not SP prefill):
    # (dispatcher, runtime_max_tokens_per_rank) -> the transport this round's dispatch
    # and combine run on. Decide from runtime_max_tokens_per_rank and static facts
    # only, which every EP rank shares.
    moe_a2a_transport: Optional[Callable[[Any, int], Optional[MoeA2ATransport]]] = None
    # DeepseekSparseAttnBackend._forward_trtllm on its plain TRT-LLM sparse MLA path (no
    # DCP, no nope-only top-k lengths, no skip-softmax threshold, query heads unpadded):
    # (*, layer, q [rows, heads, head_dim], kv_cache as FlashInfer gets it, page_table
    # [rows, top_k], seq_lens after the live-row plan, sparse_mla_top_k, bmm1_scale,
    # max_seq_len) -> the output [rows, 1, heads, kv_lora_rank], as FlashInfer's.
    sparse_mla_decode: Optional[Callable[..., Optional[torch.Tensor]]] = None
    # forward_absorb_prepare, in place of the plain bf16 W_UK absorb, when RoPE is fused
    # into the TRT-LLM FP8 route and the pool's MLA rows may be written externally:
    # (*, layer, q_nope, q_pe, k_nope, k_pe, positions, cos_sin_cache, w_kc, kv_rows,
    # loc) -> the merged FP8 query [rows, heads, kv_lora_rank + rope], with the layer's
    # KV rows written to kv_rows (its key buffer) at loc, where set_mla_kv_buffer writes.
    mla_query_kv_write: Optional[Callable[..., Optional[torch.Tensor]]] = None
    # forward_absorb_prepare, in place of the q_a / kv_a projection and its attention-TP
    # gather: (module, hidden_states, forward_batch) -> the latent
    # [rows, q_lora_rank + kv_lora_rank + qk_rope_head_dim] of every row of the attention.
    mla_qkv_latent: Optional[
        Callable[[Any, torch.Tensor, Any], Optional[torch.Tensor]]
    ] = None
    # forward_absorb_prepare, in place of the q_a / kv_a RMSNorms: (module, q, k_nope) ->
    # their outputs, as the latent's projection produced them; q is the q_lora downstream.
    mla_qk_norms: Optional[
        Callable[..., Optional[tuple[torch.Tensor, torch.Tensor]]]
    ] = None
    # _finish_absorb_output, in place of an o_proj that leaves its attention-TP sum to
    # the layer boundary: (module, x) -> the o_proj output [rows, hidden]. The boundary
    # hands it unread to the FFN entry, a sparse layer's reduce-scatter.
    attention_output_projection: Optional[
        Callable[[Any, torch.Tensor], Optional[torch.Tensor]]
    ] = None
    # Indexer._fused_k_weights, in place of the merged wk / weights_proj GEMM:
    # (indexer, x) -> [rows, head_dim + n_heads], the [key | head gate] of every row.
    indexer_key_gate: Optional[Callable[[Any, Any], Optional[torch.Tensor]]] = None
    # The DSA indexer's paged top-k (Indexer.paged_topk), in place of
    # topk_transform_paged_v2 with its signature, where SGLang's top-k takes the v2
    # PAGED route; nothing reads the scores after it. Build it with
    # topk_v2_jit_flags() to match SGLang's kernel.
    topk_v2_paged_kernel: Optional[Callable[..., None]] = None
    # Indexer.forward_cuda on a decode, verify or draft-extend step, in place of
    # Indexer.paged_topk: (*, indexer, forward_batch, layer_id, q_fp8, weights,
    # metadata) -> the [rows, index_topk] int32 top-k of every row, as paged_topk
    # returns it, alike on every attention-TP rank (e.g. each rank runs paged_topk on
    # metadata.select_requests(...) and the ranks gather the rows).
    indexer_paged_topk: Optional[Callable[..., Optional[torch.Tensor]]] = None
    # LogitsProcessor.forward of a decode step whose LM head is vocabulary-parallel
    # under DP attention, in place of the vocabulary gather: (logits, *, scatter,
    # sample_indices) -> the speculative.sharded_verify.VocabShard the logits cover,
    # once the slot has taken the tokens itself. logits are this rank's vocabulary
    # shard of every DP rank's rows; scatter maps [those rows, k] to this DP rank's
    # rows. The output's next_token_logits are then that shard. In an EAGLE draft the
    # step's draft_step_fold hands the tokens to the draft loop.
    lm_head_vocab_reduce: Optional[Callable[..., Optional[Any]]] = None
    # The layer boundaries' attention-TP gathers, reduce-scatters and the
    # reduce-scatter + residual add + norm of a stage's entry.
    attn_tp_collectives: Optional[AttnTpCollectives] = None
    # An attention entry that would gather its input over attention TP leaves it on this
    # rank's slice (get_attn_tp_context().attn_input_on_slices): mla_qkv_latent then
    # takes the slice and returns the gathered latent, and indexer_key_gate the gathered
    # columns. SGLang raises where its own code would read the slice instead.
    attn_input_on_slices: bool = False
    # MoEGate.forward: the rows up to which the router GEMM runs on the tiny GEMM, in
    # place of the gate's own cutoff.
    router_tiny_gemm_max_rows: Optional[int] = None
    # DeepseekV2MoE.forward_deepep before its MoE call, where SGLang would add the
    # routed output into shared_output unscaled (the scale is fused into top-k):
    # (moe, shared_output, ready_event) -> the fold of this call's combine. ready_event
    # is the shared experts' stream's event, or None when the stream has joined.
    moe_shared_output_fold: Optional[
        Callable[[Any, torch.Tensor, Any], Optional[SharedOutputFold]]
    ] = None
    # select_experts on the ungrouped sigmoid moe_fused_gate route: the gate takes the
    # non-padded row count and routes the padded rows to no expert (id -1, weight 0)
    # in its own launch, in place of the separate padded-row mask launch.
    moe_router_masks_padded_rows: bool = False
    # RMSNorm.forward_cuda on its JIT fused add + RMSNorm path: (norm) -> whether the
    # kernel launched next with PDL may start when this norm starts
    # (fused_add_rmsnorm's pdl_trigger_at_start); that kernel must not read the norm's
    # outputs before its griddepcontrol.wait. Numerics are unchanged.
    rmsnorm_pdl_trigger_at_start: Optional[Callable[[Any], bool]] = None
    # DeepseekV2MLP.forward on its plain unquantized gate_up + SiLU-mul path, in place
    # of those two: (mlp, x) -> the SiLU-mul output [rows, intermediate], which SGLang
    # hands to down_proj.
    mlp_gate_up_act: Optional[Callable[[Any, torch.Tensor], Optional[torch.Tensor]]] = (
        None
    )


class Step(msgspec.Struct, frozen=True):
    """A covered step, decided from host state alike on every rank.

    mode is one of:
      "decode"        – autoregressive single-token decode; runs in a CUDA graph.
      "target_verify" – speculative-decoding target verify; runs in a CUDA graph.
      "prefill"       – context prefill; runs eagerly. With prefill_graph its
                        transformer body may be captured (SupportsPrefillBody).
      "draft_decode", "draft_extend" – a draft spec's EAGLE draft steps.

    A draft spec's steps may be off its width grid (an EAGLE draft decode step has
    one row a request); the dispatch does not check rows against the widths. The
    capture check of a draft model runs once, when the first of its EAGLE draft
    graph runners has captured every batch size.
    """

    mode: str
    rows: int
    # the running forward's ForwardView, set by SGLang before forward runs the step
    view: Any = None
    # active while forward runs the step; None runs SGLang's code at every slot
    slots: Optional[MegakernelSlots] = None


class VocabShardView(msgspec.Struct, frozen=True):
    """The valid global-vocabulary columns stored on this rank."""

    start: int
    valid: int
    vocab_size: int


class ShardedLogitsView(msgspec.Struct, frozen=True):
    """Borrowed local logits used to build provider-neutral reduction keys.

    ``values`` is floating ``[rows, local_cols]`` on one device with unit last
    stride. ``shard`` satisfies ``0 <= start``, ``0 < valid <= local_cols`` and
    ``start + valid <= vocab_size``. ``temperatures`` is ``None`` for greedy,
    otherwise contiguous float32 ``[rows]`` on the same device. ``splits`` is the
    positive runtime-selected number of column partitions and must not be changed.

    The choice between returning keys and returning ``None`` must be identical on
    every TP rank. Applicability checks may use only rank-uniform predicates, such
    as ``values.shape`` and dtype, whether ``temperatures`` or ``seeds`` is
    ``None``, and ``splits``. They must not make a rank-local refusal from logits
    contents or ``shard.start``/``shard.valid`` alone. A provider that uses
    rank-local shard metadata must collectively establish the complete descriptor
    at bind time and still derive the same choice on every rank; otherwise ranks
    can enter different collective sequences.

    A local policy returns contiguous int64 keys on ``values.device`` without any
    collective, or ``None`` before consuming RNG when it cannot serve the view.
    ``seeds`` is the runtime's existing per-request sampling seed material, passed
    through unchanged as contiguous int64 ``[batch]`` on the same device. It is
    not a per-logit-row seed: for temperature sampling, a provider seeing a
    non-``None`` value must return ``None`` without consuming RNG so stock seeded
    sampling handles it. Greedy ignores seeds and the default local policy may
    still serve it bitwise. When ``seeds`` is ``None``, a temperature provider may
    create per-row CUDA int64 seeds only after every applicability check succeeds.
    Each key stores a monotonic score in its high 32 bits and
    ``0xffffffff - global_token_id`` in its low 32 bits. ``splits`` must be used
    unchanged: one split returns ``[rows]`` and multiple splits return
    ``[rows, splits]``.
    """

    values: torch.Tensor
    shard: VocabShardView
    temperatures: Optional[torch.Tensor]
    seeds: Optional[torch.Tensor]
    splits: int


LocalKeysFn = Callable[[ShardedLogitsView], Optional[torch.Tensor]]


class SpeculativeRuntimeHooks(msgspec.Struct, frozen=True):
    """The provider-adjustable policy of speculative verification: the local key
    builder the target verify reduces vocabulary shards with."""

    local_keys: LocalKeysFn


HooksFactory = Callable[[SpeculativeRuntimeHooks], SpeculativeRuntimeHooks]


class BuiltMegakernel(Protocol):
    """The object a spec's build returns.

    draft_sampler is None, or a factory the DSpark draft sampler calls once with
    (*, gamma, max_bs, greedy_draft, noise, draft_tokens, step_logits,
    step_temperatures). It returns bs -> None (SGLang's proposal at that batch size)
    or step(hidden_states, anchor_tokens) -> (tokens, confidence_features), which
    replaces the base logits and the Markov block. The sizes it serves must agree on
    every rank (SGLang refuses otherwise), and a step must produce identical tokens
    on every rank, since it replaces the proposal's rank-0 broadcast; write
    draft_tokens[: bs * gamma] and the sampled rows' step_logits; and advance
    noise.offset once per sampled block.

    SGLang's runtime state reaches a build as BuildContext.binding and a covered
    step as Step.view (sglang.srt.kernel_plugins.nvidia.binding, which also lists
    what else may be called, written or read). The binding is MegakernelBinding
    unless SGLang has one for the model's architecture. A build may move weights into
    storage of its own layout with MegakernelBinding.relayout_weights (WeightRelayout);
    the model's own forward keeps reading the same values through views of it.

    A built object may also offer the EAGLE entries ENTRIES names (None means
    SGLang's own path). A draft model's draft_loop and draft_extend are factories an
    SGLang component calls once with its own buffers: like draft_sampler, they return
    bs -> None (SGLang's code at that batch size) or the step to run there, and every
    rank must serve the same sizes. A draft's begin_draft_round is called as it is.
    A draft's optional draft_step_fold(*, batch_size, num_steps) runs before each
    topk-1 EAGLE draft graph is captured and returns None or a fold whose
    finalize(logits, positions, draft_tokens, column, mrope_positions) replaces the
    greedy chain's top-1 postprocess and M-RoPE + 1, returning (topk_p, topk_index);
    the round's draft forwards see it as ForwardBatch.draft_step_fold.
    The entries a built object offers must agree on every rank.

    A built object may also offer graph_variants: None, or a mapping from a
    graph runner GRAPH_VARIANT_RUNNERS names to an AttentionGraphVariants
    (layers/attention/graph_variants.py), with the same runners and capture labels
    on every rank. At each batch size whose graph runs the megakernel, that runner
    then captures one graph per label, in order, the label readable through
    capture_mode.get_capture_attention_variant() during the capture, and replays the
    one select picks. select reads host state only, such as
    ForwardBatch.attention_kv_len_lower_bound, and picks alike on every rank. Other
    runners and batch sizes capture as they would without these variants.

    Every built object must define ``speculative_runtime_hooks``, with ``None``
    when it provides no factory. A target's factory receives SGLang's stock bundle
    and returns a bundle. SGLang selects it only under the independent
    runtime-optimization master switch and otherwise keeps the caller's stock
    hooks unchanged.
    """

    widths: tuple[int, ...]  # the rows it built, possibly fewer than requested
    draft_sampler: Optional[Callable[..., Callable[[int], Optional[Callable]]]]
    draft_loop: Optional[Callable]
    draft_extend: Optional[Callable]
    begin_draft_round: Optional[Callable]
    graph_variants: Optional[Mapping[str, Any]]
    # Required member; None when the provider does not offer a factory.
    speculative_runtime_hooks: Optional[HooksFactory]

    def summary(self) -> str:
        """What was built, for the startup line."""

    def plan(
        self, input_ids: Any, forward_batch: Any, *args: Any, **kwargs: Any
    ) -> Optional[Step]:
        """The step to run, or None for the model's own forward; host-only, so a
        captured graph replays the decision made at capture.  A "prefill" step
        is always eager and is never replayed from a captured graph."""

    def forward(self, step: Step, original: Callable, *args: Any, **kwargs: Any) -> Any:
        """Run step in place of original (the model's bound forward), taking and
        returning what it does; capturable in a CUDA graph for decode and
        target_verify steps (prefill runs eagerly)."""


# The optional entries of a built megakernel, beyond draft_sampler the EAGLE ones
ENTRIES = (
    "draft_sampler",
    "draft_loop",
    "draft_extend",
    "begin_draft_round",
    "draft_step_fold",
)
# The graph runners a built object's graph_variants may key: the target's verify
# graphs, the EAGLE draft graphs and the EAGLE draft-extend graphs
GRAPH_VARIANT_RUNNERS = ("target_verify", "draft_loop", "draft_extend")


@runtime_checkable
class SupportsPrefillBody(Protocol):
    """A build running a prefill's transformer body (the layer module's forward),
    which breakable prefill graphs capture per token bucket. plan_body is host-only
    like plan; forward_body takes and returns what the layer module's forward does.
    """

    def plan_body(
        self, input_ids: Any, forward_batch: Any, *args: Any, **kwargs: Any
    ) -> Optional[Step]: ...

    def forward_body(
        self, step: Step, original: Callable, *args: Any, **kwargs: Any
    ) -> Any: ...

    def linear_prefill_graph_seqs(self, backend: Any) -> Optional[int]:
        """Asked by a linear backend whose own chain cannot be captured: the most
        sequences a bucket holds when this body runs the extend core in the graph on
        tables of its own, or None to keep the layers' graph breaks."""

    def refill_prefill_graph(self, metadata: Any, forward_batch: Any) -> None:
        """Before a bucket's capture and each replay, after the backend filled its
        per-bucket metadata: refill this body's own tables for that bucket."""


class RecurrentCommitIO(msgspec.Struct, frozen=True):
    """One chain verify's accepted recurrent state, per request ([bs] tensors). The
    slots are the verify's resolved ones: the request table may name others."""

    state_slots: torch.Tensor
    track_slots: Optional[torch.Tensor]
    request_rows: torch.Tensor
    accept_lens: torch.Tensor  # including the bonus token
    last_step: torch.Tensor
    track_steps: Optional[torch.Tensor]
    draft_token_num: int
    src_indices_raw: Optional[torch.Tensor]


@runtime_checkable
class SupportsStateSlotReset(Protocol):
    """A target build keeping recurrent state of its own beside the state pool,
    allocated in its prepare and charged to the pool's budget per slot and per
    request-table row. reset_state_slots(slots, request_rows) runs on the forward
    stream before each target extend and when a slot is newly bound. False flags
    drop the per-draft SSM scratch, decode-time checkpoints and host backups."""

    state_bytes_per_slot: int
    state_bytes_per_request_row: int
    keeps_draft_ssm: bool
    tracks_decode_state: bool
    backs_up_state: bool

    def reset_state_slots(
        self, slots: torch.Tensor, request_rows: torch.Tensor
    ) -> None: ...


@runtime_checkable
class SupportsRecurrentCommit(Protocol):
    """A target build committing a chain verify's recurrent state on the current
    stream. True: SGLang commits only its per-request side states (PLE); False:
    SGLang commits as without it. Capturable: no collective or host sync."""

    def commit_recurrent_state(self, io: RecurrentCommitIO) -> bool: ...


@runtime_checkable
class SupportsDFlashRuntime(Protocol):
    """A target build that runs the DFLASH decode round itself.

    dflash_runtime is the "module:attribute" path of its runtime class, which SGLang
    imports only when every TP rank names the same and binds to the DFLASH worker
    (sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding); "" keeps SGLang's
    round.
    """

    dflash_runtime: str


@runtime_checkable
class SupportsDSparkRuntime(Protocol):
    """A target build naming its whole-round DSpark runtime as module:attribute.

    Empty keeps stock phases; every TP rank must offer the same runtime.
    """

    dspark_runtime: str


@runtime_checkable
class SupportsDecodeTensorEntry(Protocol):
    """A build whose decode steps SGLang runs through a tensor entry.

    tensor_binding_kind names the host adapter (binding.TENSOR_ENTRY_KINDS); 0 is none.
    """

    tensor_binding_kind: int


class MegakernelSpec(msgspec.Struct, frozen=True):
    """A model-specific plugin contract; build returns its BuiltMegakernel.

    Argument resolution checks the served model's spec in full. A spec found only
    at load, e.g. for a draft model, is checked there against its ISA, tp_sizes,
    decode_graph_backends, hf_config, env and model_disable_reasons.

    The calls, in order, in each model process that runs the flag:

    1. register_hooks() (optional; the served model's spec only), before any
       worker or model is built: it registers the spec's hooks on SGLang's own
       code with HookRegistry, in their wrapping order.
    2. build(model, hf_config, context), once per model (target and each draft)
       on every TP rank, after the weights load and every post-load transform and
       before the KV cache is sized: what it allocates is not given to the KV
       cache. A multi-token verify spec gets tensor_verify_build instead.
    3. prepare(built, view) (optional), after model preparation, once the
       attention backends and pools exist, before autotune and graph capture. It
       receives a typed PreparationView rather than the model runner and must be
       idempotent: preparation may repeat when the warmup lifecycle resets for
       recapture.
    """

    name: str
    requires: Requirements
    numerics: Numerics
    max_rows: int  # the widest step it covers
    build: Callable[[torch.nn.Module, Any, BuildContext], BuiltMegakernel]
    api_version: int  # the MEGAKERNEL_API_VERSION this spec is written against
    # (model, hf_config), after load: per-rank checks of the loaded model
    model_disable_reasons: Optional[Callable[[torch.nn.Module, Any], list[str]]] = None
    # (cfg, hf_config), before load: the checks requires cannot state
    config_disable_reasons: Optional[Callable[[Any, Any], list[str]]] = None
    # Optional tensor entry: (weights view, deadline seconds), for a multi-token verify
    tensor_verify_binding_kind: int = 0
    tensor_verify_build: Optional[Callable[[Any, float], BuiltMegakernel]] = None
    # Pool preparation after allocation and before any forward or graph capture.
    prepare: Optional[Callable[[BuiltMegakernel, PreparationView], None]] = None
    # A key of binding.BINDING_KINDS; empty picks the binding by architecture.
    binding: str = ""
    # The build offers SupportsPrefillBody.
    prefill_graph: bool = False
    # None: the spec hooks none of SGLang's code.
    register_hooks: Optional[Callable[[], None]] = None


# (HF architecture, device target or None for the architecture default) -> spec path
_REGISTRY: dict[tuple[str, Optional[str]], str] = {}


def register(*, architecture: str, path: str, target: Optional[str] = None) -> None:
    """Register a module:attribute path for an architecture and optional target."""
    key = (architecture, target)
    if _REGISTRY.get(key, path) != path:
        scope = architecture if target is None else f"{architecture} on {target}"
        raise ValueError(
            f"a megakernel spec for {scope} is already registered: {_REGISTRY[key]}"
        )
    _REGISTRY[key] = path


def registered_architectures() -> list[str]:
    """The architectures with a registered spec; empty when no plugin registered any."""
    return sorted({arch for arch, _ in _REGISTRY})


def spec_registered(
    architectures: Optional[Sequence[str]], *, target: Optional[str] = None
) -> bool:
    """Check registration metadata without importing a provider.

    A target checks only exact registrations. Omitting it checks architecture defaults.
    """
    return any((arch, target) in _REGISTRY for arch in architectures or ())


def find_target_registration(
    architectures: Optional[Sequence[str]], *, target: str
) -> tuple[str, str] | None:
    """Return the first exact (architecture, provider path) without importing it."""
    for arch in architectures or ():
        path = _REGISTRY.get((arch, target))
        if path is not None:
            return arch, path
    return None


def find_spec(
    *,
    architectures: Optional[Sequence[str]],
    isa: Optional[str],
    allow_default: bool = True,
) -> tuple[Optional[MegakernelSpec], str]:
    """Find a compatible spec in architecture order, preferring exact targets.

    An invalid exact registration is a rejection. Set allow_default=False to
    consider only registrations for the active device target.
    """
    spec, _, why = find_spec_with_path(
        architectures=architectures, isa=isa, allow_default=allow_default
    )
    return spec, why


def find_spec_with_path(
    *,
    architectures: Optional[Sequence[str]],
    isa: Optional[str],
    allow_default: bool = True,
) -> tuple[Optional[MegakernelSpec], Optional[str], str]:
    """Resolve a spec and the registration path that supplied it."""
    why = []
    for arch in architectures or ():
        path = _REGISTRY.get((arch, isa)) if isa is not None else None
        exact = path is not None
        if not exact and allow_default:
            path = _REGISTRY.get((arch, None))
        if path is None:
            continue
        module, _, attr = path.partition(":")
        label = f"{path} ({arch} on {isa})" if exact else path
        # Return a reason so workers can report plugin failures together.
        try:
            spec = getattr(importlib.import_module(module), attr)
        except Exception as e:
            why.append(f"{label} does not import: {type(e).__name__}: {e}")
        else:
            if not isinstance(spec, MegakernelSpec):
                why.append(f"{label} is not a MegakernelSpec")
            elif spec.api_version != MEGAKERNEL_API_VERSION:
                why.append(
                    f"{label} uses megakernel API version {spec.api_version}; this "
                    f"SGLang requires version {MEGAKERNEL_API_VERSION}"
                )
            elif isa not in spec.requires.device_targets:
                why.append(
                    f"{label} supports {sorted(spec.requires.device_targets)}, not {isa}"
                )
            else:
                return spec, path, ""
        if exact:
            break
    return (
        None,
        None,
        "; ".join(why)
        or (
            f"no megakernel spec is registered for {list(architectures or ())} on {isa} "
            f"(registered: {registered_architectures()})"
        ),
    )
