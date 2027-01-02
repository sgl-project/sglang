"""Config fields of the ``exec`` namespace."""

from __future__ import annotations

import argparse
import json
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
    Derived,
)
from sglang.srt.arg_groups.argparse_actions import NoneChoiceAction
from sglang.srt.arg_groups.choices import (
    ATTENTION_BACKEND_CHOICES,
    FP4_GEMM_RUNNER_BACKEND_CHOICES,
    FP8_GEMM_RUNNER_BACKEND_CHOICES,
    GRAMMAR_BACKEND_CHOICES,
    LINEAR_ATTN_KERNEL_BACKEND_CHOICES,
    MOE_RUNNER_BACKEND_CHOICES,
    RL_ON_POLICY_TARGET_CHOICES,
    WATERMARK_ALGORITHM_CHOICES,
    reject_removed_choice,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    parse_cuda_graph_backend_arg,
    parse_cuda_graph_config_arg,
)
from sglang.srt.utils.common import human_readable_int


def _paged_experts_num_resident(value: str) -> Optional[int]:
    """``auto`` (None: as many as fit, sized after loading) or a positive count."""
    if value == "auto":
        return None
    if value.isdigit() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError(
        f"must be 'auto' or a positive count, got {value!r}"
    )


class ExecFeatures(msgspec.Struct):
    """Namespace ``exec.features``."""

    _NS_PATH = "exec.features"
    enable_fp32_lm_head: A[
        bool,
        "If set, the LM head outputs (logits) are in FP32.",
    ] = False
    enable_tf32_matmul: A[
        Optional[bool],
        Arg(
            help="Enable float32 matmuls to use TensorFloat32 precision for better performance (via torch.set_float32_matmul_precision). CUDA only. Defaults to the model's preference, otherwise disabled.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
            fallback=False,
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Misc runtime features
    # -------------------------------------------------------------------------
    enable_memory_saver: A[
        bool,
        "Allow saving memory using release_memory_occupation and resume_memory_occupation",
    ] = False
    enable_weights_cpu_backup: A[
        bool,
        "Save model weights (both main model and draft model, if any) to CPU memory during release_weights_occupation and resume_weights_occupation",
    ] = False
    enable_draft_weights_cpu_backup: A[
        bool,
        "Save draft model weights to CPU memory during release_weights_occupation and resume_weights_occupation",
    ] = False
    enable_custom_logit_processor: A[
        bool,
        "Enable users to pass custom logit processors to the server (disabled by default for security)",
    ] = False
    enable_watermark: A[
        bool,
        "Enable text watermarking with the algorithm --watermark-algorithm selects.",
    ] = False
    watermark_algorithm: A[
        str,
        Arg(
            help="The text watermarking algorithm: gumbel (Aaronson-Gumbel) or "
            "synthid (SynthID Text).",
            choices=WATERMARK_ALGORITHM_CHOICES,
        ),
    ] = "gumbel"
    watermark_config: A[
        Optional[str],
        "Watermark settings as a JSON file path or an inline JSON object with "
        "optional default_enabled and enforce_all fields; gumbel reads key, key_b, "
        "context_window, mixing_probability, and max_probability; synthid reads "
        "keys, ngram_len, num_candidates, context_history_size, and "
        "skip_first_ngram_calls.",
    ] = None
    watermark_key: A[
        Optional[str],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_key_b: A[
        Optional[str],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_context_window: A[
        int,
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = 4
    watermark_mixing_probability: A[
        float,
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = 0.5
    watermark_max_probability: A[
        float,
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = 1.0
    watermark_default_enabled: A[
        bool,
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = False
    watermark_enforce_all: A[
        bool,
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = False
    watermark_keys: A[
        Optional[List[int]],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_ngram_len: A[
        Optional[int],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_num_candidates: A[
        Optional[int],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_context_history_size: A[
        Optional[int],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    watermark_skip_first_ngram_calls: A[
        Optional[bool],
        Arg(help="Resolved from --watermark-config.", no_cli=True, resolvable=True),
    ] = None
    enable_return_hidden_states: A[
        bool,
        "Enable returning full hidden states with responses. Equivalent to "
        "`--return-hidden-states-mode full`.",
    ] = False
    return_hidden_states_mode: A[
        Optional[str],
        Arg(
            help="Set the maximum hidden-state return mode supported by the "
            "server. `last` allows requests with return_hidden_states=False or "
            "`last`; `full` also allows return_hidden_states=True.",
            choices=["last", "full"],
        ),
    ] = None
    # Changes what --speculative-algorithm means: with this flag it only names
    # the capture convention (EAGLE3, DFLASH or DSPARK) and
    # handle_aux_hidden_state_capture resets it to None, so no draft is loaded,
    # nothing is reserved for one, and the speculative stack stays off.
    enable_return_aux_hidden_states: A[
        bool,
        "Capture auxiliary hidden states on the target model without running a "
        "speculative draft. --speculative-algorithm then only names the capture "
        "convention (EAGLE3, DFLASH or DSPARK) and is reset to None. Requests "
        "with return_hidden_states receive the concatenated aux hidden states in "
        "place of the last-layer hidden states. Sets --return-hidden-states-mode "
        "to full when unset. Requires pp_size == 1.",
    ] = False
    # The capture convention behind --enable-return-aux-hidden-states, taken from
    # --speculative-algorithm. It stays an enum because the models' capture hooks
    # still differ by draft family (layer-id conventions, mHC contraction).
    # TODO: unify the per-family capture hooks, then collapse this to the bool.
    aux_hidden_state_capture: A[
        Optional[str],
        Arg(
            help="Resolved from --enable-return-aux-hidden-states and "
            "--speculative-algorithm.",
            no_cli=True,
            resolvable=True,
        ),
    ] = None
    return_aux_hidden_state_layer_ids: A[
        Optional[List[int]],
        "Target-model layer ids for the selected capture convention. These may "
        "differ from draft-checkpoint layer ids. Required for DFLASH and DSPARK; "
        "EAGLE3 defaults to the model's EAGLE3 layers.",
    ] = None
    enable_return_routed_experts: A[
        bool,
        "Enable returning routed experts of each layer with responses. With "
        "pipeline parallelism each hop also carries the routed experts of the "
        "layers run so far, up to num_layers * top-k int32 ids per token.",
    ] = False
    enable_return_indexer_topk: A[
        bool,
        "Enable returning indexer topk indices of layers with indexer with responses.",
    ] = False
    enable_encoder_swa_bounded_replay: A[
        bool,
        "DeepSeek-V4.1 encoder SWA bounded replay: cache Main KV and Indexer keys only, "
        "rebuild request-owned SWA windows on prefix hits. Experimental; CUDA and gfx950.",
    ] = False
    enable_decoder_swa_bounded_replay: A[
        Optional[bool],
        Arg(
            help="Enable DeepSeek-V4.1 decoder SWA bounded replay. Defaults on "
            "for supported configurations. On Ascend A2, opt in on the eager "
            "prefill server with CANN 9.2. Not numerically equivalent to full "
            "prefill; requests for prompt logprobs compute every prompt row. Use "
            "--no-enable-decoder-swa-bounded-replay to retain full prefill, e.g. "
            "for RL rollouts whose logprobs must match the trainer.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
        ),
    ] = None
    enable_prefill_weight_versions: A[
        bool,
        "Enable returning the weight version that computed each prompt token's KV cache with responses, as meta_info['prefill_weight_versions'].",
    ] = False
    sampling_mask_max_tokens: A[
        int,
        "The maximum number of token IDs in a returned sampling mask. Requests "
        "are aborted if their realized sampling support exceeds this limit. "
        "Use the same value on disaggregated prefill and decode nodes; clients "
        "should set top_k below the limit to leave headroom for cutoff ties, or "
        "lower top_p for top-p-only requests.",
    ] = 4096
    enable_mis: A[
        bool,
        "Enable Multi-Item Scoring optimization. Combines query and multiple items into a single sequence for efficient batch processing. Requires --attention-backend flashinfer; auto-disables CUDA graph, radix cache, and chunked prefill.",
    ] = False


class ExecKernel(msgspec.Struct):
    """Namespace ``exec.kernel``."""

    _NS_PATH = "exec.kernel"

    # -------------------------------------------------------------------------
    # Kernel backend
    # -------------------------------------------------------------------------
    attention_backend: A[
        Optional[str],
        Arg(
            help="Choose the kernels for attention layers.",
            choices=ATTENTION_BACKEND_CHOICES,
            type_parser=reject_removed_choice("attention_backend"),
            resolvable=True,
        ),
    ] = None
    decode_attention_backend: A[
        Optional[str],
        Arg(
            help="Choose the kernels for decode attention layers (have priority over --attention-backend).",
            choices=ATTENTION_BACKEND_CHOICES,
            type_parser=reject_removed_choice("decode_attention_backend"),
            resolvable=True,
        ),
    ] = None
    enable_lean_attention: A[
        Optional[bool],
        "Use Lean Attention for supported Triton decode batches. By default, "
        "select the kernel by workload. Pass --no-enable-lean-attention to "
        "always use standard Triton decode.",
    ] = None
    model_forward_backend: A[
        Optional[Literal["mono"]],
        "Use mono for the ROCm model forward and its supported draft. "
        "Omit to use SGLang's built-in forward. Experimental feature.",
    ] = None
    enable_megakernel: A[
        bool,
        "Enable the megakernel provider for the model and platform. NVIDIA uses sgl-nvidia-mega or the MSA plugin for MiniMax-M3.1. Out-of-tree platforms require a provider registered for the model architecture and device target. Unsupported configurations fail at startup. Experimental feature.",
    ] = False
    enable_amd_monokernel: A[
        bool,
        "Enable the AMD monokernels from the sgl-amd-mono package. Supported decode and verify steps use persistent kernels; other steps use the standard forward. An unsupported startup configuration raises an error listing the reasons. Experimental feature.",
    ] = False
    enable_xpu_monokernel: A[
        bool,
        "Enable the Intel XPU monokernels from the sgl-kernel-xpu package. Supported decode and verify steps use persistent kernels; other steps use the standard forward. An unsupported startup configuration raises an error listing the reasons. Experimental feature.",
    ] = False
    prefill_attention_backend: A[
        Optional[str],
        Arg(
            help="Choose the kernels for prefill attention layers (have priority over --attention-backend).",
            choices=ATTENTION_BACKEND_CHOICES,
            type_parser=reject_removed_choice("prefill_attention_backend"),
            resolvable=True,
        ),
    ] = None
    prefill_kv_cache_dequant_dtype: A[
        str,
        Arg(
            help=(
                "Online dequantization dtype used by prefill attention when "
                "--kv-cache-dtype=nvfp4. 'nvfp4' reads the packed cache directly "
                "without additional dequantization; 'fp8_e4m3' dequantizes it "
                "into a temporary FP8 workspace. This does not change the stored "
                "KV-cache dtype. 'auto' selects NVFP4 without additional "
                "dequantization on SM100 and FP8 E4M3 otherwise."
            ),
            choices=["auto", "nvfp4", "fp8_e4m3"],
            resolvable=True,
        ),
    ] = "auto"
    sampling_backend: A[
        Optional[str],
        Arg(
            help="Choose the kernels for sampling layers.",
            no_cli=True,
            resolvable=True,
        ),
    ] = None
    grammar_backend: A[
        Optional[str],
        Arg(
            help="Choose the backend for grammar-guided decoding.",
            choices=GRAMMAR_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = None
    fp8_gemm_runner_backend: A[
        str,
        Arg(
            help="Choose the runner backend for Blockwise FP8 GEMM operations. Options: 'auto' (default, auto-selects based on hardware; MXFP8 dense picks flashinfer_cutedsl on SM100/SM103 and FlashInfer CUTLASS on other supported Blackwell GPUs), 'deep_gemm' (JIT-compiled; enabled by default on NVIDIA Hopper (SM90) and Blackwell (SM100) when DeepGEMM is installed), 'flashinfer_trtllm' (optimal for Blackwell and low-latency), 'flashinfer_cutlass' (FlashInfer CUTLASS groupwise FP8 GEMM), 'flashinfer_cutedsl' (FlashInfer CuTe DSL MXFP8 GEMM on SM100/SM103), 'flashinfer_deepgemm' (Hopper SM90 only; uses swapAB optimization for small M dimensions in decoding), 'cutlass' (optimal for SM120 GPUs), 'triton' (fallback, widely compatible), 'aiter' (ROCm only), 'halops' (MXFP8 w8a8 dense GEMM from the optional HALOps wheel; SM100 only), 'xpu_scaled_mm' (Intel XPU only; torch scaled_mm, which auto already selects on XPU). ",
            cli_name="--fp8-gemm-backend",
            choices=FP8_GEMM_RUNNER_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = "auto"
    fp4_gemm_runner_backend: A[
        str,
        Arg(
            help="Choose the runner backend for NVFP4 GEMM operations. Options: 'auto' (default; selects flashinfer_cutedsl on SM100, marlin on SM80-SM90, flashinfer_cutlass otherwise (including SM120)), 'flashinfer_cutlass' (FlashInfer CUTLASS backend), 'flashinfer_cudnn' (FlashInfer cuDNN backend, optimal on CUDA 13+ with cuDNN 9.15+), 'flashinfer_cutedsl' (FlashInfer CuTe DSL backend), 'flashinfer_trtllm' (FlashInfer TensorRT-LLM backend, requires different weight preparation with shuffling), 'marlin' (weight-only W4A16 fallback for SM80+). ",
            cli_name="--fp4-gemm-backend",
            choices=FP4_GEMM_RUNNER_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = "auto"
    bf16_gemm_backend: A[
        str,
        Arg(
            help="Choose the backend for unquantized BF16 GEMM operations. Options: 'auto' (default; selects 'cutedsl' on SM10x GPUs, except deterministic inference selects 'torch'; on SM12x without deterministic inference, BF16 projections of at most 32 rows with at least 2048 output columns, the FP32-output LM head and the DSpark draft vocab projection at up to 32 rows use the SM12x GEMVs; otherwise uses cuBLAS via torch.nn.functional.linear), 'cutedsl' (SGLang JIT CuTe DSL TGV BF16 GEMM on SM10x; bias-free M <= 16 uses FlashInfer's autotuned CuTe DSL mm_bf16 except on SM107 or with --disable-flashinfer-autotune, other shapes dispatch between the allowlisted low-M Split-K kernel, the CuTe DSL kernel, and cuBLAS), 'gemv', 'torch' (always uses cuBLAS via torch.nn.functional.linear).",
            cli_name="--bf16-gemm-backend",
            choices=["auto", "cutedsl", "gemv", "torch"],
        ),
    ] = "auto"
    dsa_prefill_backend: A[
        Optional[str],
        Arg(
            help="DSA (DeepSeek Sparse Attention) prefill backend. If not specified, auto-detects based on hardware and kv_cache_dtype. "
            "'prims_ts': FlashInfer Prims-TS sparse MLA (SM100/SM103/SM107, fp8_e4m3 KV).",
            choices=[
                "flashmla_sparse",
                "flashmla_sparse_q8",
                "flashmla_kv",
                "flashmla_auto",
                "flashinfer_sparse_mla",
                "triton_sparse_mla",
                "fa3",
                "tilelang",
                "triton",
                "aiter",
                "trtllm",
                "prims_ts",
                "intel_xpu",
            ],
            resolvable=True,
        ),
    ] = None
    enable_flashmla_prefill_token_packing: A[
        Optional[bool],
        Arg(
            help="Pack adjacent Kimi-K3.1 prefill tokens into one FlashMLA query tile. "
            "Requires SM100/SM103, FP8 V32 KV cache and at most 32 heads per TP rank. "
            "Supports DCP prefill after KV gathering, without separate prefill CP. "
            "Disabled during deterministic inference. On by default for Kimi-K3.1 "
            "(it only reorders the sparse-key sum); use "
            "--no-enable-flashmla-prefill-token-packing to disable.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
        ),
    ] = None
    dsv4_prefill_backend: A[
        str,
        Arg(
            help=(
                "DeepSeek-V4 sparse prefill backend. 'auto' and "
                "'flashmla_sparse' use the existing BF16 sparse prefill path; "
                "'flashmla_sparse_q8' enables the Q8KV8 sparse prefill path; "
                "'cutedsl_h16' enables experimental DeepSeek-V4 BF16 sparse "
                "prefill for 16 TP-local query heads on SM90. Only ordinary "
                "eager prefill uses H16; graph, speculative, TBO, CP and "
                "bounded-replay paths retain the existing backend. "
                "DeepSeek-V4.1 is not supported. Padded combined TOPK is limited "
                "to 16384 (including the SWA window); the default 1M context "
                "fits this limit. Sparse-prefill threshold and environment "
                "selection remain unchanged."
            ),
            choices=["auto", "flashmla_sparse", "flashmla_sparse_q8", "cutedsl_h16"],
        ),
    ] = "auto"
    dsa_triton_union: A[
        int,
        Arg(
            help="Union group size for --dsa-prefill-backend triton_sparse_mla: "
            "0 disables, 2 or 4 make G adjacent query tokens share one gathered "
            "index set (mathematically exact; an ownership mask restores each "
            "token's own softmax support).",
            choices=[0, 2, 4],
        ),
    ] = 0
    dsa_decode_backend: A[
        Optional[str],
        Arg(
            help="DSA (DeepSeek Sparse Attention) decode backend. If not specified, auto-detects based on hardware and kv_cache_dtype. "
            "'prims_ts': FlashInfer Prims-TS sparse MLA (SM100/SM103/SM107, fp8_e4m3 KV).",
            choices=[
                "flashmla_sparse",
                "flashmla_sparse_q8",
                "flashmla_kv",
                "flashmla_auto",
                "flashinfer_sparse_mla",
                "fa3",
                "tilelang",
                "triton",
                "aiter",
                "trtllm",
                "prims_ts",
                "intel_xpu",
            ],
            resolvable=True,
        ),
    ] = None
    dsv4_attn_backend: A[
        str,
        Arg(
            help="DeepSeek V4 attention backend. 'auto' (default) resolves to "
            "'flashmla' where 'flashmla_mega' is unsupported or, outside PD "
            "disaggregation, where attention is tensor-parallel across ranks "
            "(attention TP > 1), and to 'flashmla_mega' otherwise. "
            "'trtllm' (opt-in, SM100/SM103 with FP8 KV cache) "
            "switches the SWA/compressed KV pools to a "
            "uniform 512-dim FP8 layout and runs decode and sparse prefill "
            "through the flashinfer trtllm-gen sparse MLA kernel. "
            "'flashmla_mega' (DeepSeek-V4.1 on SM100/SM103) runs the fused "
            "Q-RoPE + sparse attention + inverse-RoPE + MXFP8 FlashMLA kernel. "
            "The backend choice is shared by prefill and decode.",
            choices=["auto", "flashmla", "flashmla_mega", "trtllm"],
            resolvable=True,
        ),
    ] = "auto"
    dsa_paged_mqa_logits_backend: A[
        str,
        Arg(
            help="DSA indexer paged MQA logits kernel backend. Options: 'auto' (default; DeepGEMM on CUDA, aiter on ROCm), 'deepgemm', 'flashinfer' (FlashInfer CuTe DSL kernel, SM 100 (Blackwell) only), 'aiter' (ROCm only).",
            choices=["auto", "deepgemm", "flashinfer", "aiter"],
        ),
    ] = "auto"
    dsa_topk_backend: A[
        str,
        Arg(
            help="DSA indexer top-k backend for the target model. Options: 'sgl-kernel', 'torch', 'flashinfer'. The 'torch' backend currently requires SGLANG_DSA_FUSE_TOPK=false.",
            choices=["sgl-kernel", "torch", "flashinfer"],
            resolvable=True,
        ),
    ] = "sgl-kernel"
    disable_flashinfer_autotune: A[
        bool,
        "Disable FlashInfer autotuning.",
    ] = False
    flashinfer_autotune_skip_ops: A[
        Optional[List[str]],
        Arg(
            help=(
                "FlashInfer custom-op identifiers to skip during autotuning. "
                "Skipped ops use FlashInfer's heuristic fallback."
            ),
            nargs="+",
        ),
    ] = None
    triton_attention_num_kv_splits: A[
        int,
        "The number of KV splits in flash decoding Triton kernel. Larger value is better in longer context scenarios. The default value is 8.",
    ] = 8
    triton_attention_split_tile_size: A[
        Optional[int],
        "The size of split KV tile in flash decoding Triton kernel. Used for deterministic inference.",
    ] = None
    flashinfer_mla_disable_ragged: A[
        bool, "Not using ragged prefill wrapper when running flashinfer mla"
    ] = False
    enable_fused_qk_norm_rope: A[
        Optional[bool],
        Arg(
            help="Fuse q/k normalization and rope rotary embedding into one "
            "kernel. By default this is enabled on XPU and for Qwen3 attention "
            "on ROCm, and disabled elsewhere. "
            "Pass --enable-fused-qk-norm-rope or --no-enable-fused-qk-norm-rope "
            "to force it either way.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
        ),
    ] = None
    enable_precise_embedding_interpolation: A[
        bool,
        "Enable corner alignment for resize of embeddings grid to ensure more accurate(but slower) evaluation of interpolated embedding values.",
    ] = False
    enable_deepseek_v4_fp4_indexer: A[
        bool,
        "Enable the experimental FP4 C4 indexer path for DeepSeek V4. Default keeps the existing indexer implementation.",
    ] = False
    enable_bf16_indexer: A[
        bool,
        "Use BF16 queries and index-K cache in the DeepSeek V4 C4 indexer instead of FP8. NexN3 on CUDA only (not SM120); independent of --kv-cache-dtype. Default keeps the FP8 indexer.",
    ] = False
    enable_fp4_indexer: A[
        bool,
        "Use FP4 queries and index-K cache in the DSA lightning indexer of DeepSeek-V3.2-style sparse attention, ERNIE 5.5 Flash's MLA layers included; requires SM100. DeepSeek V4's C4 indexer has its own switch, --enable-deepseek-v4-fp4-indexer. Default keeps the FP8 indexer.",
    ] = False
    enable_dsa_fp4_indexer: A[
        bool,
        "Store the DSA indexer keys in MXFP4 and score them with AITER's FP4 MQA-logits kernels "
        "(Kimi-K3.1 on gfx950 at DCP1 or with DCP-sharded keys): the row-group kernel in "
        "decode, target verify and (at DCP1) draft extend v2, the prefill kernel over "
        "gathered keys in prefill.",
    ] = False
    enable_flashindexer: A[
        bool,
        "Use FlashIndexer head selection in the DSA indexer: a learned gate keeps the top-8 heads per token on prefill. Needs a checkpoint with the FlashIndexer gate weights (ERNIE 5.5). Default keeps all heads.",
    ] = False
    enable_dsa_fused_indexer: A[
        Optional[bool],
        Arg(
            help="Use a fused DSA indexer: on gfx950 (MI355X) with aiter "
            "preshuffle and an fp8 e4m3fn index cache, the four-kernel decode "
            "path in place of the 12-launch aiter/torch chain; on SM12x, "
            "FlashInfer's SM120 indexer, which scores and selects the top-k in "
            "one pass, for decode and extend. By default this is enabled "
            "wherever it is supported, and the runtime declines with a logged "
            "reason wherever any of that is missing. Pass "
            "--no-enable-dsa-fused-indexer to force the standard path.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
        ),
    ] = None


class ExecMamba(msgspec.Struct):
    """Namespace ``exec.mamba``."""

    _NS_PATH = "exec.mamba"

    # ---- derived: whether the mamba radix cache keeps its extra state buffer.
    #
    # One answer, computed at publish. There used to be three spellings of this
    # predicate -- a `ServerArgs` member for the resolution pipeline, a
    # `runtime_context` function for readers after publish, and the shared
    # helper both delegated to -- which is three places to keep saying the same
    # thing. The helper stays, because resolution needs it before there is a
    # bag to read; the other two are this.
    #
    # It reads `memory.disable_radix_cache` as well as the strategy below, so
    # it spans two namespaces and could not have been a method on either bag.
    enable_mamba_extra_buffer = Derived(
        fn="sglang.srt.arg_groups.model_override_base.mamba_extra_buffer_of",
        doc="Whether the hybrid-mamba radix cache keeps its extra state "
        "buffer: the radix cache is on and the strategy asks for one.",
    )
    enable_mamba_decode_tracking = Derived(
        fn="sglang.srt.arg_groups.model_override_base.mamba_decode_tracking_of",
        doc="Whether decode records reusable Mamba checkpoints.",
    )
    disable_mamba_decode_tracking: A[
        bool,
        Arg(
            help="Skip decode checkpoint tracking. The caller owns prompt checkpoint publication.",
            no_cli=True,
        ),
    ] = False
    decode_state_free_radix = Derived(
        fn="sglang.srt.arg_groups.model_override_base.decode_state_free_radix_of",
        doc="Whether a PD decode server's radix cache holds FULL KV only and "
        "each request keeps its own single Mamba state slot.",
    )
    enable_mamba_extra_buffer_lazy = Derived(
        fn="sglang.srt.arg_groups.overrides.mamba_extra_buffer_lazy_of",
        doc="The lazy variant: the strategy is `extra_buffer_lazy` exactly.",
    )
    mamba_path_state_cap = Derived(
        fn="sglang.srt.arg_groups.overrides.mamba_path_state_cap_of",
        doc="Soft cap on Mamba states per path (-1 for unlimited).",
    )
    mamba_backend: A[
        str,
        Arg(
            help="Choose the kernel backend for Mamba SSM operations. Default is 'triton'. Options: 'triton' (default), 'flashinfer' (requires FlashInfer with Mamba support).",
            choices=["triton", "flashinfer"],
        ),
    ] = "triton"
    mamba_ssm_dtype: A[
        Optional[str],
        Arg(
            help="The data type of the SSM states in mamba cache. If not set, will be read from model config (mamba_ssm_dtype).",
            choices=["float32", "bfloat16", "float16"],
        ),
    ] = None
    # Deprecated spelling; `--hybrid-cache-checkpoints-level 2` replaces it.
    # Its only command-line entry is the deprecated registration in server_args.
    mamba_max_states_per_path: A[
        Optional[int],
        Arg(
            help="Maximum number of cached Mamba states retained per root-to-tail "
            "path (-1 means unlimited). When enabled, after each insert the "
            "shallowest eligible interior states beyond the cap are removed while "
            "their full KV remains. Tail, fork, and locked nodes are preserved. "
            "Must be -1 or a positive integer.",
            no_cli=True,
        ),
    ] = None
    hybrid_cache_checkpoints_level: A[
        int,
        Arg(
            help="Level 2 keeps branch points and the checkpoints selected by "
            "--hybrid-cache-checkpoint-policy. Level 3 keeps every prefill chunk "
            "and decode boundary. Sliding-window models always keep every chunk.",
            choices=[2, 3],
        ),
    ] = 2
    hybrid_cache_checkpoint_policy: A[
        str,
        Arg(
            help="At level 2, keep the last prompt checkpoint (prefill), the last "
            "decode checkpoint (decode, falling back to the prompt), or both "
            "(default). The soft cap is two per path for both, one otherwise. "
            "Disaggregated prefill always checkpoints the prompt.",
            choices=["both", "prefill", "decode"],
        ),
    ] = "both"
    enable_mamba_cache_stochastic_rounding: A[
        bool,
        "Enable stochastic rounding when writing FP16 Mamba SSM cache states. Requires --mamba-ssm-dtype float16 and CUDA. With --mamba-backend triton, requires SM100.",
    ] = False
    mamba_cache_philox_rounds: A[
        int,
        "Number of Philox rounds to use for stochastic rounding of FP16 Mamba SSM cache writes. Triton uses the Triton default when set to 0; FlashInfer uses 10 rounds when set to 0.",
    ] = 0
    mamba_radix_cache_strategy: A[
        str,
        Arg(
            help="The strategy to use for mamba radix cache.",
            choices=["auto", "no_buffer", "extra_buffer", "extra_buffer_lazy"],
            resolvable=True,
        ),
    ] = "auto"
    uses_mamba_radix_cache: A[
        bool,
        Arg(
            help="(Derived) whether the model routes through the hybrid-mamba "
            "radix cache handling; resolved from the model architecture, no "
            "CLI surface.",
            no_cli=True,
            resolvable=True,
        ),
    ] = False
    decode_state_free_radix_default: A[
        bool,
        Arg(
            help="(Resolved) the model's default for SGLANG_DECODE_STATE_FREE_RADIX; "
            "set by model overrides, no CLI surface.",
            no_cli=True,
            resolvable=True,
        ),
    ] = False
    mamba_track_interval: A[
        int,
        "The interval to track the mamba state during decode.",
    ] = 256
    enable_int8_mamba_checkpoint: A[
        bool,
        "Store radix-cached linear-attn (mamba) states in int8 (separate checkpoint pool) for ~2x cached-prefix capacity at fixed memory.",
    ] = False
    int8_mamba_ckpt_size: A[
        Optional[int],
        "Number of int8 mamba checkpoint slots (default: 2x the active mamba pool size).",
    ] = None
    linear_attn_backend: A[
        str,
        Arg(
            help="The default kernel backend for linear attention (GDN/KDA). Can be overridden per-mode by --linear-attn-decode-backend and --linear-attn-prefill-backend. The Helion backend is KDA-only.",
            choices=LINEAR_ATTN_KERNEL_BACKEND_CHOICES,
        ),
    ] = "triton"
    linear_attn_decode_backend: A[
        Optional[str],
        Arg(
            help="Override the kernel backend for linear attention decode. If not set, uses --linear-attn-backend.",
            choices=LINEAR_ATTN_KERNEL_BACKEND_CHOICES,
        ),
    ] = None
    linear_attn_prefill_backend: A[
        Optional[str],
        Arg(
            help="Override the kernel backend for linear attention prefill/extend. If not set, uses --linear-attn-backend; compatible SM100 GDN models may automatically select FlashInfer.",
            choices=LINEAR_ATTN_KERNEL_BACKEND_CHOICES,
        ),
    ] = None
    linear_attn_verify_backend: A[
        Optional[str],
        Arg(
            help="Override the kernel backend for linear attention speculative target-verify. If not set, follows the decode backend (flashinfer decode -> flashinfer verify, except KDA with --enable-linear-replayssm-spec which falls back to triton; otherwise triton). KDA supports triton, nv_cutedsl, and flashinfer verify backends (flashinfer verify is unsupported with --enable-linear-replayssm-spec). aiter (ROCm, GDN only) runs linear-chain verify on aiter's FlyDSL kernels.",
            choices=LINEAR_ATTN_KERNEL_BACKEND_CHOICES + ["nv_cutedsl", "aiter"],
        ),
    ] = None
    # ReplaySSM buffered output-only linear-attn decode (GDN + KDA): per-slot
    # ring + periodic flush to cut per-step HBM state traffic.
    enable_linear_replayssm: A[
        bool,
        "Enable the ReplaySSM buffered output-only linear-attn decode kernel. "
        "Primarily a GDN (scalar-gate) decode-bandwidth optimization (~1.2-1.5x "
        "at batch >= 64). KDA uses its selected Triton or Helion implementation, "
        "but its per-K gate ring is larger and ReplaySSM is typically slower "
        "than packed KDA decode; benchmark before enabling it. Requires the "
        "Triton linear-attn decode backend, or Helion for KDA, and "
        "--mamba-radix-cache-strategy no_buffer (the default).",
    ] = False
    linear_replayssm_cache_len: A[
        int,
        "Ring-buffer length L for ReplaySSM linear-attn decode. The full recurrent state is flushed to HBM every L decode steps. With --enable-linear-replayssm-spec on GDN models it is also the spec-verify ring length, which must be a power of two, at least 16 and at least the number of draft tokens.",
    ] = 16
    # ReplaySSM spec-verify (Part B of RFC #28511): linear-attn target-verify via
    # fold-every-commit instead of per-draft full-state snapshots -- the verify
    # stores each draft step's raw inputs into a per-slot window and the commit
    # replays the accepted prefix into the fp32 checkpoint. GDN keeps a ring of
    # length --linear-replayssm-cache-len (a power of two, at least 16, that
    # holds the draft window); KDA folds a (raw v, pre-norm k, gate, beta) ring
    # of the same length. Linear-chain (topk <= 1) only.
    enable_linear_replayssm_spec: A[
        bool,
        "Enable the ReplaySSM spec-verify: fold-every-commit -- a per-slot raw-input window replaces the recurrent verify's per-draft full-state snapshots. GDN or KDA hybrid linear-attn models and Nemotron-H Mamba2 layers (with --mamba-backend flashinfer), linear-chain (--speculative-eagle-topk in {None, 1}) only.",
    ] = False


class ExecGraph(msgspec.Struct):
    """Namespace ``exec.graph``."""

    _NS_PATH = "exec.graph"

    # -------------------------------------------------------------------------
    # Cuda graphs
    # -------------------------------------------------------------------------
    cuda_graph_config: A[
        Optional[CudaGraphConfig],
        Arg(
            help='Per-phase CUDA graph settings as JSON, e.g. \'{"decode":{"backend":"full","max_bs":256},"prefill":{"backend":"breakable"}}\'. Allowed backends per phase: full, breakable, disabled. JSON wins over the per-phase --cuda-graph-* convenience flags and over legacy flags.',
            type_parser=parse_cuda_graph_config_arg,
        ),
    ] = None
    cuda_graph_backend_decode: A[
        Optional[Literal["full", "breakable", "disabled"]],
        Arg(
            help="Backend for the decode phase. Folds into cuda_graph_config[decode].backend.",
            choices=Backend.ALL,
            type_parser=parse_cuda_graph_backend_arg,
        ),
    ] = None
    cuda_graph_backend_prefill: A[
        Optional[Literal["full", "breakable", "disabled"]],
        Arg(
            help="Backend for the prefill phase. Folds into cuda_graph_config[prefill].backend.",
            choices=Backend.ALL,
            type_parser=parse_cuda_graph_backend_arg,
        ),
    ] = None
    cuda_graph_max_bs_decode: A[
        Optional[int], "Maximum batch size captured for the decode cuda graph."
    ] = None
    cuda_graph_max_bs_prefill: A[
        Optional[int], "Maximum batch size captured for the prefill cuda graph."
    ] = None
    cuda_graph_max_seq_len_prefill: A[
        Optional[int],
        "Longest sequence a prefill cuda graph replay admits; longer batches "
        "run eager prefill. Folds into cuda_graph_config[prefill].max_seq_len.",
    ] = None
    cuda_graph_bs_decode: A[
        Optional[List[int]],
        "Explicit list of batch sizes to capture for the decode cuda graph.",
    ] = None
    cuda_graph_bs_prefill: A[
        Optional[List[int]],
        "Explicit list of batch sizes to capture for the prefill cuda graph.",
    ] = None
    cuda_graph_prefill_max_context: A[
        Optional[int],
        Arg(
            help=(
                "Maximum context length supported by DeepSeek-V4 breakable/full "
                "prefill CUDA graphs. Context-shaped attention metadata and "
                "indexer logits are allocated at this fixed size instead of "
                "the model maximum. Larger live contexts fall back to eager."
                f"\n\n{human_readable_int.__doc__}"
            ),
            type_parser=human_readable_int,
            aliases=["--context-bucket"],
        ),
    ] = None
    disable_prefill_cuda_graph: A[
        bool,
        "Disable the prefill-phase CUDA graph. Convenience for --cuda-graph-backend-prefill=disabled.",
    ] = False
    disable_decode_cuda_graph: A[
        bool,
        "Disable the decode-phase CUDA graph. Convenience for --cuda-graph-backend-decode=disabled.",
    ] = False
    disable_cuda_graph: A[bool, Arg(no_cli=True)] = False
    disable_cuda_graph_padding: A[
        bool,
        "Disable cuda graph when padding is needed. Still uses cuda graph when padding is not needed.",
    ] = False
    enable_profile_cuda_graph: A[
        bool,
        "Enable profiling of cuda graph capture.",
    ] = False
    cuda_graph_persistence: A[
        Optional[Literal["save", "load"]],
        Arg(
            help="Persist the CUDA graphs across restarts with Foundry (optional dependency sglang[foundry]). 'save' captures as usual and writes the graphs and the memory layout they reference to an archive; 'load' rebuilds the graphs from that archive instead of capturing. SAVE and LOAD must use the same model, flags and GPUs. Decode graphs use the full backend; prefill graphs are 'full', 'breakable' or 'disabled' (default disabled).",
            choices=["save", "load"],
        ),
    ] = None
    cuda_graph_persistence_config: A[
        Optional[str],
        "Foundry TOML for --cuda-graph-persistence (workspace_root, base_addr, region_size, scratch_space_size, ...). Its 'mode' key is ignored: the flag's mode wins. Defaults: archive in ./foundry_archive.",
    ] = None
    enable_cudagraph_gc: A[
        bool,
        "Enable garbage collection during CUDA graph capture. If disabled (default), GC is frozen and paused during capture, which speeds it up and keeps a collection from invalidating the graph.",
    ] = False
    debug_cuda_graph: A[
        bool,
        "Enable debug/eager mode for CUDA graph using breakable CUDA graph. When enabled, graph breaks are inserted so every operation runs eagerly while still going through the CUDA graph capture / replay path. Useful for debugging CUDA graph capture / replay issues.",
    ] = False

    # -------------------------------------------------------------------------
    # Torch compile
    # -------------------------------------------------------------------------
    enable_torch_compile: A[
        bool, "Optimize the model with torch.compile. Experimental feature."
    ] = False
    enable_torch_compile_debug_mode: A[
        bool,
        "Enable debug mode for torch compile",
    ] = False
    torch_compile_max_bs: A[
        int,
        "Set the maximum batch size when using torch compile.",
    ] = 32


class ExecComm(msgspec.Struct):
    """Namespace ``exec.comm``."""

    _NS_PATH = "exec.comm"

    # -------------------------------------------------------------------------
    # Communication and kernels
    # -------------------------------------------------------------------------
    enable_layerwise_nvtx_marker: A[
        bool, "Enable layerwise NVTX profiling annotations for the model."
    ] = False
    enable_nccl_nvls: A[
        bool, "Enable NCCL NVLS for prefill heavy requests when available."
    ] = False
    enable_symm_mem: A[
        bool,
        Arg(
            help="Enable NCCL symmetric memory for fast collectives.",
            resolvable=True,
        ),
    ] = False
    disable_custom_all_reduce: A[
        bool,
        Arg(
            help="Disable the custom all-reduce kernel and fall back to NCCL.",
            resolvable=True,
        ),
    ] = False
    enable_mscclpp: A[
        bool,
        "Enable MSCCL++ for tuned AllReduce and AllGather messages, with NCCL fallback.",
    ] = False
    enable_torch_symm_mem: A[
        bool,
        "Enable using torch symm mem for all-reduce kernel and fall back to NCCL. Only supports CUDA device SM90 and above. SM90 supports world size 4, 6, 8. SM100 supports world size 6, 8.",
    ] = False
    enable_scattered_sconv: A[
        bool,
        "Inkling: replace the attention/MLP output all-reduce with a hidden-dimension reduce-scatter, run the channelwise output short convolution on the [T, H/P] shard, then all-gather before the residual add. This shards the convolution cache across tensor-parallel ranks without changing communication volume.",
    ] = False
    pre_warm_nccl: A[
        bool,
        "Pre-warm NCCL/RCCL communicators during startup to reduce P99 TTFT cold-start latency. Default: enabled for AMD/HIP (RCCL), disabled for NVIDIA/CUDA (NCCL).",
    ] = False
    boundary_reduction: A[
        Literal["auto", "ar", "rs", "rsv", "rs+rsv"],
        Arg(
            help="Select FFN boundary reduction: ar uses all-reduce then token "
            "redistribution; rs and rsv permit fixed-size and variable-size "
            "reduce-scatter respectively; rs+rsv permits both (RSv first). "
            "Unsupported paths fall back to ar. The option applies to the FFN "
            "stages of decoders built with stage boundaries and DeepSeek-V4 "
            "synchronous MoE DP returns. Auto resolves the model default; V4 "
            "preserves SGLANG_DP_USE_REDUCE_SCATTER defaults. Other models ignore "
            "it. Required attention, MoE and TBO collectives and all-reduce "
            "fusion are unaffected.",
            resolvable=True,
        ),
    ] = "auto"
    enable_quant_communications: A[
        Optional[bool],
        "Enable INT8 quantization of TP communications (limited support).",
    ] = False
    enforce_disable_flashinfer_allreduce_fusion: A[
        bool,
        "Enforce disable FlashInfer allreduce fusion.",
    ] = False
    flashinfer_allreduce_fusion_backend: A[
        Optional[Literal["auto", "trtllm", "mnnvl", "cutedsl"]],
        Arg(
            help=(
                "Enable FlashInfer allreduce fusion and choose backend. "
                "Requires SM90 or SM10X NVIDIA GPUs. "
                "When unspecified, it can be enabled automatically only on "
                "SM10X for supported models; on SM90, fusion is opt-in. "
                "'auto': choose mnnvl on Blackwell (SM100/SM103) systems "
                "(single- and multi-node) and trtllm on SM90 single-node systems. "
                "'trtllm': available on single-node systems only. "
                "'mnnvl': available on SM90 single-node systems and SM100/SM103 "
                "single-node or multi-node systems via MNNVL fabric. "
                "'cutedsl': Blackwell-only bf16 MNNVL CuTe DSL backend; also "
                "fuses the MoE finalize and the shared-expert add into the "
                "collective when the MoE runner can defer them. "
                "Fuses allreduce with Residual + RMSNorm for supported MoE models."
            ),
            resolvable=True,
        ),
    ] = None
    enable_aiter_allreduce_fusion: A[
        bool,
        Arg(
            help=(
                "Fuse the tensor-parallel all-reduce with the residual add and "
                "RMSNorm on ROCm, through aiter or custom all-reduce v2."
            ),
            aliases=["--enable-rocm-allreduce-fusion"],
            resolvable=True,
        ),
    ] = False
    disable_aiter_allreduce_fusion_in_prefill: A[
        bool,
        Arg(
            help=(
                "Disable Aiter AllReduce Fusion for prefill batches "
                "(EXTEND / MIXED) while keeping it for decode. "
                "Only meaningful with --enable-aiter-allreduce-fusion."
            ),
            resolvable=True,
        ),
    ] = False
    disable_aiter_allreduce_fusion_in_decode: A[
        bool,
        Arg(
            help=(
                "Disable Aiter AllReduce Fusion for decode batches (DECODE / "
                "TARGET_VERIFY / draft-extend / IDLE) while keeping it for prefill. "
                "Only meaningful with --enable-aiter-allreduce-fusion."
            ),
            resolvable=True,
        ),
    ] = False


class ExecMoe(msgspec.Struct):
    """Namespace ``exec.moe``."""

    _NS_PATH = "exec.moe"

    # ---- derived: computed at publish from the leaves below.
    is_ep_joiner = Derived(
        fn="sglang.srt.arg_groups.model_override_base.ep_joiner_of",
        doc="Whether this process was launched as an elastic-EP joiner (scale or recover).",
    )
    is_ep_scale_joiner = Derived(
        fn="sglang.srt.arg_groups.model_override_base.ep_scale_joiner_of",
        doc="Whether it is a scale-up joiner specifically.",
    )
    is_ep_offset_joiner = Derived(
        fn="sglang.srt.arg_groups.model_override_base.ep_offset_joiner_of",
        doc="Whether it takes a specific global rank (scale, or recover at offset > 0).",
    )
    enable_fused_moe_sum_all_reduce: A[
        bool,
        "Enable fused moe triton and sum all reduce.",
    ] = False
    moe_a2a_backend: A[
        Literal[
            "none",
            "deepep",
            "mooncake",
            "nixl",
            "mori",
            "ascend_fuseep",
            "flashinfer_nvlink_one_sided",
            "megamoe",
            "deepep_v2",
            "ascend_ops",
            "pplx",
            "flashinfer_megamoe",
            "mscclpp",
            "mlu",
        ]
        | None,
        Arg(
            help="Choose the backend for MoE A2A. 'flashinfer_nvlink_one_sided' is "
            "FlashInfer's NVLink one-sided all-to-all.",
            type_parser=reject_removed_choice("moe_a2a_backend"),
            choices=[
                "none",
                "deepep",
                "mooncake",
                "nixl",
                "mori",
                "ascend_fuseep",
                "flashinfer_nvlink_one_sided",
                "megamoe",
                "deepep_v2",
                "pplx",
                "ascend_ops",
                "flashinfer_megamoe",
                "mscclpp",
                "mlu",
            ],
            resolvable=True,
            fallback="none",
        ),
    ] = None
    enable_w4a4_mxfp4_megamoe: A[
        bool,
        "Enable the W4A4 MXFP4 MegaMoE path: DeepGEMM's mxf4xmxf4 MMA type "
        "with --moe-a2a-backend megamoe, or FlashInfer's SM107 MXFP4 x MXFP4 "
        "MegaMoE for FP4-expert checkpoints with --moe-a2a-backend "
        "flashinfer_megamoe.",
    ] = False
    deepep_v2_mode: A[
        Literal["direct", "hybrid"],
        "DeepEP v2 ElasticBuffer communication topology, fixed at server init: "
        "`direct` (single-node NVLink) or `hybrid` (multi-node scale-out). "
        "Layout/grouped-GEMM and the decode CUDA graph are chosen per batch by "
        "inference phase, independent of this knob; not equivalent to DeepEP v1 "
        "normal/low_latency.",
    ] = "direct"
    moe_runner_backend: A[
        str,
        Arg(
            help="Choose the runner backend for MoE.",
            choices=MOE_RUNNER_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = "auto"
    # Recorded from the raw input: a backend resolved from auto, the
    # quantization or a model default leaves it False.
    _moe_runner_backend_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    flashinfer_mxfp4_moe_precision: A[
        Literal["default", "bf16", "fp8", "fp4"],
        "Choose the computation precision of flashinfer mxfp4 moe. "
        "On SM90, `fp8` selects the Humming-style MXFP4-weight x FP8-activation "
        "path introduced by FlashInfer #3738 and requires FlashInfer >= 0.6.18. "
        "With `--moe-runner-backend flashinfer_batch_invariant`, `default`/`fp8` "
        "selects MXFP4 x MXFP8 and `fp4` selects MXFP4 x MXFP4.",
    ] = "default"
    deepep_mode: A[
        Literal["auto", "normal", "low_latency"],
        "Select the mode when enable DeepEP or MoriEP MoE, could be `normal`, `low_latency` or `auto`. Default is `auto`, which means `low_latency` for decode batch and `normal` for prefill batch.",
    ] = "auto"
    mscclpp_mode: A[
        Literal["latency", "throughput"],
        "Select the transport mode for the `mscclpp` MoE A2A backend. "
        "The current SGLang integration requires `--ep-size` to equal "
        "`--tp-size`. "
        "`throughput` is reserved for future support.",
    ] = "latency"
    mscclpp_ep_layout: A[
        Literal["rank_major", "expert_major", "token_major"],
        "Select the MSCCL++ EP dispatch layout. "
        "`token_major` is reserved for future throughput support.",
    ] = "expert_major"
    fuseep_mode: A[
        Literal[1, 2],
        "Select the mode when enable Ascend FuseEP MoE, 1 -> dispatch_gmm_combine_decode is executed；2 -> dispatch_ffn_combine is executed (support hybrid deployment when 2).",
    ] = 2
    deepep_dispatcher_output_dtype: A[
        Literal["auto", "bf16", "fp8", "int8", "nvfp4"],
        "Select DeepEP dispatcher output dtype",
    ] = "auto"
    flashinfer_a2a_dispatch_type: A[
        Optional[Literal["auto", "bf16", "nvfp4", "mxfp8"]],
        "Select FlashInfer A2A dispatcher activation dtype.",
    ] = None
    ep_num_redundant_experts: A[
        int, "Allocate this number of redundant experts in expert parallel."
    ] = 0
    ep_dispatch_algorithm: A[
        Optional[Literal["static", "dynamic", "fake", "lp"]],
        "The algorithm to choose ranks for redundant experts in expert parallel.",
    ] = None
    init_expert_location: A[str, "Initial location of EP experts."] = "trivial"
    enable_eplb: A[bool, "Enable EPLB algorithm"] = False
    eplb_algorithm: A[str, "Chosen EPLB algorithm"] = "auto"
    eplb_rebalance_num_iterations: A[
        int, "Number of iterations to automatically trigger a EPLB re-balance."
    ] = 1000
    eplb_rebalance_layers_per_chunk: A[
        Optional[int],
        "Number of layers to rebalance per forward pass.",
    ] = None
    eplb_min_rebalancing_utilization_threshold: A[
        float,
        "Minimum threshold for GPU average utilization to trigger EPLB rebalancing. Must be in the range [0.0, 1.0].",
    ] = 1.0
    disable_flash_rebalance: A[
        bool,
        "Disable FlashRebalance (fused, peer-grouped, pipelined expert weight "
        "transfers during online EPLB rebalancing) and use the standard updater.",
    ] = False
    expert_distribution_recorder_mode: A[
        Optional[Literal["stat", "stat_approx", "per_pass", "per_token"]],
        "Mode of expert distribution recorder.",
    ] = None
    expert_distribution_recorder_buffer_size: A[
        Optional[int],
        "Circular buffer size of expert distribution recorder. Set to -1 to denote infinite buffer.",
    ] = None
    expert_balancedness_report_mode: A[
        Literal["off", "server_log", "prometheus", "both"],
        "Where to report expert balancedness. Options: off, server_log, prometheus, both.",
    ] = "off"
    deepep_config: A[
        Optional[str],
        "Tuned DeepEP config suitable for your own cluster. It can be either a string with JSON content or a file path.",
    ] = None
    moe_ascend_ops_config: A[
        Optional[str],
        (
            "Configuration for the ascend_ops MoE backend used by the main "
            "model and/or speculative draft as a JSON object, "
            'for example {"prefill":"alltoallv","decode":"fused_op"}. '
            "Either phase can select fused_op to use MegaMoE."
        ),
    ] = None
    elastic_ep_backend: A[
        Literal[None, "mooncake", "nixl"],
        Arg(
            help="Specify the collective communication backend for elastic EP. Supports 'mooncake' and 'nixl'.",
            action=NoneChoiceAction,
            action_kwargs={"choices": ["none", "mooncake", "nixl"]},
        ),
    ] = None
    enable_elastic_expert_backup: A[
        bool,
        "Enable elastic expert backup feature.",
    ] = False
    mooncake_ib_device: A[
        Optional[str],
        "The InfiniBand devices for Mooncake Backend transfer, accepts multiple comma-separated devices (e.g., --mooncake-ib-device mlx5_0,mlx5_1). Default is None, which triggers automatic device detection when Mooncake Backend is enabled.",
    ] = None
    enable_waterfill: A[
        bool,
        "Enable Waterfill: dispatch the fused shared expert as an extra routed expert slot to the least-loaded EP rank. Supports DeepEP and MegaMOE MoE A2A backends, implicitly enables shared-expert fusion, and supports --deepep-mode auto, normal, or low_latency when used with DeepEP. Use auto or low_latency for production DeepEP decode so CUDA graph remains enabled. Supported on DeepSeek-V3/R1 with EP >= 2.",
    ] = False
    ep_join_mode: A[
        Optional[Literal["scale", "recover"]],
        Arg(
            help="Join mode for elastic EP. 'recover' rejoins an existing slot after a fault. 'scale' joins as a new rank beyond the original group size and requires --node-rank 1.",
            cli_name="--elastic-ep-join-mode",
            choices=["scale", "recover"],
        ),
    ] = None
    elastic_ep_scale_timeout: A[
        float, "Timeout in seconds for a pending elastic EP scale operation."
    ] = 600
    elastic_ep_retiree_lifecycle: A[
        Literal["self_exit", "external"],
        "Who ends a retired rank's process. 'self_exit' exits it once local cleanup "
        "finishes. 'external' parks it instead, so an orchestrator can terminate it "
        "after /is_scaling_elastic_ep reports the survivors committed.",
    ] = "self_exit"
    elastic_ep_live_scale: A[
        bool, "Keep serving on existing ranks during elastic EP scale-up preparation."
    ] = False
    elastic_ep_reuse_cuda_graph: A[
        bool,
        "Keep the decode CUDA graphs across an elastic EP scale-down instead of "
        "recapturing them. NIXL and elastic Mooncake a2a only. The dispatch keeps "
        "the width it was captured at, and the transport masks the retired ranks. "
        "A synchronous scale-up still recaptures; --elastic-ep-live-scale growth "
        "with NIXL reuses them.",
    ] = False
    disable_flashinfer_cutlass_moe_fp4_allgather: A[
        bool, "Disables quantize before all-gather for flashinfer cutlass moe."
    ] = False
    disable_shared_experts_fusion: A[
        bool,
        Arg(
            help="Disable the built-in shared experts fusion optimization for DeepSeek V3/R1. Note: Waterfill (--enable-waterfill) routes the shared expert as an extra MoE slot, so the shared expert is not separated from the MoE path when Waterfill is enabled.",
            resolvable=True,
        ),
    ] = False
    enforce_shared_experts_fusion: A[
        bool,
        "Enforce shared experts fusion even when it would normally be disabled (e.g. under DeepEP). On a Quark MXFP4 Qwen3.5/Qwen3.8 checkpoint that excludes its shared expert from quantization, this also quantizes that shared expert to MXFP4 while loading so it can be fused, which runs its weights and its input activations at MXFP4 where the standalone path ran in BF16 - validate accuracy before using it. Mutually exclusive with --disable-shared-experts-fusion.",
    ] = False
    moe_topk_norm_calibration: A[
        Literal["none", "token_alpha"],
        Arg(
            help='Test-time TopK norm calibration mode for dynamic num_experts_per_tok ("Watch Your Norms", Eq. 4 token_alpha). "none" disables calibration; "token_alpha" scales renormalized routed top-r weights by sum(top-r probs) / sum(top-k_train probs) when r != k_train.',
            choices=["none", "token_alpha"],
        ),
    ] = "none"
    moe_k_train: A[
        Optional[int],
        "Training-time top-k value (k_train) used as the reference probability mass denominator by --moe-topk-norm-calibration token_alpha. Defaults to the checkpoint's unmodified num_experts_per_tok before --json-model-override-args.",
    ] = None

    # -------------------------------------------------------------------------
    # Paged experts
    # -------------------------------------------------------------------------
    enable_paged_experts: A[
        bool,
        "Keep only --paged-experts-num-resident (K) routed experts per MoE layer on the GPU and "
        "page the rest from pinned host memory on demand. Single GPU; the experts must run on the "
        "triton or Marlin MoE runner (supported quantizations: see the Paged Experts docs). "
        "Decode CUDA graphs (full backend) are captured up to K // top_k requests; prefill "
        "graphs must be breakable or disabled.",
    ] = False
    paged_experts_num_resident: A[
        Optional[int],
        Arg(
            help="Number of routed experts per MoE layer kept resident on the GPU, at least the "
            "router's top-k; or 'auto' (the default): as many as fit in --mem-fraction-static "
            "next to a KV cache of --max-total-tokens, else of up to --max-running-requests, if "
            "you set it (else 1), requests of --context-length (default: the model's), at "
            "least one.",
            type_parser=_paged_experts_num_resident,
        ),
    ] = None
    paged_experts_enable_disk: A[
        bool,
        "Let Paged Experts write to disk under $SGLANG_CACHE_DIR/paged_experts: each MoE "
        "layer's experts are kept there (about the size of the experts), so that later starts "
        "read them instead of loading and repacking them, and experts that do not fit the "
        "host budget (--paged-experts-host-memory-gb) are served from there. Requires "
        "--enable-paged-experts.",
    ] = False
    paged_experts_host_memory_gb: A[
        Optional[float],
        "Pinned host memory (GiB) for the experts of all MoE layers with --enable-paged-experts. "
        "When not every expert fits, each layer keeps only some experts in pinned memory and "
        "reads the others from its file under $SGLANG_CACHE_DIR/paged_experts, which needs "
        "--paged-experts-enable-disk. Unset: every expert is pinned; with "
        "--paged-experts-enable-disk, the experts that do not fit what is available at "
        "startup within the container's memory limit go to disk, keeping 10 GiB free.",
    ] = None

    # -------------------------------------------------------------------------
    # Ktransformers/AMX expert parallelism
    # -------------------------------------------------------------------------
    kt_weight_path: A[
        Optional[str],
        "[ktransformers parameter] The path of the quantized expert weights for amx kernel. A local folder.",
    ] = None
    kt_method: A[
        str, "[ktransformers parameter] Quantization formats for CPU execution."
    ] = "AMXINT4"
    kt_cpuinfer: A[
        Optional[int], "[ktransformers parameter] The number of CPUInfer threads."
    ] = None
    kt_threadpool_count: A[
        int,
        "[ktransformers parameter] One-to-one with the number of NUMA nodes (one thread pool per NUMA).",
    ] = 2
    kt_num_gpu_experts: A[
        Optional[int], "[ktransformers parameter] The number of GPU experts."
    ] = None
    kt_max_deferred_experts_per_token: A[
        Optional[int],
        "[ktransformers parameter] Maximum number of experts deferred to CPU per token. All MoE layers except the final one use this value; the final layer always uses 0.",
    ] = None


class ExecOverlap(msgspec.Struct):
    """Namespace ``exec.overlap``."""

    _NS_PATH = "exec.overlap"

    # -------------------------------------------------------------------------
    # Two batch overlap
    # -------------------------------------------------------------------------
    enable_two_batch_overlap: A[
        bool,
        "Enabling two micro batches to overlap.",
    ] = False
    enable_single_batch_overlap: A[
        bool, "Let computation and communication overlap within one micro batch."
    ] = False
    tbo_token_distribution_threshold: A[
        float,
        "The threshold of token distribution between two batches in micro-batch-overlap, determines whether to two-batch-overlap or two-chunk-overlap. Set to 0 denote disable two-chunk-overlap.",
    ] = 0.48


class ExecOffload(msgspec.Struct):
    """Namespace ``exec.offload``."""

    _NS_PATH = "exec.offload"

    # -------------------------------------------------------------------------
    # Offloading
    # -------------------------------------------------------------------------
    cpu_offload_gb: A[
        int,
        "How many GBs of RAM to reserve for CPU offloading.",
    ] = 0
    offload_group_size: A[
        int,
        "Number of layers per group in offloading.",
    ] = -1
    offload_num_in_group: A[
        int,
        "Number of layers to be offloaded within a group.",
    ] = 1
    offload_prefetch_step: A[
        int,
        "Steps to prefetch in offloading.",
    ] = 1
    offload_mode: A[str, "Mode of offloading."] = "cpu"
    ple_offload_embedding: A[
        Optional[bool],
        Arg(
            help="Offload Qwen4 PLE n-gram embedding weights to CPU pinned "
            "memory. Enabled by default for BF16 Qwen4-Exp on CUDA; use "
            "--no-ple-offload-embedding to disable.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
        ),
    ] = None

    ple_offload_backend: A[
        str,
        Arg(
            help="Host storage for the offloaded Qwen4 PLE n-gram table. "
            "'pinned' (default) uses CPU pinned memory. 'file' maps a sparse "
            "file under --ple-offload-dir and lets the gather kernel read it "
            "directly; use it on unified-memory devices (e.g. GB10 / DGX Spark) "
            "where pinned host memory comes out of the same pool as the model "
            "weights. Requires a device that reports "
            "cudaDevAttrPageableMemoryAccess (GB10, or HMM).",
            choices=["pinned", "file"],
        ),
    ] = "pinned"
    ple_offload_dir: A[
        Optional[str],
        Arg(
            help="Directory for the file-backed PLE table when "
            "--ple-offload-backend is 'file'. Defaults to "
            "$SGLANG_CACHE_DIR/ple/<model path>, one directory per checkpoint. "
            "The file is sparse and reused across restarts; put it on fast "
            "local storage (NVMe).",
        ),
    ] = None
    engram_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help="Where the DeepSeek-V4.1 Engram tables live, as JSON: "
            "'placement' gpu|cpu (device memory or host memory; on NPU, "
            "cpu uses the MemFabric host pool by default), 'replication' "
            "none|per_node|group_shards, 'lookup' "
            "auto|all_reduce|reduce_scatter|all_to_all|peer_read|all_gather; an omitted key "
            "takes the first value. 'group_shards' also takes 'group_size' and "
            "'group_store'. NPU host offload also accepts 'pool' with "
            "'store_url', 'world_size', 'contribute' (boolean), and optional "
            "'timeout_seconds' (default 1800) and 'executor' (mte by default; "
            "aicpu for A5 cross-node URMA). MemFabric assigns ranks and "
            "discovers contributors. Omit 'pool' to use a node-local pool. "
            "On Ascend A2, 'host_uva': true maps each rank's INT8 shard directly "
            "with 'placement': 'cpu', 'replication': 'none', and no 'pool'. "
            "See docs/advanced_features/engram.",
            type_parser=json.loads,
        ),
    ] = None


class ExecDllm(msgspec.Struct):
    """Namespace ``exec.dllm``."""

    _NS_PATH = "exec.dllm"

    # -------------------------------------------------------------------------
    # Diffusion LLM
    # -------------------------------------------------------------------------
    dllm_algorithm: A[
        Optional[str], "The diffusion LLM algorithm, such as LowConfidence."
    ] = None
    dllm_algorithm_config: A[
        Optional[str],
        "The diffusion LLM algorithm configurations. Must be a YAML file.",
    ] = None
    dllm_fdfo: A[
        bool,
        Arg(
            help="Enable First-Done-First-Out (FDFO) scheduling for diffusion LLM inference. Enabled by default; use --no-dllm-fdfo to fall back to synchronous block scheduling.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True


class ExecDeterministic(msgspec.Struct):
    """Namespace ``exec.deterministic``."""

    _NS_PATH = "exec.deterministic"

    # -------------------------------------------------------------------------
    # Deterministic inference
    # -------------------------------------------------------------------------
    enable_deterministic_inference: A[
        bool, "Enable deterministic inference mode with batch invariant ops."
    ] = False
    rl_on_policy_target: A[
        Optional[str],
        Arg(
            help="The training system that SGLang needs to match for true on-policy.",
            choices=RL_ON_POLICY_TARGET_CHOICES,
        ),
    ] = None
