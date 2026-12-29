"""Config fields of the ``spec`` namespace."""

from __future__ import annotations

import argparse
from typing import (
    Literal,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.choices import (
    LOAD_FORMAT_CHOICES,
    MOE_RUNNER_BACKEND_CHOICES,
    QUANTIZATION_CHOICES,
    reject_removed_choice,
)


class Spec(msgspec.Struct):
    """Namespace ``spec``."""

    _NS_PATH = "spec"
    # -------------------------------------------------------------------------
    # Speculative decoding
    # -------------------------------------------------------------------------
    speculative_algorithm: A[
        Optional[str],
        "Speculative algorithm. Builtins: EAGLE, EAGLE3, NEXTN, BISPEC, STANDALONE, NGRAM, DFLASH, DSPARK, UNO, CLOVER. DSPINE uses the DFLASH runtime. Or any name registered via `SpeculativeAlgorithm.register`.",
    ] = None
    speculative_clover_accept_rule: A[
        Literal["threshold", "exact"],
        "Clover draft acceptance: probability threshold or exact verify argmax match. "
        "Neither rule provides distribution-preserving stochastic acceptance.",
    ] = "threshold"
    speculative_clover_accept_ratio: A[
        float,
        "Clover threshold-rule ceiling (Medusa typical-acceptance epsilon). "
        "Binds only below the entropy term, which never exceeds the delta, "
        "so the default 1.0 leaves it inactive. (Optional)",
    ] = 1.0
    speculative_clover_accept_delta: A[
        float,
        "Clover threshold-rule entropy factor (Medusa typical-acceptance delta). "
        "The 0.6 default matches the reference Clover serving implementation.",
    ] = 0.6
    uno_lora_path: A[Optional[str], "Path to the UNO draft LoRA checkpoint."] = None
    speculative_draft_model_path: A[
        Optional[str],
        Arg(
            help="The path of the draft model weights. This can be a local folder or a Hugging Face repo ID.",
            aliases=["--speculative-draft-model"],
        ),
    ] = None
    speculative_boundary_reduction: A[
        Literal["ar", "rs", "rsv", "rs+rsv"],
        Arg(no_cli=True, resolvable=True),
    ] = "rs+rsv"
    speculative_draft_model_revision: A[
        Optional[str],
        "The specific draft model version to use. It can be a branch name, a tag name, or a commit id. If unspecified, will use the default version.",
    ] = None
    speculative_draft_load_format: A[
        Optional[str],
        Arg(
            help="The format of the draft model weights to load. If not specified, will use the same format as --load-format. Use 'dummy' to initialize draft model weights with random values for profiling.",
            choices=LOAD_FORMAT_CHOICES,
        ),
    ] = None
    speculative_num_steps: A[
        Optional[int],
        "The number of steps sampled from draft model in Speculative Decoding.",
    ] = None
    speculative_eagle_topk: A[
        Optional[int],
        "The number of tokens sampled from the draft model in eagle2 each step.",
    ] = None
    speculative_num_draft_tokens: A[
        Optional[int],
        "The number of tokens sampled from the draft model in Speculative Decoding.",
    ] = None
    speculative_dflash_block_size: A[
        Optional[int],
        "DFLASH draft input block size. Equal to --speculative-num-draft-tokens "
        "except for DMTP checkpoints whose verify window includes an extra proposal.",
    ] = None
    speculative_domino_candidate_pool_size: A[
        int,
        "Domino only. Size of the approximate block-shared base-logit candidate pool. Set to 0 to score the full vocabulary.",
    ] = 2048
    speculative_dfly_block_size: A[
        Optional[int],
        "DFLY only. Block size (verify window length: the bonus token plus the drafts). Sets --speculative-num-draft-tokens. Omit to read it from the checkpoint config, else 6.",
    ] = None
    speculative_dspark_block_size: A[
        Optional[int],
        "DSPARK only. Draft block size gamma (number of proposed draft tokens). The verify window is gamma + 1, so this sets --speculative-num-draft-tokens = gamma + 1. Omit to auto-infer gamma from the draft checkpoint block_size.",
    ] = None
    speculative_dspark_sps_table_path: A[
        Optional[str],
        "DSPARK only. Path to a pre-profiled SPS cost table (JSON) built offline with "
        "sglang.benchmark.dspark_sps_profiler, consumed by the ragged-verify "
        "scheduler (cap-accept / compact). Omit for an uninitialized flat "
        "constant-SPS table: the budget degenerates to verify-all (zero throughput "
        "gain by itself).",
    ] = None
    speculative_dspark_confidence_sts_path: A[
        Optional[str],
        "DSPARK only. Optional path to a per-position STS (sequential temperature "
        "scaling) calibration JSON, fit offline with sglang.benchmark.dspark_sts_fit. "
        "Calibrates the confidence-head survival probabilities the ragged-verify "
        "scheduler consumes. Omit to use identity (no calibration); losslessness is "
        "unaffected either way.",
    ] = None
    speculative_dspark_align_verify_tokens_to_graph_tier: A[
        bool,
        "DSPARK compact ragged-verify only. Fill the per-request verify lengths so "
        "the total verify-token count reaches the cuda-graph tier the forward is "
        "already padded to: round the dp-max scheduled total up to the captured "
        "token bucket and let the top-k allocator admit that many real draft tokens "
        "(confidence-ordered). This recovers the padding the forward pays for anyway "
        "-- both the cuda-graph bucket round-up and the dp cross-rank max -- turning "
        "it into extra real verification at the same step time. Off by default; when "
        "off the schedule is byte-for-byte unchanged.",
    ] = False
    speculative_accept_threshold_single: A[
        float,
        "Accept a draft token if its probability in the target model is greater than this threshold.",
    ] = 1.0
    speculative_accept_threshold_acc: A[
        float,
        "The accept probability of a draft token is raised from its target probability p to min(1, p / threshold_acc).",
    ] = 1.0
    speculative_use_rejection_sampling: A[
        bool, "Use rejection sampling for speculative decoding (requires topk=1)."
    ] = False
    speculative_use_block_verification: A[
        bool,
        "Use block verification for EAGLE/EAGLE3/NEXTN (requires topk=1) or for "
        "sampled DFLASH/DSPARK drafts, on CUDA, ROCm, or NPU.",
    ] = False
    speculative_token_map: A[
        Optional[str],
        "The path of the draft model's small vocab table.",
    ] = None
    speculative_token_map_record: A[
        bool,
        "Profiling run: dump finished requests once the server is up and, at "
        "graceful shutdown, write a --speculative-token-map list of their most "
        "frequent generated token ids (plus the raw counts beside it).",
    ] = False
    speculative_token_map_record_path: A[
        Optional[str],
        "Where --speculative-token-map-record writes the token map list "
        "(default: speculative_token_map.pt in the working directory); the counts "
        "go beside it, with a trailing .pt replaced by .counts.pt.",
    ] = None
    speculative_token_map_size: A[
        int,
        "Number of token ids in the list --speculative-token-map-record writes "
        "(at most the vocabulary).",
    ] = 65536
    speculative_attention_mode: A[
        str,
        Arg(
            help="Attention backend for speculative decoding operations (both target verify and draft extend). Can be one of 'prefill' (default) or 'decode'.",
            choices=["prefill", "decode"],
            resolvable=True,
        ),
    ] = "prefill"
    speculative_draft_attention_backend: A[
        Optional[str],
        Arg(
            help="Attention backend for speculative decoding drafting.",
            type_parser=reject_removed_choice("speculative_draft_attention_backend"),
            resolvable=True,
        ),
    ] = None
    speculative_dsa_topk_backend: A[
        str,
        Arg(
            help="DSA indexer top-k backend for speculative draft workers. Options: 'sgl-kernel', 'torch', 'flashinfer'. The 'torch' backend currently requires SGLANG_DSA_FUSE_TOPK=false.",
            choices=["sgl-kernel", "torch", "flashinfer"],
        ),
    ] = "sgl-kernel"
    speculative_draft_kv_cache_dtype: A[
        Optional[str],
        Arg(
            help="KV cache dtype for the speculative draft model only. The draft pool is "
            "allocated with one slot per target token (draft and target share a slot index "
            "space), so for a small draft it can still rival the target pool: a 5-layer "
            "DFLASH draft costs 10240 bytes/token in bf16. Setting fp8_e4m3 halves the draft "
            "pool; the saving shows up as free device memory, so raise "
            "--mem-fraction-static to convert it into KV capacity. Default follows "
            "--kv-cache-dtype.",
            choices=["auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16"],
            resolvable=True,
        ),
    ] = None
    speculative_dspark_lm_head_dtype: A[
        Optional[str],
        Arg(
            help="DSPARK only. Quantized dtype for the draft's projection through the "
            "target lm_head; the weight is quantized once and cached (about one extra "
            "byte per lm_head parameter). 'fp8' runs torch._scaled_mm and requires "
            "gfx95x; 'mxfp8' runs FlashInfer's CuTe DSL mm_mxfp8 and requires "
            "Blackwell; 'none' keeps the lm_head's own dtype even when a model "
            "defaults to a quantized dtype (e.g. Mistral Large 4 on SM100 defaults "
            "to 'mxfp8'). Target verify logits are unaffected.",
            choices=["none", "fp8", "mxfp8"],
            resolvable=True,
        ),
    ] = None
    speculative_draft_window_size: A[
        Optional[int],
        "Sliding window size for the draft model. Honored by Llama EAGLE-3 (`LlamaForCausalLMEagle3`), DFLASH, and the built-in EAGLE/MTP/STANDALONE draft-decode path on the Triton and FlashInfer draft backends; other EAGLE-3 backends (e.g. MLA-based drafters) silently ignore it. For Llama EAGLE-3, the drafter only attends to the most recent N keys (verifier hidden states + its own outputs); the verifier is unaffected. For DFLASH, the draft worker keeps a recent target-token window in its local KV cache (paged backends may retain up to one extra page on the left for alignment). For the built-in EAGLE/MTP/STANDALONE draft, each draft-decode step attends to a --speculative-draft-sink-size sink plus the most recent N tokens, leaving the target verify pass unchanged; it is ignored (with a warning) if the draft model has a native sliding window of its own. Default is full attention/context.",
    ] = None
    speculative_dflash_draft_kv_ring: A[
        bool,
        Arg(
            help="(Resolved) A DFLASH draft keeps its KV in a per-request ring of "
            "window + verify-block rows. On for an all-sliding-window MLA draft on "
            "trtllm_mla / cutedsl_mla, for an all-sliding-window MHA draft on "
            "trtllm_mha / fa3 / fa4, and for the Mistral Large 4 DSpark draft on "
            "SM100 with trtllm_mha. Set SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0 "
            "to disable. Under PD, both roles must agree. To enable the ring for "
            "Mistral Large 4, set SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 on both roles.",
            no_cli=True,
            resolvable=True,
        ),
    ] = False
    speculative_draft_sink_size: A[
        Optional[int],
        "Number of leading 'attention sink' tokens the draft always attends to, in addition to the --speculative-draft-window-size recent window (StreamingLLM-style). Honored only by the built-in EAGLE/MTP/STANDALONE draft-decode path on the Triton and FlashInfer draft backends; the Llama EAGLE-3 and DFLASH windows ignore it. 0/unset => pure recent window. Requires --speculative-draft-window-size.",
    ] = None
    speculative_moe_runner_backend: A[
        Optional[str],
        Arg(
            help="Choose the runner backend for MoE in speculative decoding. Defaults to --moe-runner-backend, except flashinfer_megamoe defaults the draft to flashinfer_trtllm (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support).",
            choices=MOE_RUNNER_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = None
    # Recorded by the speculative hook: a draft backend the user passed, or the
    # target's explicit one the draft inherits unchanged.
    _speculative_moe_runner_backend_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    speculative_moe_a2a_backend: A[
        Optional[str],
        Arg(
            help="Choose the backend for MoE A2A in speculative decoding. Defaults to --moe-a2a-backend, except flashinfer_megamoe defaults the draft to none (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support). ascend_ops is supported on NPU and uses --moe-ascend-ops-config.",
            type_parser=reject_removed_choice("speculative_moe_a2a_backend"),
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
                "mscclpp",
                "ascend_ops",
            ],
            resolvable=True,
        ),
    ] = None
    speculative_enable_w4a4_mxfp4_megamoe: A[
        Optional[bool],
        Arg(
            help="Whether the draft model's MXFP4 MegaMoE layers use the W4A4 "
            "mxf4xmxf4 MMA type (see --enable-w4a4-mxfp4-megamoe). Pass "
            "--no-speculative-enable-w4a4-mxfp4-megamoe to keep the draft on "
            "fp8xfp4 (W4A8) while the target runs W4A4. Same as "
            "--enable-w4a4-mxfp4-megamoe if unset.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = None
    speculative_draft_model_quantization: A[
        Optional[str],
        Arg(
            help="The quantization method for speculative model.",
            choices=QUANTIZATION_CHOICES,
            resolvable=True,
        ),
    ] = None
    # Internal provenance used after the public draft quantization inherits the
    # target value. It is a dataclass field so ServerArgs round-trips preserve
    # whether the user explicitly set the draft option; it has no CLI surface.
    _speculative_draft_quantization_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    # Preserve DSPINE checkpoint selection after resolving it to the DFLASH runtime.
    _allow_legacy_dspine: A[bool, Arg(no_cli=True, resolvable=True)] = False
    enable_multi_layer_eagle: A[
        bool,
        Arg(
            help="Enable multi-layer Eagle speculative decoding.",
            resolvable=True,
        ),
    ] = False
    speculative_adaptive: A[
        bool,
        "Enable adaptive speculative decoding that dynamically adjusts num_steps based on acceptance rate.",
    ] = False
    speculative_adaptive_config: A[
        Optional[str],
        "Path to a JSON config file for adaptive speculative decoding tuning knobs.",
    ] = None
    spec_trace_dir: A[
        Optional[str], "Directory to write decoupled speculative decoding trace files."
    ] = None

    # -------------------------------------------------------------------------
    # Speculative decoding (ngram)
    # -------------------------------------------------------------------------
    speculative_ngram_min_bfs_breadth: A[
        int,
        "The minimum breadth for BFS (Breadth-First Search) in ngram speculative decoding.",
    ] = 1
    speculative_ngram_max_bfs_breadth: A[
        int,
        "The maximum breadth for BFS (Breadth-First Search) in ngram speculative decoding.",
    ] = 10
    speculative_ngram_match_type: A[
        Literal["BFS", "PROB"],
        "The match type for cache tree.",
    ] = "BFS"
    speculative_ngram_max_trie_depth: A[
        int,
        "The max trie depth for ngram speculative decoding.",
    ] = 18
    speculative_ngram_capacity: A[
        int,
        "The cache capacity for ngram speculative decoding.",
    ] = 10 * 1000 * 1000
    speculative_ngram_external_corpus_path: A[
        Optional[str],
        "Path to an external JSONL corpus to pre-load into SAM at startup. Additional corpora can be added at runtime via POST /add_external_corpus.",
    ] = None

    # -------------------------------------------------------------------------
    # Speculative decoding (BiSpec dual-fidelity MoE)
    # -------------------------------------------------------------------------
    enable_bispec: A[
        bool,
        Arg(
            help="Enable BiSpec dual-fidelity MoE speculative decoding on EAGLE/EAGLE3/NEXTN.",
            resolvable=True,
        ),
    ] = False
    speculative_bispec_max_filter_steps: A[
        int,
        "Maximum number of 1-byte narrow-view filter passes before a coalesced exact audit pass.",
    ] = 5
    speculative_bispec_max_chain_tokens: A[
        int,
        "Maximum tentative chain tokens accumulated across BiSpec filter passes per cycle.",
    ] = 36
    speculative_bispec_margin_threshold: A[
        float,
        (
            "Narrow-view confidence margin below which a request counts toward the audit quorum "
            "(Top-1 vs Top-2 raw logit gap for greedy requests; post-sampling log-probability gap "
            "after temperature/top-p/top-k/min-p transforms for stochastic requests)."
        ),
    ] = 0.55
    speculative_bispec_quorum_ratio: A[
        float,
        "Fraction of requests below the margin threshold required to trigger an early coalesced audit.",
    ] = 0.5
    speculative_bispec_expert_budget_ratio: A[
        float,
        "Average fraction of routed experts retained in the survival-weighted narrow-view filter pool.",
    ] = 0.25
    speculative_bispec_enable_dual_plane_experts: A[
        bool,
        Arg(
            help="Pack unquantized target BF16 MoE weights into lossless 8+4+COO dual-fidelity planes.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True
    speculative_bispec_enable_hedge: A[
        bool,
        Arg(
            help="Attach a 1- to 2-token runner-up hedge branch at the weakest tentative chain step during audit.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True
    speculative_bispec_coo_mode: A[
        Literal[1, 2],
        Arg(
            help=(
                "Outlier lookup mode for BiSpec 8+4+COO full-view MoE ("
                "1: unconditional pre-dot BF16 tile restoration before tl.dot, "
                "never entering fast-band post-loop Band-COO or Split-K; "
                "2: zeros exceptional dense slots and on eligible SM89+ fast-band "
                "kernels sums dense products across K before adding exact BF16 "
                "Band-COO products with selective dense-vs-COO cancellation / "
                "Split-K partial-cancellation / subnormal repair, falling back to "
                "mode 1 pre-dot restoration when fast-band execution is unavailable; "
                "intra-dense cancellation across K tiles follows dense K-sum order "
                "rather than per-SUB_K interleaved order)."
            ),
            choices=[1, 2],
        ),
    ] = 2
    speculative_ngram_external_sam_budget: A[
        int,
        "Number of draft nodes reserved for the external SAM subtree in ngram speculative decoding.",
    ] = 0
    speculative_ngram_external_corpus_max_tokens: A[
        int,
        "Fail startup if the tokenized external ngram corpus exceeds this many tokens. Tune this based on your CPU memory budget.",
    ] = 10000000
