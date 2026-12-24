"""Config fields of the ``model`` namespace."""

from __future__ import annotations

from types import MappingProxyType
from typing import (
    Dict,
    List,
    Literal,
    Optional,
    Union,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
    Derived,
    json_list_type,
    nullable_str,
)
from sglang.srt.arg_groups.choices import (
    KV_CACHE_DTYPE_CHOICES,
    LOAD_FORMAT_CHOICES,
    QUANTIZATION_CHOICES,
)
from sglang.srt.utils.common import human_readable_int


class Model(msgspec.Struct):
    """Namespace ``model``."""

    _NS_PATH = "model"

    # ---- derived: computed at publish from the leaves below.
    is_startup_weight_load_overlap = Derived(
        fn="sglang.srt.arg_groups.model_override_base.startup_weight_load_overlap_of",
        doc="Whether weight loading overlaps startup.",
    )

    # Runtime-only binding: a runner's model scope selects its role's resolved
    # layout; a caller that builds a model without a runner binds it itself.
    # None outside a model scope.
    shared_experts = Derived(
        doc="Shared-expert layout (SharedExpertsConfig) of the model being constructed or executed.",
        default=None,
    )

    execution_configs = Derived(
        doc="Resolved ModelExecutionConfig of each model in the process, by ModelRole.",
        default=MappingProxyType({}),
    )
    # Runtime-only: the MoE choices (MoeBackends) of the model being built or
    # executed, selected by a model scope. None outside one.
    moe_backends = Derived(
        doc="MoE runner and all-to-all choices (MoeBackends) of the current model.",
        default=None,
    )
    # Runtime-only binding: a runner's model scope selects its model's entry.
    linear_attn_backends = Derived(
        doc=(
            "Linear-attention kernels (LinearAttnBackends) of the model being "
            "built or executed; None outside a model scope or for a model "
            "without linear attention."
        ),
        default=None,
    )

    # -------------------------------------------------------------------------
    # Model and tokenizer
    # -------------------------------------------------------------------------
    model_path: A[
        str,
        Arg(
            help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
            aliases=["--model"],
        ),
    ]
    load_format: A[
        str,
        Arg(
            help="The format of the model weights to load. "
            '"auto" will try to load the weights in the safetensors format '
            "and fall back to the pytorch bin format if safetensors format "
            "is not available. "
            '"pt" will load the weights in the pytorch bin format. '
            '"safetensors" will load the weights in the safetensors format. '
            '"instanttensor" will load Safetensors weights using '
            "InstantTensor's high-performance distributed loader. "
            '"npcache" will load the weights in pytorch format and store '
            "a numpy cache to speed up the loading. "
            '"dummy" will initialize the weights with random values, '
            "which is mainly for profiling."
            '"gguf" will load the weights in the gguf format. '
            '"expert_pack" is experimental and loads only the validated '
            "DeepSeek-V4-Flash-0731 MXFP4 or text-only Kimi-K3 Q2_K GGUF "
            "model with routed experts stored in an SSD expert pack. "
            '"bitsandbytes" will load the weights using bitsandbytes '
            "quantization."
            '"layered" loads weights layer by layer so that one can quantize a '
            "layer before loading another to make the peak memory envelope "
            "smaller."
            '"presharded" performs a normal first-time load (with quantization), '
            "then dumps a per-rank/per-tensor sharded checkpoint with content "
            "deduplication into "
            "<model_path>/presharded/<parallelism+quant subfolder>/. "
            "Subsequent runs with the same parallelism+quantization config "
            "load directly from this presharded checkpoint and skip "
            "re-quantization. "
            "The dump directory must be on a shared filesystem across all "
            "ranks/nodes. Optional model_loader_extra_config roots: "
            "presharded_path (target) and draft_presharded_path (speculative "
            "draft); each replaces <model_path>/presharded and still gets a "
            "config subfolder appended. Use a writable path when model_path "
            "is read-only (e.g. HF cache mounts).",
            choices=LOAD_FORMAT_CHOICES,
        ),
    ] = "auto"
    model_loader_extra_config: A[
        str,
        "Extra config for model loader. This will be passed to the model loader "
        "corresponding to the chosen load_format. For load_format=presharded, "
        "JSON may include presharded_path (target cache root), "
        "draft_presharded_path (draft cache root), max_file_bytes, "
        "hash_num_threads, and verify_on_load.",
    ] = "{}"
    trust_remote_code: A[
        bool,
        "Whether or not to allow for custom models defined on the Hub in their own modeling files.",
    ] = False
    context_length: A[
        Optional[int],
        Arg(
            help="The model's maximum context length. Defaults to None (will use the value from the model's config.json instead)."
            f"\n\n{human_readable_int.__doc__}",
            type_parser=human_readable_int,
        ),
    ] = None
    is_embedding: A[
        bool,
        "Whether to use a CausalLM as an embedding model.",
    ] = False
    disable_normalize_embedding: A[
        bool,
        "Disable the L2 normalization the embedding Pooler applies after pooling, "
        "returning the raw pooled vector. Only affects models whose Pooler is built "
        "with normalize=True; custom poolers (cross-encoder, BERT pooler, vision "
        "pooler) are unaffected.",
    ] = False
    revision: A[
        Optional[str],
        "The specific model version to use. It can be a branch name, a tag name, or a commit id. If unspecified, will use the default version.",
    ] = None
    model_impl: A[
        str,
        Arg(
            help=(
                "Which implementation of the model to use.\n\n"
                '* "auto" will try to use the SGLang implementation if it exists '
                "and fall back to the Transformers implementation if no SGLang "
                "implementation is available.\n"
                '* "sglang" will use the SGLang model implementation.\n'
                '* "transformers" will use the Transformers model '
                '* "mindspore" will use the MindSpore model '
                "implementation.\n"
            )
        ),
    ] = "auto"
    model_config_parser: A[
        str,
        Arg(
            help=(
                'Which model-config parser to use. "auto" picks "mistral" '
                "via the is_mistral_model name heuristic or when the checkpoint "
                "ships params.json with no config.json or with Mistral-native "
                'consolidated weights, else "hf" '
                "(AutoConfig over config.json). Plugins can register additional "
                "parsers via @register_model_config_parser."
            )
        ),
    ] = "auto"
    json_model_override_args: A[
        str,
        "A dictionary in JSON string format used to override default model configurations.",
    ] = "{}"
    training_free_loop: A[
        Optional[str],
        Arg(
            help=(
                "Training-free looped transformer (arXiv:2605.23872), as a JSON "
                "object: iterate decoder layers [start, end) k times at inference "
                "with the anchored damped-Euler update. Keys: start, end, k "
                '(default 2), mode ("block": the window per iteration, default; '
                '"layer": each layer k times), anchor_beta (default 0.0), '
                'decode_mode ("full": decode steps loop too, default; "bypass": '
                'prefill only) and cache_strategy (the K/V the cache keeps: "first"; '
                '"last"; "last_iteration", default). Example: '
                '\'{"start":12,"end":15,"k":2,"anchor_beta":0.35}\'. Supported '
                "for GptOss, Llama, Qwen2, Qwen3 and Qwen3Moe causal LMs; other "
                "models fail at startup. Default: off."
            )
        ),
    ] = None
    inkling2_loop_num_passes: A[
        Optional[int],
        Arg(
            help=(
                "Number of loop passes for an inkling2_loop checkpoint with "
                "loop_config.is_varloop=true. Default: the checkpoint's num_passes."
            ),
        ),
    ] = None
    inkling2_loop_share_cache: A[
        bool,
        "Share one K/V cache per loop core layer across passes for an inkling2_loop "
        "checkpoint with loop_config.is_varloop=true. Every pass writes the shared "
        "cache, so later tokens read the last pass's K/V. By default each pass "
        "keeps its own cache.",
    ] = False
    inkling2_tool_call_author_name_mode: A[
        Optional[Literal["tool_name", "independent", "drop_name"]],
        Arg(
            help=(
                "The tool-call header an inkling2 checkpoint writes, which chat "
                "prompts render past tool calls with, between <|message_model|> and "
                "<|content_invoke_tool_json|>. 'tool_name': the tool's name "
                "(Inkling-2-Mini, Inkling-2-Small). 'independent': the assistant "
                "message's own name, empty when it has none. 'drop_name': assistant "
                "message names are dropped, so the header is always empty. Default: the "
                "checkpoint's config.json text_config.tool_call_author_name_mode, else "
                "'tool_name', as Inkling-2-Mini and Inkling-2-Small. Other models ignore it."
            ),
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Quantization and data type
    # -------------------------------------------------------------------------
    dtype: A[
        str,
        Arg(
            help=(
                "Data type for model weights and activations.\n\n"
                '* "auto" will use FP16 precision for FP32 and FP16 models, and '
                "BF16 precision for BF16 models.\n"
                '* "half" for FP16. Recommended for AWQ quantization.\n'
                '* "float16" is the same as "half".\n'
                '* "bfloat16" for a balance between precision and range.\n'
                '* "float" is shorthand for FP32 precision.\n'
                '* "float32" for FP32 precision.'
            ),
            choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
            resolvable=True,
        ),
    ] = "auto"
    quantization: A[
        Optional[str],
        Arg(
            help="The quantization method.",
            choices=QUANTIZATION_CHOICES,
            resolvable=True,
        ),
    ] = None
    quantization_param_path: A[
        Optional[str],
        Arg(
            help=(
                "Path to the JSON file containing the KV cache scaling factors. "
                "This should generally be supplied, when KV cache dtype is FP8. "
                "Otherwise, KV cache scaling factors default to 1.0, which may "
                "cause accuracy issues. "
            ),
            type_parser=nullable_str,
        ),
    ] = None
    kv_cache_dtype: A[
        str,
        Arg(
            help=(
                'Data type for kv cache storage. "auto" resolves per model and '
                "hardware: the model data type, unless the checkpoint declares "
                "an FP8 KV cache or the model sets its own default. On CUDA, "
                "DeepSeek sparse-attention (DSA) models resolve to fp8_e4m3 on "
                "SM100 and newer when the checkpoint allows FP8 KV and has no "
                "attention sinks, and to bfloat16 otherwise. Pin a dtype when "
                "comparing precision. "
                '"bf16" or "bfloat16" for BF16 KV cache. "fp8_e5m2" and '
                '"fp8_e4m3" are supported for CUDA 11.8+. "mxfp8" is supported '
                'by the FA4 backend. "nvfp4" selects '
                'the NVFP4 FP4 E2M1 KV cache recipe; "fp4_mx_block16" '
                "selects the MX-style block-size-16 FP4 E2M1 KV cache "
                'recipe; "fp4_e4m3_block16" selects the DeepSeek-V4.1 block-size-16 '
                "FP4 E2M1 recipe with E4M3 scales and no global scale (Qwen4-Exp QSA "
                'on Blackwell only; "auto" selects it for Qwen4 checkpoints there). '
                "All require CUDA 12.8+ and PyTorch 2.8.0+. "
                '"int8" stores the DSA MLA KV as a packed INT8 record and is '
                "supported for DSA models on Ascend A2 NPUs only. Out-of-tree "
                "platform plugins can register further values for KV cache formats "
                "that only their KV pool implements; in-tree platforms reject them."
            ),
            choices=KV_CACHE_DTYPE_CHOICES,
            resolvable=True,
        ),
    ] = "auto"
    kv_cache_dtype_skip_layers: A[
        Optional[List[str]],
        Arg(
            help=(
                "Layers that keep the model data type in the KV cache while "
                "the other layers use --kv-cache-dtype. Accepts "
                '"sliding_window", or the 0-based indices of exactly the '
                "sliding-window layers of a hybrid sliding-window model. "
                "Requires --kv-cache-dtype fp8_e4m3 and the trtllm_mha "
                "attention backend on NVIDIA Blackwell (SM100)."
            ),
            nargs="+",
        ),
    ] = None
    indexer_kv_cache_dtype: A[
        Optional[str],
        Arg(
            help=(
                "Quantization recipe for the DSA lightning-indexer KV cache "
                "(Ascend NPU only). None inherits from --kv-cache-dtype: an "
                "FP8 KV cache uses block-32 MXFP8 with E8M0 scales "
                "(quant_lightning_indexer quant_mode 3, the default behavior); "
                "an INT8 KV cache uses the INT8 indexer (v1 "
                "npu_quant_lightning_indexer, quant_mode 0); any other KV "
                "cache dtype leaves the quantized indexer disabled. "
                '"int8" stores the indexer keys in INT8 with FP16 scales and '
                "requires a non-FP8 main KV cache (e.g. the A2 INT8 DSA "
                'record); "fp8_e4m3" selects token-wise FP8 E4M3 with FP32 '
                'scales (quant_mode 1); "mxfp8" selects block-32 MXFP8 with '
                'E8M0 scales (quant_mode 3); "fp4_e2m1" selects block-32 '
                "MXFP4 with E8M0 scales (quant_mode 5). The fp8_e4m3/mxfp8/"
                "fp4_e2m1 recipes require an arch35 NPU; they pair with "
                "--kv-cache-dtype=fp8_e4m3 and may also be combined with a "
                "bf16 main cache, where only the indexer cache is "
                "quantized."
            ),
            choices=["int8", "fp8_e4m3", "mxfp8", "fp4_e2m1"],
            resolvable=True,
        ),
    ] = None
    qsa_indexer_dtype: A[
        str,
        Arg(
            help=(
                "Storage dtype of the compressed QSA indexer cache and index query "
                '(Qwen4-Exp). "fp8_e4m3" stores them as plain e4m3 and scores blocks '
                "with fp8 GEMMs (CUDA SM90+). The main KV cache is unaffected."
            ),
            choices=["auto", "bfloat16", "fp8_e4m3"],
        ),
    ] = "auto"
    modelopt_quant: A[
        Optional[Union[str, Dict]],
        (
            "The ModelOpt quantization configuration. Supported values: 'fp8', "
            "'int4_awq', 'w4a8_awq', 'nvfp4', 'nvfp4_awq'. This requires the "
            "NVIDIA Model Optimizer library to be installed: pip install "
            "nvidia-modelopt"
        ),
    ] = None
    modelopt_checkpoint_restore_path: A[
        Optional[str],
        (
            "Path to restore a previously saved ModelOpt quantized checkpoint. "
            "If provided, the quantization process will be skipped and the model "
            "will be loaded from this checkpoint."
        ),
    ] = None
    modelopt_checkpoint_save_path: A[
        Optional[str],
        (
            "Path to save the ModelOpt quantized checkpoint after quantization. "
            "This allows reusing the quantized model in future runs."
        ),
    ] = None
    modelopt_export_path: A[
        Optional[str],
        (
            "Path to export the quantized model in HuggingFace format after "
            "ModelOpt quantization. The exported model can then be used directly "
            "with SGLang for inference. If not provided, the model will not be "
            "exported."
        ),
    ] = None
    quantize_and_serve: A[
        bool,
        (
            "Quantize the model with ModelOpt and immediately serve it without "
            "exporting. This is useful for development and prototyping. For "
            "production, it's recommended to use separate quantization and "
            "deployment steps."
        ),
    ] = False
    rl_quant_profile: A[
        Optional[str],
        "Path to the FlashRL quantization profile. Required when using --load-format flash_rl.",
    ] = None  # For flash_rl load format

    # -------------------------------------------------------------------------
    # Model weight update and weight loading
    # -------------------------------------------------------------------------
    startup_weight_load_mode: A[
        Literal["serial", "overlap"],
        (
            "Control startup weight loading relative to CUDA graph capture. "
            "'serial' preserves the existing startup order; 'overlap' stages "
            "checkpoint files while CUDA graphs are captured and commits the "
            "real weights afterward."
        ),
    ] = "serial"
    custom_weight_loader: A[
        Optional[List[str]],
        Arg(
            help="The custom dataloader which used to update the model. Should be set with a valid import path, such as my_package.weight_load_func",
            nargs="*",
        ),
    ] = None
    weight_loader_disable_mmap: A[
        bool,
        "Disable mmap while loading weight using safetensors.",
    ] = False
    weight_loader_cooperative: A[
        Literal["auto", "on", "off"],
        "Control CooperativeLoad for startup safetensors loading ('auto', 'on', 'off'; default: 'auto'). When active, each safetensors shard is read on one rank of the TP group (which spans all ranks under TP, TP x EP and DP attention with EP) in parallel chunks, streamed to its GPU through reusable pinned bounce buffers, and shared over the GPU interconnect so disk and host memory see each shard once per group instead of once per rank. 'auto' enables it by default for verified (model, parallelism, target) combinations (DeepseekV4ForCausalLM / GlmMoeDsaForCausalLM and their NextN drafts on multi-node CUDA; NemotronHForCausalLM on single- and multi-node CUDA) when free VRAM fits a broadcast shard. 'on' enables it for any model whose load_weights streams weights (DeepseekV2ForCausalLM / DeepSeek-V3 / DeepseekV4ForCausalLM and their NextN drafts, GlmMoeDsaForCausalLM and GlmMoeDsaForCausalLMNextN, and NemotronHForCausalLM); GLM-5.3 (Glm5NextForConditionalGeneration and Glm5NextForConditionalGenerationNextN), other unmarked models, and runtime weight updates still use the default loader. 'off' always uses the default loader. In host read-ahead fallback, each rank reads ahead at most num_threads + 1 of its shards and no more bytes than max_inflight_bytes in --model-loader-extra-config (default: a quarter of the allocatable host memory, container limit included, split over the node's ranks). Applies to the multi-threaded safetensors loader when the TP group has more than one rank; separate --dp-size replicas each read the checkpoint.",
    ] = "auto"
    weight_loader_prefetch_checkpoints: A[
        bool,
        "Prefetch checkpoint files into OS page cache before loading. Each rank prefetches a fraction of the shards, reducing total network I/O on shared filesystems (NFS/Lustre) from N*checkpoint to 1*checkpoint. Recommended for models on network storage. When enabled, multi-threaded safetensors loading is disabled by default to avoid I/O oversubscription with the prefetch threads; set enable_multithread_load=true in --model-loader-extra-config to keep multi-threaded loading (e.g. on local NVMe where prefetch is a no-op).",
    ] = False
    weight_loader_prefetch_num_threads: A[
        int, "Number of threads per rank for checkpoint prefetching (default: 4)."
    ] = 4
    weight_loader_drop_cache_after_load: A[
        bool, "Call posix_fadvise(DONTNEED) on each safetensors shard after loading it."
    ] = False
    remote_instance_weight_loader_seed_instance_ip: A[
        Optional[str],
        "The ip of the seed instance for loading weights from remote instance.",
    ] = None
    remote_instance_weight_loader_seed_instance_service_port: A[
        Optional[int],
        "The service port of the seed instance for loading weights from remote instance.",
    ] = None
    remote_instance_weight_loader_send_weights_group_ports: A[
        Optional[List[int]],
        Arg(
            help="The communication group ports for loading weights from remote instance.",
            type_parser=json_list_type,
        ),
    ] = None
    remote_instance_weight_loader_backend: A[
        Literal["transfer_engine", "nccl", "modelexpress"],
        "The backend for loading weights from remote instance. Can be 'transfer_engine', 'nccl', or 'modelexpress'. Default is 'nccl'.",
    ] = "nccl"
    remote_instance_weight_loader_start_seed_via_transfer_engine: A[
        bool,
        "Start seed server via transfer engine backend for remote instance weight loader.",
    ] = False
    engine_info_bootstrap_port: A[
        int,
        "Port for the engine info bootstrap server. Default is 6789. Must be set explicitly when running multiple instances on the same node.",
    ] = 6789
    modelexpress_config: A[
        Optional[str],
        'JSON config for ModelExpress P2P weight loading. Keys: "url" (optional gRPC host:port override), "transport" ("nixl" or "transfer_engine"). Example: \'{"url": "localhost:8001", "transport": "nixl"}\'',
    ] = None
    download_dir: A[
        Optional[str],
        "Model download directory for huggingface.",
    ] = None
    model_checksum: A[
        Optional[str],
        Arg(
            help="Model file integrity verification. If provided without value, uses model-path as HF repo ID. Otherwise, provide checksums JSON file path or HuggingFace repo ID.",
            nargs="?",
            const="",
        ),
    ] = None
    delete_ckpt_after_loading: A[
        bool,
        "Delete the model checkpoint after loading the model.",
    ] = False
    # Checkpoint decryption
    decrypted_config_file: A[
        Optional[str],
        "The path of the decrypted config file.",
    ] = None
    decrypted_draft_config_file: A[
        Optional[str],
        "The path of the decrypted draft config file.",
    ] = None
    checkpoint_engine_wait_weights_before_ready: A[
        bool,
        "If set, the server will wait for initial weights to be loaded via checkpoint-engine or other update methods before serving inference requests.",
    ] = False

    # -------------------------------------------------------------------------
    # Weight cache
    # -------------------------------------------------------------------------
    weight_cache_mode: A[
        str,
        Arg(
            help="Weight cache mode. 'off': normal disk loading. "
            "'daemon': launch weight cache daemon (holds weights in GPU memory). "
            "Engine-spawned daemons are co-terminal with the engine and do NOT "
            "persist across restarts, so this alone does not speed up restart "
            "(the first start is slower). For fast recovery, run the standalone "
            "daemon (python -m sglang.srt.weight_cache.daemon) and connect with "
            "'client'. 'client': connect to existing daemon and load via IPC.",
            choices=["off", "daemon", "client"],
        ),
    ] = "off"
    weight_cache_socket: A[
        Optional[str],
        Arg(
            help="Unix socket path for weight cache daemon (client mode)."
            "If not set, derives the path from SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE "
            "using the caller's physical GPU UUID.",
        ),
    ] = None
    weight_cache_timeout: A[
        int,
        Arg(
            help="Timeout in seconds for weight cache daemon readiness (default: 1800).",
        ),
    ] = 1800
    weight_cache_transport: A[
        str,
        Arg(
            help="How the weight cache daemon shares weights with engines: "
            "'torch_ipc' (CUDA IPC handles; the engine dies with the daemon) or "
            "'vmm_fd' (CUDA or HIP VMM allocations passed as file descriptors; the "
            "engine maps them at addresses it reserves and keeps them if the "
            "daemon exits). The daemon's setting picks the transport, and "
            "'auto' means torch_ipc there for now. On an engine, 'auto' accepts "
            "whatever the daemon serves, while 'torch_ipc' or 'vmm_fd' refuses "
            "a daemon serving the other.",
            choices=["auto", "torch_ipc", "vmm_fd"],
        ),
    ] = "auto"
