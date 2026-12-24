"""Heterogeneous PD codec.

Layers:
  * ``config``    -- input YAML -> prefill/decode parallelism, per-component
                     KV/state precisions, transfer mode (including layer-wise)
                     and operator-selection config;
  * ``contract``  -- fail-closed parser for the delivered prefill contract;
  * ``adapters``  -- per-model declarations of which components the handoff
                     carries, with sizes derived from the YAML precision;
  * ``operators`` -- conversion-operator SPI + registry (vendor plugins:
                     CUDA, Ascend, ...) and the composite framework backend;
  * ``worker``    -- prefill export worker (planning, packing, send);
  * ``receiver``  -- decode import worker (envelope validation, layer-wise
                     incremental import, completion accounting);
  * ``pack`` / ``spi`` -- frozen PDW2 envelope and backend SPI.

Framework code never imports vendor kernels; plugins register operators by
entry point (``sglang.pd_codec_operators``) or ``register_operator``.
"""

from sglang.srt.disaggregation.codec.pack import (
    CHUNK_SIZE,
    FLAG_LAST,
    FLAG_OPAQUE,
    FLAG_PAYLOAD_CRC,
    FLAG_TAIL,
    FORMAT_VERSION,
    HEADER_SIZE,
    MAGIC,
    MAX_PAYLOAD_BYTES,
    build_header,
    compute_checksum,
    crc32c,
    pack_envelope,
    unpack_header,
    verify_envelope,
    verify_payload,
)
from sglang.srt.disaggregation.codec.session import (
    CodecSession,
    CodecSessionConfig,
    load_session_config,
    session_config_from_dict,
)
from sglang.srt.disaggregation.codec.config import (
    CodecDeploymentConfig,
    ComponentPrecision,
    DeploymentError,
    Parallelism,
    load_codec_config,
    normalize_dtype,
    resolve_transfer_mode,
)
from sglang.srt.disaggregation.codec.operators import (
    ConversionOperator,
    OperatorBackend,
    OperatorCaps,
    OperatorPlan,
    OperatorQuery,
    register_builtin_operators,
    register_operator,
    resolve_operator,
)
from sglang.srt.disaggregation.codec.receiver import (
    BufferImportTarget,
    CodecImportSession,
    CodecImportWorker,
    EnvelopeError,
    ImportTarget,
    ReceivedMessage,
    decode_envelope,
)
from sglang.srt.disaggregation.codec.spi import ImportBuffer

from sglang.srt.disaggregation.codec.worker import (
    ChunkJob,
    CodecExportWorker,
    WorkerStats,
)
from sglang.srt.disaggregation.codec.adapters import (
    ComponentKind,
    ComponentSpec,
    FramePlan,
    ModelCodecAdapter,
    plan_chunk_frames,
    pool_payload_capacity,
    register_builtin_adapters,
    register_model_adapter,
    resolve_model_adapter,
)
from sglang.srt.disaggregation.codec.spi import (
    RAW_CODEC_ID,
    BlockDescriptor,
    CapabilityQuery,
    ComponentCaps,
    DTypePair,
    ScalarType,
    ShardRoute,
    WorkerContext,
    backend_name_from_config,
    builtin_component_caps,
    check_capability,
    component_family,
    describe_capability,
    negotiate_backend,
    BlockPlan,
    CodecBackend,
    CodecCaps,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ExportPlan,
    SelfCheckReport,
    load_entry_point_backends,
    register_builtin_backends,
    register_codec_backend,
    reset_registry_for_tests,
    resolve_codec_backend,
)

__all__ = [
    "RAW_CODEC_ID",
    "CHUNK_SIZE",
    "FLAG_LAST",
    "FLAG_OPAQUE",
    "FLAG_PAYLOAD_CRC",
    "FLAG_TAIL",
    "HEADER_SIZE",
    "MAGIC",
    "MAX_PAYLOAD_BYTES",
    "FORMAT_VERSION",
    "BlockDescriptor",
    "BlockPlan",
    "CapabilityQuery",
    "ChunkJob",
    "CodecExportWorker",
    "CodecSession",
    "CodecSessionConfig",
    "CodecBackend",
    "ComponentCaps",
    "ComponentKind",
    "ComponentSpec",
    "FramePlan",
    "ModelCodecAdapter",
    "CodecCaps",
    "CodecHandle",
    "ComponentId",
    "DTypePair",
    "Direction",
    "ExecutionDevice",
    "ScalarType",
    "WorkerContext",
    "backend_name_from_config",
    "ShardRoute",
    "ExportPlan",
    "SelfCheckReport",
    "build_header",
    "builtin_component_caps",
    "check_capability",
    "component_family",
    "describe_capability",
    "compute_checksum",
    "crc32c",
    "load_entry_point_backends",
    "load_session_config",
    "session_config_from_dict",
    "WorkerStats",
    "negotiate_backend",
    "plan_chunk_frames",
    "pool_payload_capacity",
    "register_builtin_adapters",
    "register_model_adapter",
    "pack_envelope",
    "register_builtin_backends",
    "register_codec_backend",
    "reset_registry_for_tests",
    "resolve_codec_backend",
    "resolve_model_adapter",
    "unpack_header",
    "verify_envelope",
    "verify_payload",
    # YAML deployment config + operator plugin surface + receive pipeline
    "CodecDeploymentConfig",
    "ComponentPrecision",
    "DeploymentError",
    "Parallelism",
    "load_codec_config",
    "normalize_dtype",
    "resolve_transfer_mode",
    "ConversionOperator",
    "OperatorBackend",
    "OperatorCaps",
    "OperatorPlan",
    "OperatorQuery",
    "register_builtin_operators",
    "register_operator",
    "resolve_operator",
    "BufferImportTarget",
    "CodecImportSession",
    "CodecImportWorker",
    "EnvelopeError",
    "ImportTarget",
    "ReceivedMessage",
    "decode_envelope",
    "ImportBuffer",
]
