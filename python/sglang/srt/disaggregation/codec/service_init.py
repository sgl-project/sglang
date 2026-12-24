"""Codec service init: lazily attach a CodecService to the P scheduler.

Called from the disaggregation-prefill init path after the KV pool and model
config exist. The service is created once per rank and started only when
--pd-config is present and --disaggregation-kv-transfer-dtype=bfloat16; when
disabled the call is a no-op and the native send path is unchanged.

The session is built from the delivered PD contract
(``get_disagg().pd_contract.fields``); the export worker is created lazily on
first chunk submit, after the first ``send_kv_chunk`` has passed a valid
sink (the Mooncake sender) via ``attach_sink``.
"""

from __future__ import annotations

import logging
from typing import Optional

from sglang.srt.disaggregation.codec.service import CodecService
from sglang.srt.disaggregation.codec.session import CodecSessionConfig
from sglang.srt.disaggregation.codec.sink import MooncakeSink

logger = logging.getLogger(__name__)

_service: Optional[CodecService] = None
_sink: Optional[MooncakeSink] = None


def codec_service() -> Optional[CodecService]:
    """The per-rank codec service, or None when not initialized."""
    return _service


def init_codec_service(
    *,
    scheduler,
    session_config: CodecSessionConfig,
    text_config,
) -> Optional[CodecService]:
    """Create and start the P-side codec service for this rank.

    No-op when --pd-config / bf16 transfer are not configured. The KV pool
    and req_to_token map come from the scheduler; the Mooncake sink is
    attached separately (``attach_sink``) once the disaggregation sender is
    initialized.
    """
    global _service
    if _service is not None:
        return _service
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    req_to_token = scheduler.req_to_token_pool.req_to_token
    if pool is None or req_to_token is None:
        raise RuntimeError(
            "codec service needs token_to_kv_pool and req_to_token_pool on the scheduler"
        )
    # A source page other than the pool's would misaddress every export.
    if pool.page_size != session_config.page_size:
        raise RuntimeError(
            f"codec source page {session_config.page_size} != serving pool "
            f"page {pool.page_size}"
        )
    mamba_index_map = getattr(
        scheduler.req_to_token_pool,
        "req_index_to_mamba_index_mapping",
        None,
    )
    _service = CodecService.create(
        session_config, text_config, pool, req_to_token,
        page_size=session_config.page_size,
        mamba_index_map=mamba_index_map,
        mamba_translate=getattr(
            scheduler.req_to_token_pool, "translate_mamba_indices", None),
    )
    logger.info("codec service created for rank %s", getattr(scheduler, "tp_rank", "?"))
    return _service


def attach_sink(
    *,
    session_id: str,
    dst_addrs,
    dst_lengths,
    ib_device: str = "",
    hostname: str = "",
    metadata_server: str = "P2PHANDSHAKE",
    protocol: Optional[str] = None,
) -> MooncakeSink:
    """Attach the Mooncake sink to the codec service and start the worker.

    Called once the disaggregation Mooncake sender has negotiated the D-side
    grant (dst_addrs/dst_lengths from the receiver registration).

    ``metadata_server``: the decode segment may live in a real metadata
    service (``SGLANG_PD_CODEC_METADATA_SERVER``), in which case P must
    resolve the peer through that service instead of P2PHANDSHAKE --
    otherwise a reconnect parses ``<session名>:<port>`` as a hostname and
    dies in DNS (SocketHandShake failure).  Defaults keep the bootstrap
    path unchanged.
    """
    global _sink
    if _service is None:
        raise RuntimeError("codec service not initialized")
    if _sink is None:
        _sink = MooncakeSink(
            _service.pools, session_id=session_id,
            dst_addrs=dst_addrs, dst_lengths=dst_lengths,
            ib_device=ib_device, hostname=hostname,
            metadata_server=metadata_server,
            protocol=protocol,
        )
        _service.start(_sink)
    return _sink


def attach_dump_sink(dump_dir: str):
    """Offline mode: start the codec service with a disk dump sink.

    Every wire envelope is written to ``dump_dir`` with a manifest instead
    of being sent over Mooncake, so the decode host can import the exact
    bytes locally while the inter-host network is down.
    """
    global _sink
    if _service is None:
        raise RuntimeError("codec service not initialized")
    if _sink is not None:
        return _sink
    from sglang.srt.disaggregation.codec.sink import DumpSink

    _sink = DumpSink(_service.pools, dump_dir)
    _service.start(_sink)
    logger.info("codec dump sink attached: dir=%s", dump_dir)
    return _sink
