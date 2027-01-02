"""Comprehensive unit & integration tests for SGLang MongrelKV (Mindfall Approach 2).

Covers:
1. Byte-exact cross-codec roundtrip for MKKV v1/v2 (Bolt E4B fa_5_11_17_23,
   l23q8_restq4 Q4/Q8 G32, BF16), Qwen4 MHSP v1/v2 (3.22x disk-quant FP32
   restore), and Cascade 3 CHSP v1/v2 (3.42x disk-quant FP32 restore), including
   direct parity against Mindfall's canonical Python golden exporter when present.
2. Exact FP64->FP32 RoPE position rebasing parity against SGLang's
   Gemma4RotaryEmbedding (Gemma-4 / Bolt E4B), NeoX, NORM, and pure-NoPE.
3. Sparse global-only KV injection into SGLang's SWAKVPool & MHATokenToKVPool
   (NHD and HND): global layers populated, SWA layers strictly untouched, exact
   ReqToTokenPool slot & RoPE offset alignment, and RadixCache isolation.
4. Hybrid recurrent-state (MHSP / CHSP) injection into HybridReqToTokenPool,
   MambaPool, HybridLinearKVPool, QSATokenToKVPool, ShortConvPool, and NGramPool,
   plus scrub / eviction / slot-reuse safety.
5. Fail-closed security & negative tests: disabled server flag, path traversal,
   symlink escape, disallowed extensions, FIFO/dir rejection, TOCTOU tampering,
   corrupt CRC32/SHA-256/combined checksum, system_prompt_sha256 &
   base_fingerprint / envelope fingerprint mismatches, truncated/trailing bytes,
   wrong magic/version/flags, NaN/Inf, negative/non-canonical Int8Group32,
   decompression bombs, out-of-range layers, and zero-overhead-when-disabled.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
from array import array
from pathlib import Path
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest
import torch

from sglang.srt.arg_groups.validation_hook import rust_server_unsupported_args
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    Gemma4RotaryEmbedding,
    Llama3RotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.yarn import YaRNScalingRotaryEmbedding
from sglang.srt.managers.io_struct import GenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.managers.req import Req, RetractionAction
from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BOLT_E4B_KV_HEADS,
    BOLT_E4B_L23Q8_RESTQ4_QUANTS,
    CHSP_KV_TYPE_F16,
    CHSP_KV_TYPE_F32_REJECTED,
    CHSP_KV_TYPE_Q8_0,
    CHSP_MAGIC,
    EMPTY_SYSTEM_PROMPT_SHA256,
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FLAG_RECURRENT_QUANT_BF16,
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
    MHSP_FIXED_HEADER_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_KV_TYPE_F16,
    MHSP_KV_TYPE_Q8_0,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MONGREL_KV_HEADER_BYTES,
    MONGREL_KV_MAGIC,
    MONGREL_KV_SCOPE_GENERIC_GLOBAL,
    MONGREL_KV_V2_DESC_BYTES,
    MONGRELKV_CACHE_NAMESPACE,
    SCOPE_TO_WIRE_ID,
    STANDARD_SALT_ESCAPE_PREFIX,
    WIRE_ID_TO_SCOPE,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    MongrelKvCodecError,
    MongrelKvInjectionError,
    MongrelKvPendingInjection,
    MongrelKvPolicy,
    MongrelKvSecurityError,
    Qwen4Header,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    RoPELayerParams,
    apply_mongrel_kv_plan,
    canonical_manifest_signing_bytes,
    compute_chat_system_prompt_sha256,
    compute_combined_page_checksum,
    compute_crc32,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    decode_chsp_page,
    decode_hybrid_recurrent_state,
    decode_mhsp_page,
    dequantize_hybrid_kv_tensor,
    dequantize_mkkv_layer,
    encode_chsp_page,
    encode_hybrid_kv_tensor,
    encode_hybrid_recurrent_state,
    encode_mhsp_page,
    encode_mongrel_kv_v1,
    encode_mongrel_kv_v2,
    escape_standard_cache_salt,
    extract_chsp_from_pools,
    extract_mhsp_from_pools,
    extract_mkkv_from_kv_pool,
    extract_rope_params_from_model,
    hybrid_recurrent_encoded_byte_len,
    inject_chsp_into_pools,
    inject_mhsp_into_pools,
    inject_mkkv_into_kv_pool,
    load_verified_page_payload,
    parse_any_mongrel_page,
    parse_mongrel_kv,
    parse_strict_json_object,
    rebase_rope_keys_f32,
    resolve_request_pages,
    scope_has_local_layers,
    scrub_injected_hybrid_slot,
    sign_manifest_hmac,
    validate_mongrel_kv_request_constraints,
    verify_manifest_hmac,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    get_parallel,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs


@pytest.fixture
def published_test_runtime():
    snap = snapshot_context()
    try:
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                attention_backend="torch_native",
            ),
            role="test",
        )
        yield
    finally:
        restore_context(snap)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _make_canonical_manifest(
    *,
    content_hash: str = "",
    checksum: str = "",
    representation_kind: str = "mongrel_kv",
    model_fingerprint: str = "",
    tokenizer_fingerprint: str = "",
    adapter_fingerprint: str | None = None,
    layer_set: list[int] | None = None,
    shape: list[int] | None = None,
    dtype: str = "",
    quantization: str = "",
    position_contract: str = "rope_delta",
    payload_reference: str = "page.mkkv",
    system_prompt_sha256: str | None = None,
    base_fingerprint: dict | None = None,
    captured_token_origin: int | None = None,
    enable_thinking: bool | None = None,
    family: str | None = None,
    n_pos: int | None = None,
    tmax: int | None = None,
    prefix_token_sha256: str | None = None,
    hmac_key: bytes | str | None = None,
) -> dict:
    """Build a canonical closed-schema MemoryPageManifest (spec/SECURITY.md §1.2)."""
    m: dict = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 1700000000,
        "valid_to_ts": 1900000000,
        "content_hash": content_hash,
        "source_byte_ranges": [],
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "token_ids": [],
        "byte_token_map": [],
        "embedder_fingerprint": "none",
        "representation_kind": representation_kind,
        "model_fingerprint": model_fingerprint,
        "adapter_fingerprint": adapter_fingerprint,
        "layer_set": list(layer_set) if layer_set is not None else [],
        "shape": list(shape) if shape is not None else [],
        "dtype": dtype,
        "quantization": quantization,
        "position_contract": position_contract,
        "payload_reference": payload_reference,
        "checksum": checksum,
    }
    if system_prompt_sha256 is not None:
        m["system_prompt_sha256"] = system_prompt_sha256
    if base_fingerprint is not None:
        m["base_fingerprint"] = base_fingerprint
    if captured_token_origin is not None:
        m["captured_token_origin"] = captured_token_origin
    if enable_thinking is not None:
        m["enable_thinking"] = enable_thinking
    if family is not None:
        m["family"] = family
    if n_pos is not None:
        m["n_pos"] = n_pos
    if tmax is not None:
        m["tmax"] = tmax
    if prefix_token_sha256 is not None:
        m["prefix_token_sha256"] = prefix_token_sha256
    if hmac_key is not None:
        m["manifest_hmac_hex"] = sign_manifest_hmac(m, hmac_key)
    return m


def _make_bolt_fa4_layers(
    n_tokens: int = 4,
    n_kv_heads: int = BOLT_E4B_KV_HEADS,
    head_dim: int = 512,
    seed: int = 17,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {
        lid: (
            rng.normal(0.0, 0.75, size=(n_tokens, n_kv_heads, head_dim)).astype(
                np.float32
            ),
            rng.normal(0.0, 0.75, size=(n_tokens, n_kv_heads, head_dim)).astype(
                np.float32
            ),
        )
        for lid in (5, 11, 17, 23)
    }


def _pack_f16_kv(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f2").tobytes()


def _pack_q8_0_kv(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(f32), axis=1)
    scales_f16 = np.where(amax > 0.0, amax / 127.0, 1.0).astype("<f2")
    eff = scales_f16.astype(np.float32)
    eff = np.where(eff > 0.0, eff, 1.0)
    q = np.clip(np.rint(f32 / eff[:, None]), -127.0, 127.0).astype(np.int8)
    packed = np.empty((f32.shape[0], 34), dtype=np.uint8)
    packed[:, :2] = scales_f16.view("<u2").view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = q.view(np.uint8)
    return packed.tobytes()


def _make_sample_chsp(
    *, kv_type: int = CHSP_KV_TYPE_F16, head_dim: int = 64, n_pos: int = 4
) -> CascadeStatePage:
    h = CascadeHeader(
        hidden=8,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=4,
        ssm_n_heads=4,
        ssm_head_dim=4,
        kv_type=kv_type,
        last_hidden_valid=1,
        position_contract=b"engine_nope",
        layer_pattern=b"MMA",
    )
    rng = np.random.default_rng(101)
    mamba_layers = tuple(
        CascadeMambaLayer(
            conv_state=rng.normal(0.0, 0.5, size=(h.conv_elements,)).astype(np.float32),
            ssm_state=rng.normal(0.0, 1.2, size=(h.ssm_elements,)).astype(np.float32),
        )
        for _ in range(h.n_mamba)
    )
    packer = _pack_f16_kv if kv_type == CHSP_KV_TYPE_F16 else _pack_q8_0_kv
    attn_layers = tuple(
        CascadeAttnLayer(
            k_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
            v_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
        )
        for _ in range(h.n_attn)
    )
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        family="cascade",
        version=1,
        flags=0,
        recurrent_quant="fp32",
        header_bytes=HYBRID_ENVELOPE_BYTES + h.encoded_len,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=64,
        model_fingerprint=_fp(1),
        tokenizer_fingerprint=_fp(2),
        adapter_fingerprint=_fp(3),
        prefix_token_sha256=_fp(4),
    )
    return CascadeStatePage(
        envelope=env,
        header=h,
        mamba_layers=mamba_layers,
        attn_layers=attn_layers,
        last_hidden=rng.normal(0.0, 0.25, size=(h.hidden,)).astype(np.float32),
        sha256="",
        crc32=0,
    )


def _make_sample_mhsp(
    *, kv_type: int = MHSP_KV_TYPE_F16, head_dim: int = 64, n_pos: int = 8
) -> Qwen4StatePage:
    h = Qwen4Header(
        hidden=4,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=head_dim,
        idx_hd=8,
        idx_kpool=4,
        ple_index=0,
        hc=2,
        gdn_nk=2,
        gdn_nv=4,
        gdn_dk=4,
        gdn_dv=8,
        gdn_dconv=3,
        ple_conv_k=2,
        ple_ngram=2,
        vocab=128,
        kv_type=kv_type,
        has_mtp=1,
        enable_thinking=0,
        reserved=0,
    )
    rng = np.random.default_rng(202)
    packer = _pack_f16_kv if kv_type == MHSP_KV_TYPE_F16 else _pack_q8_0_kv
    pool_stride = 4
    n_pool = n_pos // pool_stride
    layers = (
        Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=0,
                layer_type=MHSP_LAYER_TYPE_QSA,
                presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                pool_stride=pool_stride,
                n_pool=n_pool,
                reserved=0,
            ),
            k_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
            v_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
            indexer_ring=rng.normal(0.0, 0.3, size=(h.indexer_ring_elements,)).astype(
                np.float32
            ),
            indexer_pooled_keys=rng.normal(0.0, 0.3, size=(n_pool * h.idx_hd,)).astype(
                np.float32
            ),
        ),
        Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=1,
                layer_type=MHSP_LAYER_TYPE_GDN,
                presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride=1,
                n_pool=n_pos,
                reserved=0,
            ),
            gdn_conv_state=rng.normal(0.0, 0.4, size=(h.gdn_conv_elements,)).astype(
                np.float32
            ),
            gdn_state=rng.normal(0.0, 1.5, size=(h.gdn_state_elements,)).astype(
                np.float32
            ),
        ),
        Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=2,
                layer_type=MHSP_LAYER_TYPE_MTP,
                presence=MHSP_PRESENCE_KV,
                pool_stride=1,
                n_pool=n_pos,
                reserved=0,
            ),
            k_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
            v_bytes=packer(rng.normal(0.0, 0.5, size=(n_pos, h.n_kv_heads, head_dim))),
        ),
    )
    tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        family="qwen4",
        version=1,
        flags=0,
        recurrent_quant="fp32",
        header_bytes=HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=128,
        model_fingerprint=_fp(11),
        tokenizer_fingerprint=_fp(22),
        adapter_fingerprint=_fp(33),
        prefix_token_sha256=hashlib.sha256(tok_hist.astype("<i4").tobytes()).digest(),
    )
    return Qwen4StatePage(
        envelope=env,
        header=h,
        layers=layers,
        ple_conv=rng.normal(0.0, 0.2, size=(h.ple_conv_elements,)).astype(np.float32),
        tok_hist=tok_hist,
        last_h_nextn=rng.normal(0.0, 0.5, size=(h.nextn_elements,)).astype(np.float32),
        sha256="",
        crc32=0,
    )


def _make_hybrid_req_pool(
    *,
    num_slots: int,
    row_width: int,
    mamba_layers: list[int],
    conv_dim: int,
    conv_kernel: int,
    ssm_n_heads: int,
    ssm_head_dim: int,
    ssm_state_size: int,
    short_conv_layer_ids: list[int] | None = None,
    short_conv_state_shape: tuple[int, int] | None = None,
    ngram_context_len: int = 0,
) -> HybridReqToTokenPool:
    shape = Mamba2StateShape(
        conv=[(conv_dim, conv_kernel - 1)],
        temporal=(ssm_n_heads, ssm_head_dim, ssm_state_size),
        intermediate_size=ssm_n_heads * ssm_head_dim,
        conv_dim=conv_dim,
        ssm_state_size=ssm_state_size,
        num_heads=ssm_n_heads,
        head_dim=ssm_head_dim,
        state_size=ssm_state_size,
        conv_kernel=conv_kernel,
    )
    cache_params = Mamba2CacheParams(
        shape=shape,
        dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32),
        layers=mamba_layers,
    )
    return HybridReqToTokenPool(
        size=num_slots,
        mamba_size=num_slots,
        mamba_spec_state_size=0,
        row_width=row_width,
        device="cpu",
        enable_memory_saver=False,
        cache_params=cache_params,
        mamba_layer_ids=mamba_layers,
        enable_mamba_extra_buffer=False,
        enable_overlap_schedule=False,
        short_conv_layer_ids=short_conv_layer_ids,
        short_conv_state_shape=short_conv_state_shape,
        ngram_context_len=ngram_context_len,
        ngram_eos_token_id=0,
    )


# ---------------------------------------------------------------------------
# 1. MKKV v1 / v2 Codec & Cross-Codec Parity Tests
# ---------------------------------------------------------------------------


class TestMkkvCodec:
    @pytest.mark.parametrize("quant", ["bf16", "int8_g32", "int4_g32"])
    def test_v1_bolt_fa4_roundtrip_and_accuracy(self, quant: str):
        layers_kv = _make_bolt_fa4_layers(n_tokens=5, head_dim=512)
        blob = encode_mongrel_kv_v1(
            scope="fa_5_11_17_23",
            quant=quant,
            n_tokens=5,
            layers_kv=layers_kv,
            strict_bolt_geometry=True,
        )
        parsed = parse_mongrel_kv(blob, strict_bolt_geometry=True)
        assert parsed.version == 1
        assert not parsed.is_mixed_v2
        assert parsed.scope == "fa_5_11_17_23"
        assert parsed.layer_ids == (5, 11, 17, 23)
        assert not parsed.has_local_layers
        assert parsed.crc32 == compute_crc32(blob)
        assert parsed.sha256 == compute_sha256_hex(blob)

        tol = {"bf16": 0.02, "int8_g32": 0.03, "int4_g32": 0.35}[quant]
        for layer in parsed.layers:
            k_dec, v_dec = dequantize_mkkv_layer(
                layer, parsed.n_tokens, parsed.n_kv_heads
            )
            k_src, v_src = layers_kv[layer.layer_id]
            assert np.max(np.abs(k_dec - k_src)) < tol
            assert np.max(np.abs(v_dec - v_src)) < tol

    def test_v2_l23q8_restq4_roundtrip(self):
        layers_kv = _make_bolt_fa4_layers(n_tokens=6, head_dim=512)
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=6,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        parsed = parse_mongrel_kv(blob, strict_bolt_geometry=True)
        assert parsed.version == 2
        assert parsed.is_mixed_v2
        assert parsed.quant == "mixed_v2"
        assert parsed.group_size == 0
        assert parsed.layer_quants == BOLT_E4B_L23Q8_RESTQ4_QUANTS
        for layer in parsed.layers:
            k_dec, v_dec = dequantize_mkkv_layer(
                layer, parsed.n_tokens, parsed.n_kv_heads
            )
            k_src, v_src = layers_kv[layer.layer_id]
            tol = 0.03 if layer.layer_id == 23 else 0.35
            assert np.max(np.abs(k_dec - k_src)) < tol
            assert np.max(np.abs(v_dec - v_src)) < tol

    def test_v1_exact_int4_signed_nibbles(self):
        # Hand-assembled MKKV v1 donor_23_only int4_g32 blob verifying signed [-8, 7]
        # two's-complement nibbles (low=even, high=odd), matching llama.cpp test-mongrelkv.cpp.
        n_tokens, n_kv_heads, head_dim = 1, 2, 64
        elems = n_tokens * n_kv_heads * head_dim
        data_len = elems // 2
        scales_len = (elems // 32) * 2
        blob = bytearray()
        blob.extend(
            struct.pack(
                "<4sHBBHHIHH",
                MONGREL_KV_MAGIC,
                1,
                SCOPE_TO_WIRE_ID["donor_23_only"],
                2,  # v1 int4_g32
                32,
                n_kv_heads,
                n_tokens,
                1,
                0,
            )
        )
        blob.extend(
            struct.pack(
                "<HHBBIIII",
                23,
                head_dim,
                1,
                0,
                data_len,
                data_len,
                scales_len,
                scales_len,
            )
        )
        k_data = bytearray(data_len)
        v_data = bytearray(data_len)
        k_data[0] = 0x78  # lo=-8, hi=+7
        k_data[1] = 0x1F  # lo=-1, hi=+1
        v_data[0] = 0x87  # lo=+7, hi=-8
        k_scales = np.full(elems // 32, 0.5, dtype="<f2").tobytes()
        v_scales = np.full(elems // 32, 0.25, dtype="<f2").tobytes()
        blob.extend(k_data + v_data + k_scales + v_scales)

        parsed = parse_mongrel_kv(bytes(blob))
        k_out, v_out = dequantize_mkkv_layer(parsed.layers[0], n_tokens, n_kv_heads)
        k_flat = k_out.reshape(-1)
        v_flat = v_out.reshape(-1)
        assert k_flat[0] == -4.0
        assert k_flat[1] == 3.5
        assert k_flat[2] == -0.5
        assert k_flat[3] == 0.5
        assert v_flat[0] == 1.75
        assert v_flat[1] == -2.0

    def test_cross_codec_byte_exact_parity_with_mindfall_golden(self):
        mindfall_dir = os.environ.get("MINDFALL_REPO_DIR")
        if not mindfall_dir:
            pytest.skip("MINDFALL_REPO_DIR not set")
        golden_path = Path(mindfall_dir) / "train" / "export_mongrel_kv_golden.py"
        if not golden_path.is_file():
            pytest.skip(f"{golden_path} not present")
        spec = importlib.util.spec_from_file_location("mindfall_golden", golden_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        layers_kv = _make_bolt_fa4_layers(n_tokens=4, head_dim=512, seed=99)
        for quant in ("bf16", "int8_g32", "int4_g32"):
            mf_bytes = mod.encode_mongrel_kv_v1(
                scope="fa_5_11_17_23", quant=quant, n_tokens=4, layers_kv=layers_kv
            )
            sg_bytes = encode_mongrel_kv_v1(
                scope="fa_5_11_17_23",
                quant=quant,
                n_tokens=4,
                layers_kv=layers_kv,
                strict_bolt_geometry=True,
            )
            assert sg_bytes == mf_bytes, f"MKKV v1 {quant} wire bytes diverged!"
            parsed = parse_mongrel_kv(mf_bytes, strict_bolt_geometry=True)
            mf_dec = mod.decode_mongrel_kv_v1(mf_bytes)
            for layer in parsed.layers:
                k_sg, v_sg = dequantize_mkkv_layer(layer, 4, 2)
                k_mf, v_mf = mf_dec["layers"][layer.layer_id]
                np.testing.assert_array_equal(k_sg, k_mf)
                np.testing.assert_array_equal(v_sg, v_mf)

        mf_v2 = mod.encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=4,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
        )
        sg_v2 = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=4,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        assert sg_v2 == mf_v2, "MKKV v2 l23q8_restq4 wire bytes diverged!"
        parsed_v2 = parse_mongrel_kv(mf_v2, strict_bolt_geometry=True)
        mf_dec_v2 = mod.decode_mongrel_kv_v2(mf_v2)
        for layer in parsed_v2.layers:
            k_sg, v_sg = dequantize_mkkv_layer(layer, 4, 2)
            k_mf, v_mf = mf_dec_v2["layers"][layer.layer_id]
            np.testing.assert_array_equal(k_sg, k_mf)
            np.testing.assert_array_equal(v_sg, v_mf)


# ---------------------------------------------------------------------------
# 2. MHSP v1/v2 (Qwen4) and CHSP v1/v2 (Cascade 3) Codec Tests
# ---------------------------------------------------------------------------


class TestHybridStateCodecs:
    def test_mhsp_v1_and_v2_roundtrip_and_322x_ratio(self):
        page = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_Q8_0, head_dim=64, n_pos=8)
        v1_bytes = encode_mhsp_page(page, recurrent_quant="fp32")
        dec_v1 = decode_mhsp_page(v1_bytes)
        assert dec_v1.envelope.version == 1
        assert dec_v1.envelope.recurrent_quant == "fp32"
        assert encode_mhsp_page(dec_v1, recurrent_quant="fp32") == v1_bytes

        for q in ("int8_g32", "bf16"):
            v2_bytes = encode_mhsp_page(page, recurrent_quant=q)
            assert len(v2_bytes) < len(v1_bytes)
            dec_v2 = decode_mhsp_page(v2_bytes)
            assert dec_v2.envelope.version == 2
            assert dec_v2.envelope.recurrent_quant == q
            # Non-GDN fields are bit-identical!
            assert dec_v2.header == page.header
            np.testing.assert_array_equal(dec_v2.ple_conv, page.ple_conv)
            np.testing.assert_array_equal(dec_v2.tok_hist, page.tok_hist)
            np.testing.assert_array_equal(dec_v2.last_h_nextn, page.last_h_nextn)
            assert dec_v2.layers[0].k_bytes == page.layers[0].k_bytes
            assert dec_v2.layers[0].v_bytes == page.layers[0].v_bytes
            np.testing.assert_array_equal(
                dec_v2.layers[1].gdn_conv_state, page.layers[1].gdn_conv_state
            )
            orig_s = page.layers[1].gdn_state.astype(np.float64)
            got_s = dec_v2.layers[1].gdn_state.astype(np.float64)
            cos = float(
                np.dot(orig_s, got_s) / (np.linalg.norm(orig_s) * np.linalg.norm(got_s))
            )
            assert cos > 0.9999
            # Restoring v2 -> v1 produces canonical FP32 v1 wire size.
            assert len(encode_mhsp_page(dec_v2, recurrent_quant="fp32")) == len(
                v1_bytes
            )

        # Exact Qwen4-35B 3.22x page compression check matching mindfall/src/qwen4_state_page.rs.
        gdn_el = 32 * 128 * 128
        gdn_v1 = 30 * hybrid_recurrent_encoded_byte_len(gdn_el, "fp32", "v1")
        gdn_v2 = 30 * hybrid_recurrent_encoded_byte_len(gdn_el, "int8_g32", "v2")
        assert gdn_v1 == 62_914_560
        assert gdn_v2 == 16_711_680
        mhsp_v1_38 = 67_058_316
        mhsp_v2_38 = mhsp_v1_38 - gdn_v1 + gdn_v2
        assert mhsp_v2_38 == 20_855_436
        ratio_38 = mhsp_v1_38 / mhsp_v2_38
        assert 3.20 <= ratio_38 <= 3.23

    def test_chsp_v1_and_v2_roundtrip_and_342x_ratio(self):
        for kv_type in (CHSP_KV_TYPE_F16, CHSP_KV_TYPE_Q8_0):
            page = _make_sample_chsp(kv_type=kv_type, head_dim=64, n_pos=4)
            v1_bytes = encode_chsp_page(page, recurrent_quant="fp32")
            dec_v1 = decode_chsp_page(v1_bytes)
            assert dec_v1.envelope.version == 1
            assert encode_chsp_page(dec_v1, recurrent_quant="fp32") == v1_bytes

            for q in ("int8_g32", "bf16"):
                v2_bytes = encode_chsp_page(page, recurrent_quant=q)
                assert len(v2_bytes) < len(v1_bytes)
                dec_v2 = decode_chsp_page(v2_bytes)
                assert dec_v2.envelope.version == 2
                assert dec_v2.envelope.recurrent_quant == q
                assert dec_v2.header == page.header
                assert dec_v2.attn_layers == page.attn_layers
                np.testing.assert_array_equal(dec_v2.last_hidden, page.last_hidden)
                for orig_m, got_m in zip(page.mamba_layers, dec_v2.mamba_layers):
                    np.testing.assert_array_equal(got_m.conv_state, orig_m.conv_state)
                    a = orig_m.ssm_state.astype(np.float64)
                    b = got_m.ssm_state.astype(np.float64)
                    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
                    assert cos > 0.9999

        # Exact Cascade-3-30B 3.42x @ 37 tok & 2.67x @ 2048 tok ratio check
        # matching mindfall/src/cascade_state_page.rs.
        prod = CascadeHeader(
            hidden=2688,
            n_mamba=23,
            n_attn=6,
            n_heads=32,
            n_kv_heads=2,
            head_dim=128,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=4096,
            ssm_n_groups=8,
            ssm_state_size=128,
            ssm_n_heads=64,
            ssm_head_dim=64,
            kv_type=CHSP_KV_TYPE_Q8_0,
            last_hidden_valid=1,
            position_contract=b"engine_nope",
            layer_pattern=b"M" * 23,
        )
        hdr_b = HYBRID_ENVELOPE_BYTES + prod.encoded_len
        conv_b = prod.conv_elements * 4
        ssm_v1 = hybrid_recurrent_encoded_byte_len(prod.ssm_elements, "fp32", "v1")
        ssm_v2 = hybrid_recurrent_encoded_byte_len(prod.ssm_elements, "int8_g32", "v2")
        lh_b = prod.hidden * 4
        for n_pos, lo, hi in ((37, 3.40, 3.44), (2048, 2.65, 2.70)):
            attn_b = prod.n_attn * 2 * prod.attn_tensor_bytes(n_pos)
            tot_v1 = hdr_b + prod.n_mamba * (conv_b + ssm_v1) + attn_b + lh_b
            tot_v2 = hdr_b + prod.n_mamba * (conv_b + ssm_v2) + attn_b + lh_b
            assert lo <= (tot_v1 / tot_v2) <= hi

    def test_hybrid_recurrent_int8_subnormal_clamp_tail_and_zero_canonical(self):
        # Non-multiple-of-32 tail (37 elements)
        vals = np.array(
            [((i - 18.0) * 0.137 + (2.5 if i % 5 == 0 else -0.4)) for i in range(37)],
            dtype=np.float32,
        )
        raw = encode_hybrid_recurrent_state(vals, "int8_g32")
        assert len(raw) == hybrid_recurrent_encoded_byte_len(37, "int8_g32", "t")
        dec = decode_hybrid_recurrent_state(raw, 37, "int8_g32")
        cos = float(
            np.dot(vals.astype(np.float64), dec.astype(np.float64))
            / (np.linalg.norm(vals) * np.linalg.norm(dec))
        )
        assert cos > 0.9999

        # Subnormal scale underflow clamp: 1e-6 -> scale 0x0001 (2^-24), never wiped to 0.
        small = np.array(
            [1.0e-6 if i % 2 == 0 else -7.5e-7 for i in range(32)], dtype=np.float32
        )
        raw_small = encode_hybrid_recurrent_state(small, "int8_g32")
        assert struct.unpack_from("<H", raw_small, 0)[0] == 0x0001
        dec_small = decode_hybrid_recurrent_state(raw_small, 32, "int8_g32")
        assert np.all(dec_small != 0.0)
        assert np.max(np.abs(small - dec_small) / np.abs(small)) < 0.05

        # Sub-ULP (< 2^-25) canonicalizes to exact zero block (scale=0, q=0).
        tiny = np.full(32, 1.0e-12, dtype=np.float32)
        raw_tiny = encode_hybrid_recurrent_state(tiny, "int8_g32")
        assert raw_tiny == b"\x00" * 34
        np.testing.assert_array_equal(
            decode_hybrid_recurrent_state(raw_tiny, 32, "int8_g32"),
            np.zeros(32, dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# 3. RoPE Rebasing Parity against SGLang's Real Gemma4RotaryEmbedding
# ---------------------------------------------------------------------------


class TestRoPERebasing:
    def test_gemma4_proportional_rope_matches_sglang_rotary_embedding(self):
        head_dim = 512
        rope_dim = 128  # partial_rotary_factor = 0.25 on Bolt E4B global layers
        rope_base = 1_000_000.0
        n_tokens = 6
        n_kv_heads = 2
        delta_pos = 37

        rotary = Gemma4RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=rope_dim,
            max_position_embeddings=256,
            base=rope_base,
            is_neox_style=True,
            dtype=torch.float32,
        )
        torch.manual_seed(42)
        k_base = torch.randn(n_tokens, n_kv_heads, head_dim, dtype=torch.float32)
        pos0 = torch.arange(n_tokens, dtype=torch.long)
        pos_shifted = pos0 + delta_pos

        _, k_at_0 = rotary.forward_native(pos0, k_base.clone(), k_base.clone())
        _, k_at_shifted = rotary.forward_native(
            pos_shifted, k_base.clone(), k_base.clone()
        )

        rebased = rebase_rope_keys_f32(
            k_at_0.numpy(),
            delta_pos=delta_pos,
            params=RoPELayerParams(
                rope_dim=rope_dim,
                rope_base=rope_base,
                proportional=True,
                is_neox_style=True,
            ),
        )
        assert np.max(np.abs(rebased - k_at_shifted.numpy())) < 1e-5
        # Non-rotated tail coordinates must be bit-identical!
        pairs = rope_dim // 2
        half = head_dim // 2
        np.testing.assert_array_equal(
            rebased[:, :, pairs:half], k_at_0.numpy()[:, :, pairs:half]
        )
        np.testing.assert_array_equal(
            rebased[:, :, half + pairs :], k_at_0.numpy()[:, :, half + pairs :]
        )

    def test_neox_norm_nope_and_knorm_guard(self):
        rng = np.random.default_rng(7)
        k = rng.normal(size=(4, 2, 64)).astype(np.float32)
        # Pure NoPE pass-through
        out_nope = rebase_rope_keys_f32(
            k, delta_pos=19, params=RoPELayerParams(rope_dim=0, rope_base=10000.0)
        )
        np.testing.assert_array_equal(out_nope, k)

        # Forward + inverse shift roundtrip for NeoX and NORM
        for is_neox in (True, False):
            params = RoPELayerParams(
                rope_dim=64,
                rope_base=500000.0,
                proportional=False,
                is_neox_style=is_neox,
            )
            shifted = rebase_rope_keys_f32(k, delta_pos=23, params=params)
            restored = rebase_rope_keys_f32(shifted, delta_pos=-23, params=params)
            assert np.max(np.abs(restored - k)) < 1e-5

        # Post-RoPE K-norm guard fails closed on non-zero delta_pos
        with pytest.raises(MongrelKvInjectionError, match="K-norm"):
            rebase_rope_keys_f32(
                k,
                delta_pos=5,
                params=RoPELayerParams(
                    rope_dim=64, rope_base=10000.0, has_k_norm_after_rope=True
                ),
            )


# ---------------------------------------------------------------------------
# 4. Sparse Layer Injection into SGLang KV Pools & RadixCache Isolation
# ---------------------------------------------------------------------------


class TestSparsePoolInjectionAndRadixIsolation:
    def test_sparse_global_only_inject_into_swakvpool_leaves_swa_untouched(self):
        global_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in global_layers]
        swa_pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=512,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            full_kv_pool_kwargs={
                "page_size": 1,
                "enable_memory_saver": False,
                "device": "cpu",
                "head_num": 2,
                "head_dim": 512,
            },
            swa_kv_pool_kwargs={
                "page_size": 1,
                "enable_memory_saver": False,
                "device": "cpu",
                "head_num": 2,
                "head_dim": 256,
            },
        )
        # Fill SWA buffers with a sentinel pattern to prove bit-exact non-modification.
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            buf.fill_(3.25)
        swa_k_before = [b.clone() for b in swa_pool.swa_kv_pool.k_buffer]
        swa_v_before = [b.clone() for b in swa_pool.swa_kv_pool.v_buffer]

        req_pool = ReqToTokenPool(
            size=8, row_width=64, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]

        n_tokens = 4
        layers_kv = _make_bolt_fa4_layers(n_tokens=n_tokens, head_dim=512, seed=55)
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        parsed = parse_mongrel_kv(blob, strict_bolt_geometry=True)
        slots = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        pos_offset = 6
        rope_map = {
            lid: RoPELayerParams(
                rope_dim=128,
                rope_base=1_000_000.0,
                proportional=True,
                is_neox_style=True,
            )
            for lid in global_layers
        }

        res = inject_mkkv_into_kv_pool(
            parsed,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=slots,
            pos_offset=pos_offset,
            rope_params_by_layer=rope_map,
        )
        assert res.layers_written == (5, 11, 17, 23)
        assert res.n_tokens == n_tokens
        assert res.pos_offset == pos_offset

        # Exact ReqToTokenPool alignment at [pos_offset : pos_offset + n_tokens]
        assert req_pool.req_to_token[
            req_idx, pos_offset : pos_offset + n_tokens
        ].tolist() == [
            10,
            11,
            12,
            13,
        ]
        assert req_pool.req_to_token[req_idx, :pos_offset].tolist() == [0] * pos_offset

        # Global layers match dequantized + RoPE-rebased K and exact dequantized V
        for layer in parsed.layers:
            k_exp, v_exp = dequantize_mkkv_layer(layer, n_tokens, 2)
            k_exp = rebase_rope_keys_f32(
                k_exp, delta_pos=pos_offset, params=rope_map[layer.layer_id]
            )
            k_got, v_got = swa_pool.get_kv_buffer(layer.layer_id)
            np.testing.assert_allclose(k_got[slots].numpy(), k_exp, atol=1e-6)
            np.testing.assert_allclose(v_got[slots].numpy(), v_exp, atol=1e-6)
            # Slot 0 (padding) and untouched slot 1 remain zero
            assert torch.all(k_got[0] == 0)
            assert torch.all(k_got[1] == 0)

        # ALL 20 SWA layers remain 100% bit-exact untouched!
        for b_before, b_after in zip(swa_k_before, swa_pool.swa_kv_pool.k_buffer):
            assert torch.equal(b_before, b_after)
        for b_before, b_after in zip(swa_v_before, swa_pool.swa_kv_pool.v_buffer):
            assert torch.equal(b_before, b_after)

    def test_mha_hnd_4d_layout_and_atomic_failure_on_bad_layer(self):
        pool = MHATokenToKVPool(
            size=32,
            page_size=4,
            dtype=torch.float32,
            head_num=2,
            head_dim=64,
            layer_num=24,
            device="cpu",
            enable_memory_saver=False,
            kv_cache_layout="hnd",
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=32, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]
        layers_kv = _make_bolt_fa4_layers(n_tokens=3, head_dim=64, seed=12)
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=3,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
        )
        parsed = parse_mongrel_kv(blob)
        slots = torch.tensor([5, 6, 7], dtype=torch.int64)
        inject_mkkv_into_kv_pool(
            parsed,
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=slots,
            allow_partial_global_layers=True,
        )
        k_exp, v_exp = dequantize_mkkv_layer(parsed.layers[0], 3, 2)
        # HND shape: [num_pages, head_num, page_size, head_dim]
        for ti, slot in enumerate(slots.tolist()):
            np.testing.assert_allclose(
                pool.k_buffer[5][slot // 4, :, slot % 4, :].numpy(),
                k_exp[ti],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                pool.v_buffer[5][slot // 4, :, slot % 4, :].numpy(),
                v_exp[ti],
                atol=1e-6,
            )

        # Atomic failure: pool with only 20 layers rejects layer 23 BEFORE touching layer 5!
        small_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=64,
            layer_num=20,
            device="cpu",
            enable_memory_saver=False,
        )
        with pytest.raises(MongrelKvInjectionError, match="out of range"):
            inject_mkkv_into_kv_pool(
                parsed,
                token_to_kv_pool=small_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=slots,
                allow_partial_global_layers=True,
            )
        assert torch.all(small_pool.k_buffer[5] == 0)

    def test_radix_cache_isolation_and_namespace_anti_spoofing(self, tmp_path: Path):
        layers_kv = _make_bolt_fa4_layers(n_tokens=4, head_dim=512, seed=31)
        p1 = tmp_path / "page_a.mkkv"
        p2 = tmp_path / "page_b.mkkv"
        p1.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=4,
                layers_kv=layers_kv,
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        p2.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=4,
                layers_kv=_make_bolt_fa4_layers(n_tokens=4, head_dim=512, seed=32),
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan_a_t1 = resolve_request_pages(
            policy, mongrel_kv_page={"path": "page_a.mkkv", "tenant_id": "tenant-1"}
        )
        plan_a_t2 = resolve_request_pages(
            policy, mongrel_kv_page={"path": "page_a.mkkv", "tenant_id": "tenant-2"}
        )
        plan_b_t1 = resolve_request_pages(
            policy, mongrel_kv_page={"path": "page_b.mkkv", "tenant_id": "tenant-1"}
        )
        assert plan_a_t1 is not None and plan_a_t2 is not None and plan_b_t1 is not None
        assert plan_a_t1.radix_cache_salt.startswith(MONGRELKV_CACHE_NAMESPACE)
        assert plan_a_t1.radix_cache_salt != plan_a_t2.radix_cache_salt
        assert plan_a_t1.radix_cache_salt != plan_b_t1.radix_cache_salt

        # Real RadixCache with a standard text prefix cached
        cache = RadixCache.create_simulated(page_size=1)
        tokens = array("q", [101, 102, 103, 104, 105, 106])
        plain_req = Req(
            rid="plain-1",
            origin_input_text="hello",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        plain_req.bind_multimodal_cache_namespace()
        cache.insert(
            InsertParams(
                key=RadixKey.from_req(plain_req, tokens),
                value=torch.arange(1, len(tokens) + 1, dtype=torch.int64),
            )
        )
        assert cache.match_prefix(
            MatchPrefixParams(key=RadixKey.from_req(plain_req, tokens))
        ).device_prefix_len == len(tokens)

        # MongrelKV request NEVER matches plain text prefix and skips radix insertion!
        mk_req = Req(
            rid="mk-1",
            origin_input_text="hello",
            origin_input_ids=array("q", [105, 106]),
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_a_t1,
        )
        mk_req.bind_multimodal_cache_namespace()
        assert mk_req.cache_salt == plan_a_t1.radix_cache_salt
        assert mk_req.skip_radix_cache_insert is True
        assert mk_req.resumable_by_rebootstrap is False
        assert mk_req.reprefill_action() is RetractionAction.ABORT
        assert len(mk_req.origin_input_ids) == 4 + 2  # 4 injected + 2 live suffix
        assert (
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey.from_req(mk_req, tokens))
            ).device_prefix_len
            == 0
        )

        # Spoofing attempt: plain caller trying to pass the reserved MongrelKV salt prefix is escaped!
        spoof_req = Req(
            rid="spoof-1",
            origin_input_text="hello",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(max_new_tokens=4),
            cache_salt=plan_a_t1.radix_cache_salt,
        )
        spoof_req.bind_multimodal_cache_namespace()
        assert spoof_req.cache_salt != plan_a_t1.radix_cache_salt
        assert not spoof_req.cache_salt.startswith(MONGRELKV_CACHE_NAMESPACE)

        # init_next_round_input skips RadixCache matching and sets prefix_len = injected count,
        # so only the 2 live suffix tokens [105, 106] remain to be extended!
        mk_req.init_next_round_input(cache)
        assert mk_req.prefix_len == 4
        assert mk_req.kv.cache_protected_len == 0
        assert mk_req.get_extend_ids().tolist() == [105, 106]
        mk_req.extend_end = 6
        assert mk_req.extend_len == 2
        assert mk_req.get_extend_ids().tolist() == [105, 106]

        # TokenizedGenerateReqInput with mongrel_kv_plan round-trips cleanly via msgspec IPC!
        tok_in = TokenizedGenerateReqInput(
            rid="ipc-1",
            input_text="hello",
            input_ids=array("q", [105, 106]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            mongrel_kv_plan=plan_a_t1,
        )
        encoded = msgspec.msgpack.encode(tok_in.mongrel_kv_plan)
        decoded_plan = msgspec.msgpack.decode(encoded, type=type(plan_a_t1))
        assert decoded_plan == plan_a_t1


# ---------------------------------------------------------------------------
# 5. Hybrid Recurrent-State Pool Injection & Scrub / Eviction Safety
# ---------------------------------------------------------------------------


class TestHybridPoolInjectionAndCleanup:
    def test_chsp_v2_inject_into_mamba_and_hybrid_kv_pool_plus_scrub(self):
        page = _make_sample_chsp(kv_type=CHSP_KV_TYPE_Q8_0, head_dim=64, n_pos=4)
        v2_bytes = encode_chsp_page(page, recurrent_quant="int8_g32")
        dec = decode_chsp_page(v2_bytes)

        req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[0, 1],
            conv_dim=dec.header.conv_dim,
            conv_kernel=dec.header.ssm_conv_kernel,
            ssm_n_heads=dec.header.ssm_n_heads,
            ssm_head_dim=dec.header.ssm_head_dim,
            ssm_state_size=dec.header.ssm_state_size,
        )
        kv_pool = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=dec.header.n_kv_heads,
            head_dim=dec.header.head_dim,
            full_attention_layer_ids=[2],
            device="cpu",
            mamba_pool=req_pool.mamba_pool,
        )
        req_idx = req_pool.alloc_rows(1)[0]
        mamba_slot = int(req_pool.mamba_allocator.alloc(1).item())
        req_pool.req_index_to_mamba_index_mapping[req_idx] = 2
        kv_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

        res = inject_chsp_into_pools(
            dec,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=kv_slots,
            mamba_slot_idx=mamba_slot,
            attn_layer_ids=[2],
        )
        assert res.page_kind == "chsp"
        assert res.mamba_slot_idx == mamba_slot
        assert res.layers_written == (2,)
        # Logical mapping table is owned by allocator/pool; physical injection must not clobber it
        assert int(req_pool.req_index_to_mamba_index_mapping[req_idx].item()) == 2

        # Verify conv_state (transposed to [conv_dim, K-1]) and FP32 ssm_state in MambaPool!
        for l_idx, ml in enumerate(dec.mamba_layers):
            exp_conv = ml.conv_state.reshape(
                dec.header.ssm_conv_kernel - 1, dec.header.conv_dim
            ).T
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.conv[0][l_idx, mamba_slot].numpy(),
                exp_conv,
                atol=1e-6,
            )
            exp_ssm = ml.ssm_state.reshape(
                dec.header.ssm_n_heads,
                dec.header.ssm_head_dim,
                dec.header.ssm_state_size,
            )
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.temporal[l_idx, mamba_slot].numpy(),
                exp_ssm,
                atol=1e-6,
            )
        # Padding slot 0 untouched
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal[:, 0] == 0)

        # Verify dequantized Q8_0 attention KV matches in HybridLinearKVPool
        exp_k = dequantize_hybrid_kv_tensor(
            dec.attn_layers[0].k_bytes,
            kv_type=dec.header.kv_type,
            n_pos=dec.envelope.n_pos,
            n_kv_heads=dec.header.n_kv_heads,
            head_dim=dec.header.head_dim,
        )
        k_buf, _ = kv_pool.get_kv_buffer(2)
        np.testing.assert_allclose(k_buf[kv_slots].numpy(), exp_k, atol=1e-6)

        # Scrub + free slot and verify zero residual state and exact allocator count restoration
        avail_before = req_pool.mamba_allocator.available_size()
        scrub_injected_hybrid_slot(
            req_to_token_pool=req_pool,
            mamba_slot_idx=mamba_slot,
            token_to_kv_pool=kv_pool,
            req_pool_idx=req_idx,
        )
        assert torch.all(req_pool.mamba_pool.mamba_cache.conv[0][:, mamba_slot] == 0)
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal[:, mamba_slot] == 0)
        req_pool.mamba_allocator.free(torch.tensor([mamba_slot], dtype=torch.int64))
        assert req_pool.mamba_allocator.available_size() == avail_before + 1

    def test_mhsp_v2_inject_into_qsa_mamba_and_ple_pools_plus_scrub(self):
        page = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=8)
        v2_bytes = encode_mhsp_page(page, recurrent_quant="int8_g32")
        dec = decode_mhsp_page(v2_bytes)
        h = dec.header

        req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[1],
            conv_dim=h.gdn_c,
            conv_kernel=h.gdn_dconv,
            ssm_n_heads=h.gdn_nv,
            ssm_head_dim=h.gdn_dv,
            ssm_state_size=h.gdn_dk,
            short_conv_layer_ids=[0],
            # SGLang Qwen4ExpConfig.short_conv_state_shape is (C, L) = (hc * hidden, (ple_conv_k - 1) * ple_ngram).
            short_conv_state_shape=(h.hc * h.hidden, (h.ple_conv_k - 1) * h.ple_ngram),
            ngram_context_len=4,
        )
        qsa_pool = QSATokenToKVPool(
            size=32,
            dtype=torch.float32,
            page_size=4,
            head_num=h.n_kv_heads,
            head_dim=h.head_dim,
            full_attention_layer_ids=[0],
            device="cpu",
            mamba_pool=req_pool.mamba_pool,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=h.idx_hd,
            qsa_compress_ratio=4,
            qsa_token_topk=4,
            num_request_slots=5,
        )
        req_idx = req_pool.alloc_rows(1)[0]
        mamba_slot = int(req_pool.mamba_allocator.alloc(1).item())
        kv_slots = torch.arange(4, 12, dtype=torch.int64)  # 2 aligned pages of size 4

        res = inject_mhsp_into_pools(
            dec,
            token_to_kv_pool=qsa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=kv_slots,
            mamba_slot_idx=mamba_slot,
        )
        assert res.page_kind == "mhsp"
        assert res.layers_written == (0,)
        assert res.mamba_slot_idx == mamba_slot

        # Canonical Mindfall/TriPi MHSP wire layout is [NV, DV, DK], matching SGLang MambaPool directly!
        exp_gdn = dec.layers[1].gdn_state.reshape(h.gdn_nv, h.gdn_dv, h.gdn_dk)
        np.testing.assert_allclose(
            req_pool.mamba_pool.mamba_cache.temporal[0, mamba_slot].numpy(),
            exp_gdn,
            atol=1e-6,
        )
        # QSA compressed pooled keys populated at slots [4//4=1, 8//4=2]
        comp_buf = qsa_pool.qsa_compressed_k_buffer_pool[0]
        exp_pooled = dec.layers[0].indexer_pooled_keys.reshape(2, h.idx_hd)
        np.testing.assert_allclose(
            comp_buf[[1, 2], 0, :].to(torch.float32).numpy(), exp_pooled, atol=2e-2
        )
        # QSA pending ring wraparound for n_pos=8 > ring_size=4: trailing positions
        # p in [4, 5, 6, 7] map from ring_arr[p & 63] to ring_base + (p % 4), and
        # qsa_rope_position_buffer holds [p, p, p] for each pending position!
        ring_size = qsa_pool.qsa_ring_size
        assert ring_size == 4
        ring_base = req_idx * ring_size
        ring_wire = dec.layers[0].indexer_ring.reshape(64, h.idx_hd)
        for p in range(4, 8):
            slot_r = ring_base + (p % ring_size)
            np.testing.assert_allclose(
                qsa_pool.qsa_key_state_buffer_pool[0][slot_r, 0, :]
                .to(torch.float32)
                .numpy(),
                ring_wire[p & 63],
                atol=2e-2,
            )
            assert qsa_pool.qsa_rope_position_buffer[slot_r].tolist() == [p, p, p]
        # PLE ShortConvPool transposed from Mindfall wire (L, C) -> SGLang (C, L)!
        exp_ple_cl = dec.ple_conv.reshape(
            (h.ple_conv_k - 1) * h.ple_ngram, h.hc * h.hidden
        ).T
        np.testing.assert_allclose(
            req_pool.short_conv_pool.conv_state[0, mamba_slot].numpy(),
            exp_ple_cl,
            atol=1e-6,
        )
        ngram_ctx = req_pool.ngram_pool.get_context(
            torch.tensor([mamba_slot], dtype=torch.long)
        )
        assert ngram_ctx[0].tolist() == [5, 6, 7, 8]

        # Scrub resets Mamba GDN + PLE ShortConv + PLE NGram (back to EOS=0) + QSA ring & RoPE!
        scrub_injected_hybrid_slot(
            req_to_token_pool=req_pool,
            mamba_slot_idx=mamba_slot,
            token_to_kv_pool=qsa_pool,
            req_pool_idx=req_idx,
        )
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal[:, mamba_slot] == 0)
        assert torch.all(req_pool.short_conv_pool.conv_state[:, mamba_slot] == 0)
        assert req_pool.ngram_pool.get_context(
            torch.tensor([mamba_slot], dtype=torch.long)
        )[0].tolist() == [0, 0, 0, 0]
        assert torch.all(
            qsa_pool.qsa_rope_position_buffer[ring_base : ring_base + ring_size] == 0
        )
        assert torch.all(
            qsa_pool.qsa_key_state_buffer_pool[0][
                ring_base : ring_base + qsa_pool.qsa_ring_size
            ]
            == 0
        )


# ---------------------------------------------------------------------------
# 6. Fail-Closed Security, Allowlist, Manifest, CRC32 & Negative Tests
# ---------------------------------------------------------------------------


class TestFailClosedSecurityAndNegatives:
    def test_disabled_flag_rejects_requests_without_touching_filesystem(
        self, tmp_path: Path
    ):
        p = tmp_path / "valid.mkkv"
        p.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=2,
                layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512),
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            )
        )
        with pytest.raises(MongrelKvSecurityError, match="--enable-mongrel-kv-dir"):
            resolve_request_pages(None, mongrel_kv_page=str(p))
        with pytest.raises(MongrelKvSecurityError, match="--enable-mongrel-kv-dir"):
            resolve_request_pages(None, mongrel_kv_pages=[str(p)])
        # Disabled with no page fields -> None (zero overhead)
        assert resolve_request_pages(None) is None

    def test_path_traversal_symlink_escape_bad_ext_and_toctou_rejected(
        self, tmp_path: Path
    ):
        allowed = tmp_path / "allowed"
        outside = tmp_path / "outside"
        allowed.mkdir()
        outside.mkdir()
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
        )
        outside_page = outside / "secret.mkkv"
        outside_page.write_bytes(blob)
        escape_link = allowed / "link.mkkv"
        escape_link.symlink_to(outside_page)
        bad_ext = allowed / "secret.env"
        bad_ext.write_bytes(blob)
        subdir = allowed / "dir.mkkv"
        subdir.mkdir()

        policy = MongrelKvPolicy(allowed_dir=str(allowed))
        for bad_path in (
            "../outside/secret.mkkv",
            str(outside_page),
            "link.mkkv",
            "secret.env",
            "dir.mkkv",
            "/etc/passwd",
            "page\x00.mkkv",
            "file:///tmp/x.mkkv",
            "~/page.mkkv",
            "",
        ):
            with pytest.raises(MongrelKvSecurityError):
                resolve_request_pages(policy, mongrel_kv_page=bad_path)

        # Valid page loads, then TOCTOU mutation on disk fails closed!
        good_path = allowed / "good.mkkv"
        good_path.write_bytes(blob)
        plan = resolve_request_pages(policy, mongrel_kv_page="good.mkkv")
        assert plan is not None
        # Tamper one byte on disk after ingress verification
        tampered = bytearray(blob)
        tampered[-1] ^= 0x01
        good_path.write_bytes(bytes(tampered))
        with pytest.raises(MongrelKvSecurityError, match="TOCTOU"):
            load_verified_page_payload(policy, plan.pages[0])

    def test_crc32_checksum_system_prompt_sha256_and_base_fingerprint_enforced(
        self, tmp_path: Path
    ):
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
        )
        raw_doc = b"[mem:1] Project Apollo launch date is 2026-07-04.\n"
        sys_sha = compute_sha256_hex(b"You are a grounded assistant.")
        base_fp_sha = compute_sha256_hex(b"bolt-e4b-vo-weights-v2")
        model_fp = compute_sha256_hex(b"bolt-e4b-model")
        tok_fp = compute_sha256_hex(b"bolt-e4b-tok")

        (tmp_path / "p1.lat").write_bytes(blob)
        (tmp_path / "p1.raw").write_bytes(raw_doc)
        manifest = _make_canonical_manifest(
            content_hash=compute_sha256_hex(raw_doc),
            checksum=compute_combined_page_checksum(raw_doc, blob),
            model_fingerprint=model_fp,
            tokenizer_fingerprint=tok_fp,
            system_prompt_sha256=sys_sha,
            layer_set=[5, 11, 17, 23],
            shape=[4, 2, 2],
            dtype="mixed_v2",
            quantization="mixed_v2",
            base_fingerprint={
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": base_fp_sha,
                "is_oscar_rv_folded": False,
            },
        )
        man_path = tmp_path / "p1.manifest.json"
        man_path.write_text(json.dumps(manifest), encoding="utf-8")

        strict_policy = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            expected_model_fingerprint=model_fp,
            expected_tokenizer_fingerprint=tok_fp,
            expected_base_fingerprint=base_fp_sha,
            expected_system_prompt_sha256=sys_sha,
            strict_fingerprints=True,
        )
        plan = resolve_request_pages(
            strict_policy,
            mongrel_kv_page={
                "path": "p1.lat",
                "expected_crc32": compute_crc32(blob),
                "expected_sha256": compute_sha256_hex(blob),
            },
        )
        assert plan is not None
        assert plan.system_prompt_sha256 == sys_sha
        assert plan.base_fingerprint == base_fp_sha

        # Corrupt expected_crc32
        with pytest.raises(MongrelKvSecurityError, match="CRC32"):
            resolve_request_pages(
                strict_policy,
                mongrel_kv_page={
                    "path": "p1.lat",
                    "expected_crc32": compute_crc32(blob) ^ 1,
                },
            )

        # Wrong system_prompt_sha256
        bad_sys_policy = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            expected_system_prompt_sha256=compute_sha256_hex(
                b"different system prompt"
            ),
        )
        with pytest.raises(MongrelKvSecurityError, match="system_prompt_sha256"):
            resolve_request_pages(bad_sys_policy, mongrel_kv_page="p1.lat")

        # Wrong base_fingerprint
        bad_base_policy = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            expected_base_fingerprint=compute_sha256_hex(b"wrong-vo-basis"),
        )
        with pytest.raises(MongrelKvSecurityError, match="base_fingerprint"):
            resolve_request_pages(bad_base_policy, mongrel_kv_page="p1.lat")

        # Corrupt combined checksum in manifest
        corrupt_man = dict(manifest)
        corrupt_man["checksum"] = "00" * 32
        man_path.write_text(json.dumps(corrupt_man), encoding="utf-8")
        with pytest.raises(MongrelKvSecurityError, match="checksum"):
            resolve_request_pages(strict_policy, mongrel_kv_page="p1.lat")

        # enable_thinking=True in manifest fails closed
        think_man = dict(manifest)
        think_man["enable_thinking"] = True
        man_path.write_text(json.dumps(think_man), encoding="utf-8")
        with pytest.raises(MongrelKvSecurityError, match="enable_thinking"):
            resolve_request_pages(strict_policy, mongrel_kv_page="p1.lat")

    def test_corrupt_wire_blobs_nan_inf_and_decompression_bombs_fail_closed(self):
        # MKKV corruptions
        good = bytearray(
            encode_mongrel_kv_v2(
                scope="donor_23_only",
                n_tokens=1,
                layers_kv={
                    23: (
                        np.full((1, 2, 64), 0.25, dtype=np.float32),
                        np.full((1, 2, 64), -0.25, dtype=np.float32),
                    )
                },
                layer_quants={23: "bf16"},
            )
        )
        # Truncations & trailing bytes
        for cut in (0, 3, 19, MONGREL_KV_HEADER_BYTES, len(good) - 1):
            with pytest.raises(MongrelKvCodecError):
                parse_mongrel_kv(bytes(good[:cut]))
        with pytest.raises(MongrelKvCodecError, match="trailing"):
            parse_mongrel_kv(bytes(good) + b"\x00")
        # Bad magic / version / flags / v2 layer_quant_id=0 / reserved
        for off, val in (
            (0, ord("X")),
            (4, 3),
            (18, 1),
            (MONGREL_KV_HEADER_BYTES + 4, 0),
            (MONGREL_KV_HEADER_BYTES + 6, 1),
        ):
            bad = bytearray(good)
            bad[off] = val
            with pytest.raises(MongrelKvCodecError):
                parse_mongrel_kv(bytes(bad))
        # NaN BF16 payload (0x7FC0)
        bad_nan = bytearray(good)
        payload_off = MONGREL_KV_HEADER_BYTES + MONGREL_KV_V2_DESC_BYTES
        bad_nan[payload_off : payload_off + 2] = struct.pack("<H", 0x7FC0)
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            parse_mongrel_kv(bytes(bad_nan))

        # Int8Group32 hybrid adversarial bytes (negative scale, +Inf, NaN, zero+nonzero, -128)
        for bad_bytes in (
            bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 scale
            bytes([0x01, 0x80, 0x01, 0x00]),  # negative subnormal scale
            bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
            bytes([0x00, 0x7E, 0x01, 0x00]),  # NaN scale
            bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale with non-zero q
            bytes([0x00, 0x3C, 0x80, 0x00]),  # non-canonical q == -128
        ):
            with pytest.raises(MongrelKvCodecError):
                decode_hybrid_recurrent_state(bad_bytes, 2, "int8_g32")

        # BF16 encode overflow (f32::MAX) fails closed
        with pytest.raises(MongrelKvCodecError, match="overflow"):
            encode_hybrid_recurrent_state(
                np.array([np.finfo(np.float32).max], dtype=np.float32), "bf16"
            )

        # CHSP kv_type 2 (F32) rejected & crafted 100k layers decompression bomb rejected
        chsp_bytes = bytearray(encode_chsp_page(_make_sample_chsp()))
        # Unknown magic
        chsp_bad_magic = bytearray(chsp_bytes)
        chsp_bad_magic[0:4] = b"XXXX"
        with pytest.raises(MongrelKvCodecError):
            parse_any_mongrel_page(bytes(chsp_bad_magic))
        # Cross-family magic fails closed
        with pytest.raises(MongrelKvCodecError):
            decode_mhsp_page(bytes(chsp_bytes))
        # Crafted 100k mamba layers in 64B payload fails closed before alloc
        h_bomb = CascadeHeader(
            hidden=8,
            n_mamba=100_000,
            n_attn=100_000,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            rope_dim=0,
            ssm_conv_kernel=3,
            ssm_inner_size=6,
            ssm_n_groups=1,
            ssm_state_size=2,
            ssm_n_heads=2,
            ssm_head_dim=2,
            kv_type=CHSP_KV_TYPE_F16,
            last_hidden_valid=1,
            position_contract=b"x",
            layer_pattern=b"M",
        )
        fam = (
            struct.pack(
                "<13IBBHH",
                h_bomb.hidden,
                h_bomb.n_mamba,
                h_bomb.n_attn,
                h_bomb.n_heads,
                h_bomb.n_kv_heads,
                h_bomb.head_dim,
                h_bomb.rope_dim,
                h_bomb.ssm_conv_kernel,
                h_bomb.ssm_inner_size,
                h_bomb.ssm_n_groups,
                h_bomb.ssm_state_size,
                h_bomb.ssm_n_heads,
                h_bomb.ssm_head_dim,
                h_bomb.kv_type,
                1,
                1,
                1,
            )
            + b"xM"
        )
        env = struct.pack(
            "<4sHHIIII32s32s32s32s",
            CHSP_MAGIC,
            1,
            0,
            HYBRID_ENVELOPE_BYTES + len(fam),
            64,
            4,
            16,
            _fp(1),
            _fp(2),
            _fp(0),
            _fp(3),
        )
        with pytest.raises(MongrelKvCodecError):
            decode_chsp_page(env + fam + b"\x00" * 64)

        # CHSP kv_type=2 (F32) fails closed
        with pytest.raises(MongrelKvCodecError, match="F32"):
            dequantize_hybrid_kv_tensor(
                b"\x00" * 64,
                kv_type=CHSP_KV_TYPE_F32_REJECTED,
                n_pos=1,
                n_kv_heads=1,
                head_dim=32,
            )

        # MHSP v2 flags==0 / enable_thinking=1 / bad version fail closed
        mhsp_bytes = bytearray(
            encode_mhsp_page(_make_sample_mhsp(), recurrent_quant="int8_g32")
        )
        for ver, flg in (
            (2, 0x0000),
            (2, 0x0001),
            (2, 0x0003),
            (2, 0x0012),
            (1, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32),
            (3, HYBRID_FLAG_RECURRENT_QUANT_BF16),
        ):
            bad = bytearray(mhsp_bytes)
            struct.pack_into("<HH", bad, 4, ver, flg)
            with pytest.raises(MongrelKvCodecError):
                decode_mhsp_page(bytes(bad))

        # MHSP envelope fingerprint mismatch fails closed
        dec_mhsp = decode_mhsp_page(bytes(mhsp_bytes))
        with pytest.raises(MongrelKvSecurityError, match="model_fingerprint"):
            dec_mhsp.envelope.verify_fingerprints(
                expected_model=_fp(99), expected_tokenizer=_fp(22), strict=True
            )
        with pytest.raises(MongrelKvSecurityError, match="missing"):
            dec_mhsp.envelope.verify_fingerprints(
                expected_model=None, expected_tokenizer=_fp(22), strict=True
            )

    def test_server_args_openai_and_generate_req_zero_overhead_when_disabled(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        ns = parser.parse_args(["--model-path", "dummy"])
        sa = ServerArgs.from_cli_args(ns)
        assert sa.enable_mongrel_kv_dir is None
        assert sa.mongrel_kv_strict_fingerprints is False
        assert MongrelKvPolicy.from_server_args(sa) is None
        assert "--enable-mongrel-kv-dir" not in rust_server_unsupported_args(sa)

        ns_on = parser.parse_args(
            ["--model-path", "dummy", "--enable-mongrel-kv-dir", "/tmp"]
        )
        sa_on = ServerArgs.from_cli_args(ns_on)
        assert sa_on.enable_mongrel_kv_dir == "/tmp"
        assert "--enable-mongrel-kv-dir" in rust_server_unsupported_args(sa_on)

        # Normal GenerateReqInput & OpenAI protocol requests behave identically when disabled
        gri = GenerateReqInput(text="hello world")
        gri.normalize_batch_and_arguments()
        assert gri.mongrel_kv_page is None
        assert gri.mongrel_kv_pages is None

        # Mutually exclusive check on GenerateReqInput
        with pytest.raises(ValueError, match="not both"):
            bad_gri = GenerateReqInput(
                text="hello", mongrel_kv_page="a.mkkv", mongrel_kv_pages=["b.mkkv"]
            )
            bad_gri.normalize_batch_and_arguments()

        chat_req = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            mongrel_kv_page="page.mkkv",
        )
        assert chat_req.mongrel_kv_page == "page.mkkv"
        comp_req = CompletionRequest(
            model="test", prompt="hi", mongrel_kv_pages=["a.mkkv", "b.mkkv"]
        )
        assert comp_req.mongrel_kv_pages == ["a.mkkv", "b.mkkv"]


# ---------------------------------------------------------------------------
# 6. Direct Rust Mindfall Cross-Codec Parity, Multi-Page Composition, and
#    End-to-End SGLang Allocation / ModelRunner / Release Lifecycle Tests
# ---------------------------------------------------------------------------


class TestCrossCodecRustAndEndToEndLifecycle:
    def test_cross_codec_byte_exact_parity_with_mindfall_rust_mhsp_and_chsp(
        self, tmp_path: Path
    ):
        mindfall_dir = os.environ.get("MINDFALL_REPO_DIR")
        if not mindfall_dir:
            pytest.skip("MINDFALL_REPO_DIR not set")
        mindfall_src = Path(mindfall_dir) / "src"
        needed = (
            mindfall_src / "hybrid_state_page.rs",
            mindfall_src / "qwen4_state_page.rs",
            mindfall_src / "cascade_state_page.rs",
        )
        if not all(p.is_file() for p in needed) or shutil.which("rustc") is None:
            pytest.skip("Mindfall Rust sources or rustc not present")

        blobs = tmp_path / "blobs"
        blobs.mkdir()
        mhsp = _make_sample_mhsp()
        (blobs / "mhsp_v1.mhsp").write_bytes(
            encode_mhsp_page(mhsp, recurrent_quant="fp32")
        )
        (blobs / "mhsp_v2_int8.mhsp").write_bytes(
            encode_mhsp_page(mhsp, recurrent_quant="int8_g32")
        )
        (blobs / "mhsp_v2_bf16.mhsp").write_bytes(
            encode_mhsp_page(mhsp, recurrent_quant="bf16")
        )

        chsp = _make_sample_chsp()
        (blobs / "chsp_v1.chsp").write_bytes(
            encode_chsp_page(chsp, recurrent_quant="fp32")
        )
        (blobs / "chsp_v2_int8.chsp").write_bytes(
            encode_chsp_page(chsp, recurrent_quant="int8_g32")
        )
        (blobs / "chsp_v2_bf16.chsp").write_bytes(
            encode_chsp_page(chsp, recurrent_quant="bf16")
        )

        harness_rs = tmp_path / "crosscheck.rs"
        harness_rs.write_text(
            f"""
pub mod error {{
    #[derive(Debug, Clone)]
    pub enum MindfallError {{ Validation(String) }}
    impl std::fmt::Display for MindfallError {{
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {{
            match self {{ Self::Validation(s) => write!(f, "Validation: {{s}}") }}
        }}
    }}
    impl std::error::Error for MindfallError {{}}
    pub type Result<T> = std::result::Result<T, MindfallError>;
}}
pub mod memory_page {{
    pub fn bf16_to_f32(bits: u16) -> f32 {{ f32::from_bits((bits as u32) << 16) }}
    pub fn f32_to_bf16(val: f32) -> u16 {{
        let u = val.to_bits();
        if val.is_nan() {{ return ((u >> 16) as u16) | 0x0040; }}
        let bias = 0x7FFFu32.wrapping_add((u >> 16) & 1);
        (u.wrapping_add(bias) >> 16) as u16
    }}
    pub fn f16_to_f32(h: u16) -> f32 {{
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1F) as u32;
        let frac = (h & 0x03FF) as u32;
        let bits = if exp == 0 {{
            if frac == 0 {{ sign }} else {{
                let (mut e, mut f) = (0u32, frac);
                while (f & 0x0400) == 0 {{ f <<= 1; e += 1; }}
                f &= 0x03FF;
                sign | ((127 - 15 + 1 - e) << 23) | (f << 13)
            }}
        }} else if exp == 0x1F {{
            sign | 0x7F80_0000 | (frac << 13)
        }} else {{
            sign | ((exp + (127 - 15)) << 23) | (frac << 13)
        }};
        f32::from_bits(bits)
    }}
    pub fn f32_to_f16(val: f32) -> u16 {{
        let bits = val.to_bits();
        let sign = ((bits >> 31) as u16) << 15;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0xFF {{ return if frac != 0 {{ sign | 0x7E00 }} else {{ sign | 0x7C00 }}; }}
        let unb = exp - 127 + 15;
        if unb >= 0x1F {{ return sign | 0x7C00; }}
        if unb <= 0 {{
            if unb < -10 {{ return sign; }}
            let mant = frac | 0x0080_0000;
            let shift = (14 - unb) as u32;
            let half = 1u32 << (shift - 1);
            let rem_mask = (1u32 << shift) - 1;
            let mut out = mant >> shift;
            let rem = mant & rem_mask;
            if rem > half || (rem == half && (out & 1) == 1) {{ out += 1; }}
            return sign | (out as u16);
        }}
        let (mut h_exp, mut h_frac) = (unb as u16, (frac >> 13) as u16);
        let rem = frac & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1) {{
            h_frac += 1;
            if h_frac == 0x0400 {{
                h_frac = 0; h_exp += 1;
                if h_exp >= 0x1F {{ return sign | 0x7C00; }}
            }}
        }}
        sign | (h_exp << 10) | h_frac
    }}
}}
#[path = "{mindfall_src / "hybrid_state_page.rs"}"]
pub mod hybrid_state_page;
#[path = "{mindfall_src / "qwen4_state_page.rs"}"]
pub mod qwen4_state_page;
#[path = "{mindfall_src / "cascade_state_page.rs"}"]
pub mod cascade_state_page;

use std::fs;
use std::path::Path;
use crate::hybrid_state_page::HybridRecurrentQuant;
use crate::qwen4_state_page::Qwen4StatePage;
use crate::cascade_state_page::CascadeStatePage;

fn main() {{
    let dir = Path::new("{blobs}");
    for (fname, q) in [
        ("mhsp_v1.mhsp", HybridRecurrentQuant::Fp32),
        ("mhsp_v2_int8.mhsp", HybridRecurrentQuant::Int8Group32),
        ("mhsp_v2_bf16.mhsp", HybridRecurrentQuant::Bf16),
    ] {{
        let raw = fs::read(dir.join(fname)).unwrap();
        let dec = Qwen4StatePage::decode(&raw).unwrap();
        assert_eq!(dec.encode_with_quant(q).unwrap(), raw);
        let f32s = dec.layers[1].gdn.as_ref().unwrap().state.as_ref().unwrap();
        let bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(dir.join(format!("{{fname}}.rs_f32")), &bytes).unwrap();
    }}
    let m1 = Qwen4StatePage::decode(&fs::read(dir.join("mhsp_v1.mhsp")).unwrap()).unwrap();
    fs::write(dir.join("rs_mhsp_v2_int8.mhsp"), m1.encode_with_quant(HybridRecurrentQuant::Int8Group32).unwrap()).unwrap();
    fs::write(dir.join("rs_mhsp_v2_bf16.mhsp"), m1.encode_with_quant(HybridRecurrentQuant::Bf16).unwrap()).unwrap();

    for (fname, q) in [
        ("chsp_v1.chsp", HybridRecurrentQuant::Fp32),
        ("chsp_v2_int8.chsp", HybridRecurrentQuant::Int8Group32),
        ("chsp_v2_bf16.chsp", HybridRecurrentQuant::Bf16),
    ] {{
        let raw = fs::read(dir.join(fname)).unwrap();
        let dec = CascadeStatePage::decode(&raw).unwrap();
        assert_eq!(dec.encode_with_quant(q).unwrap(), raw);
        let bytes: Vec<u8> = dec.mamba_layers[0].ssm_state.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(dir.join(format!("{{fname}}.rs_f32")), &bytes).unwrap();
    }}
    let c1 = CascadeStatePage::decode(&fs::read(dir.join("chsp_v1.chsp")).unwrap()).unwrap();
    fs::write(dir.join("rs_chsp_v2_int8.chsp"), c1.encode_with_quant(HybridRecurrentQuant::Int8Group32).unwrap()).unwrap();
    fs::write(dir.join("rs_chsp_v2_bf16.chsp"), c1.encode_with_quant(HybridRecurrentQuant::Bf16).unwrap()).unwrap();
}}
"""
        )
        exe = tmp_path / "crosscheck_bin"
        subprocess.run(
            ["rustc", "--edition", "2021", str(harness_rs), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)

        # Rust-originated v2 bytes must match Python-originated v2 bytes byte-for-byte!
        for py_n, rs_n in (
            ("mhsp_v2_int8.mhsp", "rs_mhsp_v2_int8.mhsp"),
            ("mhsp_v2_bf16.mhsp", "rs_mhsp_v2_bf16.mhsp"),
            ("chsp_v2_int8.chsp", "rs_chsp_v2_int8.chsp"),
            ("chsp_v2_bf16.chsp", "rs_chsp_v2_bf16.chsp"),
        ):
            assert (blobs / py_n).read_bytes() == (blobs / rs_n).read_bytes()

        # Restored FP32 arrays must match bit-for-bit!
        for fname in ("mhsp_v1.mhsp", "mhsp_v2_int8.mhsp", "mhsp_v2_bf16.mhsp"):
            dec = decode_mhsp_page((blobs / fname).read_bytes())
            rs_f32 = np.frombuffer(
                (blobs / f"{fname}.rs_f32").read_bytes(), dtype="<f4"
            )
            np.testing.assert_array_equal(dec.layers[1].gdn_state, rs_f32)
        for fname in ("chsp_v1.chsp", "chsp_v2_int8.chsp", "chsp_v2_bf16.chsp"):
            dec = decode_chsp_page((blobs / fname).read_bytes())
            rs_f32 = np.frombuffer(
                (blobs / f"{fname}.rs_f32").read_bytes(), dtype="<f4"
            )
            np.testing.assert_array_equal(dec.mamba_layers[0].ssm_state, rs_f32)

    def test_multi_page_composition_rope_rebase_and_conflict_rejection(
        self, tmp_path: Path
    ):
        kv1 = _make_bolt_fa4_layers(n_tokens=4, head_dim=512, seed=41)
        kv2 = _make_bolt_fa4_layers(n_tokens=3, head_dim=512, seed=42)
        p1 = tmp_path / "p1.mkkv"
        p2 = tmp_path / "p2.mkkv"
        p1.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=4,
                layers_kv=kv1,
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        p2.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=3,
                layers_kv=kv2,
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        sys_a = "a" * 64
        sys_b = "b" * 64
        # Write canonical sidecar manifests binding p1 and p2 to sys_a (and a third page p3 to sys_b).
        (tmp_path / "p1.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=sys_a,
                    layer_set=[5, 11, 17, 23],
                    shape=[4, 4, 2],
                    dtype="mixed_v2",
                    quantization="mixed_v2",
                )
            )
        )
        (tmp_path / "p2.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=sys_a,
                    layer_set=[5, 11, 17, 23],
                    shape=[4, 3, 2],
                    dtype="mixed_v2",
                    quantization="mixed_v2",
                )
            )
        )
        p3 = tmp_path / "p3_other_sys.mkkv"
        p3.write_bytes(p2.read_bytes())
        (tmp_path / "p3_other_sys.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=sys_b,
                    layer_set=[5, 11, 17, 23],
                    shape=[4, 3, 2],
                    dtype="mixed_v2",
                    quantization="mixed_v2",
                )
            )
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))

        # Unknown spec key (e.g. typo on security field) must fail closed!
        with pytest.raises(MongrelKvSecurityError, match="unknown mongrel_kv_page key"):
            resolve_request_pages(
                policy, mongrel_kv_page={"path": "p1.mkkv", "expect_crc32": 123}
            )

        # Valid sequential multi-page plan: page 1 @ [0, 4), page 2 @ [4, 7)
        plan = resolve_request_pages(
            policy,
            mongrel_kv_pages=[
                {
                    "path": "p1.mkkv",
                    "pos_offset": 0,
                    "system_prompt_sha256": sys_a,
                    "tenant_id": "t1",
                },
                {
                    "path": "p2.mkkv",
                    "pos_offset": 4,
                    "system_prompt_sha256": sys_a,
                    "tenant_id": "t1",
                },
            ],
        )
        assert plan is not None
        assert plan.total_injected_tokens == 7
        assert len(plan.pages) == 2

        global_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in global_layers]
        swa_pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=512,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            buf.fill_(9.25)

        slots = torch.arange(10, 17, dtype=torch.int64)
        rope_params = {
            lid: RoPELayerParams(
                rope_dim=128,
                rope_base=1_000_000.0,
                proportional=True,
                is_neox_style=True,
            )
            for lid in global_layers
        }
        # Reserved CUDA-graph padding row 0 must fail closed!
        with pytest.raises(MongrelKvInjectionError, match="req_pool_idx"):
            apply_mongrel_kv_plan(
                plan,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=0,
                slot_indices=slots,
                policy=policy,
                rope_params_by_layer=rope_params,
            )
        req_idx = req_pool.alloc_rows(1)[0]
        results = apply_mongrel_kv_plan(
            plan,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=slots,
            policy=policy,
            rope_params_by_layer=rope_params,
        )
        assert len(results) == 2
        assert results[0].pos_offset == 0
        assert results[1].pos_offset == 4
        assert results[0].layers_written == (5, 11, 17, 23)
        assert results[1].layers_written == (5, 11, 17, 23)

        # Verify page 1 unmodified at slots 10..14 and page 2 RoPE-rebased at slots 14..17!
        parsed1 = parse_mongrel_kv(p1.read_bytes())
        parsed2 = parse_mongrel_kv(p2.read_bytes())
        for gi, lid in enumerate(global_layers):
            k1_exp, v1_exp = dequantize_mkkv_layer(parsed1.layers[gi], 4, 2)
            k2_raw, v2_exp = dequantize_mkkv_layer(parsed2.layers[gi], 3, 2)
            k2_exp = rebase_rope_keys_f32(k2_raw, delta_pos=4, params=rope_params[lid])
            np.testing.assert_allclose(
                swa_pool.full_kv_pool.k_buffer[gi][10:14].numpy(), k1_exp, atol=1e-6
            )
            np.testing.assert_allclose(
                swa_pool.full_kv_pool.v_buffer[gi][10:14].numpy(), v1_exp, atol=1e-6
            )
            np.testing.assert_allclose(
                swa_pool.full_kv_pool.k_buffer[gi][14:17].numpy(), k2_exp, atol=1e-6
            )
            np.testing.assert_allclose(
                swa_pool.full_kv_pool.v_buffer[gi][14:17].numpy(), v2_exp, atol=1e-6
            )
        # SWA layers MUST remain completely untouched!
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            assert torch.all(buf == 9.25)

        # Negative multi-page conflicts fail closed:
        # 1. Overlapping pos_offset
        with pytest.raises(MongrelKvInjectionError, match="overlapping"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0},
                    {"path": "p2.mkkv", "pos_offset": 2},
                ],
            )
        # 2. Gap in pos_offset (or non-zero initial pos_offset)
        with pytest.raises(MongrelKvInjectionError, match="contiguous"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0},
                    {"path": "p2.mkkv", "pos_offset": 6},
                ],
            )
        with pytest.raises(MongrelKvInjectionError, match="contiguous"):
            resolve_request_pages(
                policy,
                mongrel_kv_page={"path": "p1.mkkv", "pos_offset": 3},
            )
        # 3. Conflicting system_prompt_sha256 across pages (both manifest-level and request-level)
        with pytest.raises(MongrelKvSecurityError, match="system_prompt_sha256"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0},
                    {"path": "p3_other_sys.mkkv", "pos_offset": 4},
                ],
            )
        with pytest.raises(MongrelKvSecurityError, match="system_prompt_sha256"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0, "system_prompt_sha256": sys_a},
                    {"path": "p2.mkkv", "pos_offset": 4, "system_prompt_sha256": sys_b},
                ],
            )
        # 4. Conflicting tenant_id across pages
        with pytest.raises(MongrelKvSecurityError, match="tenant_id"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0, "tenant_id": "t1"},
                    {"path": "p2.mkkv", "pos_offset": 4, "tenant_id": "t2"},
                ],
            )
        # 5. Non-zero pos_offset on page containing local SWA layers (fa_plus_22) fails closed
        p_local = tmp_path / "local.mkkv"
        kv_local = {
            **kv2,
            22: (
                np.ones((3, 2, 256), dtype=np.float32),
                np.ones((3, 2, 256), dtype=np.float32),
            ),
        }
        p_local.write_bytes(
            encode_mongrel_kv_v1(
                scope="fa_plus_22", quant="bf16", n_tokens=3, layers_kv=kv_local
            )
        )
        with pytest.raises(MongrelKvInjectionError, match="local SWA"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0},
                    {"path": "local.mkkv", "pos_offset": 4},
                ],
            )
        # 6. Non-zero pos_offset on hybrid page & mixing hybrid CHSP + MKKV both fail closed
        p_chsp = tmp_path / "mix.chsp"
        p_chsp.write_bytes(encode_chsp_page(_make_sample_chsp()))
        with pytest.raises(MongrelKvInjectionError, match="pos_offset == 0"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "p1.mkkv", "pos_offset": 0},
                    {"path": "mix.chsp", "pos_offset": 4},
                ],
            )
        with pytest.raises(MongrelKvInjectionError, match="cannot be combined"):
            resolve_request_pages(
                policy,
                mongrel_kv_pages=[
                    {"path": "mix.chsp", "pos_offset": 0},
                    {"path": "p1.mkkv", "pos_offset": 4},
                ],
            )

    @pytest.mark.parametrize("page_size", [1, 4])
    def test_end_to_end_alloc_for_extend_model_runner_and_release_kv_cache(
        self, tmp_path: Path, page_size: int, published_test_runtime
    ):
        global_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in global_layers]
        kv_data = _make_bolt_fa4_layers(n_tokens=5, head_dim=512, seed=77)
        page_path = tmp_path / "e2e.mkkv"
        page_path.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=5,
                layers_kv=kv_data,
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan = resolve_request_pages(policy, mongrel_kv_page="e2e.mkkv")
        assert plan is not None

        swa_pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=page_size,
            dtype=torch.float32,
            head_num=2,
            head_dim=512,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        allocator = SWATokenToKVPoolAllocator(
            size=64,
            size_swa=64,
            page_size=page_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=swa_pool,
            need_sort=False,
        )
        if page_size > 1:
            # CPU tensor test path: disable Triton CUDA kernel on the paged sub-allocators.
            allocator.full_attn_allocator.use_triton_kernels = False
            allocator.swa_attn_allocator.use_triton_kernels = False
        tree_cache = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
                disable=False,
            )
        )
        init_free_full = allocator.full_available_size()
        init_free_swa = allocator.swa_available_size()

        # Verify list[int] origin_input_ids works cleanly alongside array("q")
        req = Req(
            rid="e2e-req",
            origin_input_text="suffix",
            origin_input_ids=[201, 202, 203],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan,
        )
        assert list(req.origin_input_ids) == [0, 0, 0, 0, 0, 201, 202, 203]
        req.init_next_round_input(tree_cache)
        assert req.prefix_len == 5
        assert req.kv.cache_protected_len == 0
        assert req.get_extend_ids().tolist() == [201, 202, 203]
        req.extend_end = len(req.origin_input_ids)

        # Allocate req pool slot + prefix + extend KV via real alloc_for_extend!
        batch_stub = SimpleNamespace(
            reqs=[req],
            tree_cache=tree_cache,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            device="cpu",
            prefix_lens=[5],
            extend_lens=[3],
            seq_lens=torch.tensor([8], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int64),
            extend_num_tokens=3,
            hisparse_coordinator=None,
            maybe_evict_swa=lambda: None,
            is_dllm=lambda: False,
        )
        out_cache_loc, _, req_pool_indices_cpu = alloc_for_extend(batch_stub)
        req_idx = int(req_pool_indices_cpu[0].item())
        assert out_cache_loc.numel() == 3
        assert req.mongrel_kv_prefix_slots is not None
        assert req.mongrel_kv_prefix_slots.numel() == 5
        row_slots = req_pool.req_to_token[req_idx, :8]
        assert torch.equal(row_slots[:5], req.mongrel_kv_prefix_slots)
        assert torch.equal(row_slots[5:8], out_cache_loc)

        # Run real ModelRunner._apply_mongrel_kv_injections via a minimal runner stub
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            buf.fill_(-4.5)
        pending = MongrelKvPendingInjection(
            req_pool_idx=req_idx,
            slot_indices=req.mongrel_kv_prefix_slots,
            mamba_slot_idx=None,
            plan=plan,
        )
        fwd_stub = SimpleNamespace(mongrel_kv_injections=(pending,))
        runner_stub = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=req_pool,
            token_to_kv_pool=swa_pool,
            runner_ids=None,
            device="cpu",
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(runner_stub, fwd_stub)
        assert fwd_stub.mongrel_kv_injections == ()

        parsed = parse_mongrel_kv(page_path.read_bytes())
        for gi in range(len(global_layers)):
            k_exp, v_exp = dequantize_mkkv_layer(parsed.layers[gi], 5, 2)
            got_k = swa_pool.full_kv_pool.k_buffer[gi][row_slots[:5]].numpy()
            got_v = swa_pool.full_kv_pool.v_buffer[gi][row_slots[:5]].numpy()
            np.testing.assert_allclose(got_k, k_exp, atol=1e-6)
            np.testing.assert_allclose(got_v, v_exp, atol=1e-6)
        # Mapped SWA peer slots for this request's unpopulated injected prefix MUST be
        # zero-scrubbed (zero cross-tenant leakage from recycled -4.5 data), while EVERY
        # other SWA slot in the pool stays strictly untouched at -4.5!
        mapped_swa = set(
            swa_pool.translate_loc_from_full_to_swa(row_slots[:5]).tolist()
        )
        mapped_swa.discard(0)
        assert len(mapped_swa) == 5
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            for s in range(int(buf.shape[0])):
                if s in mapped_swa:
                    assert torch.all(buf[s] == 0.0)
                else:
                    assert torch.all(buf[s] == -4.5)

        # Release KV cache with checkpoint=True -> MUST skip RadixCache insert AND free ALL slots!
        req.kv.kv_allocated_len = 8
        req.kv.kv_committed_len = 8
        req.prefix_len = 8
        release_kv_cache(req, tree_cache, checkpoint=True)
        assert tree_cache.total_size() == 0
        assert allocator.full_available_size() == init_free_full
        assert allocator.swa_available_size() == init_free_swa
        assert req_pool.available_size() == 4

    def test_fifo_non_regular_file_non_finite_scales_rope_extract_and_ipc_msgpack(
        self, tmp_path: Path
    ):
        # 1. POSIX FIFO inside allowed_dir must fail closed WITHOUT opening/blocking!
        fifo_path = tmp_path / "named_pipe.mkkv"
        os.mkfifo(fifo_path)
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        with pytest.raises(MongrelKvSecurityError, match="regular file"):
            resolve_request_pages(policy, mongrel_kv_page="named_pipe.mkkv")

        # 2. Non-finite FP16 scale in MKKV int4_g32 / int8_g32 & hybrid Q8_0 / F16 fails closed
        kv = _make_bolt_fa4_layers(n_tokens=1, head_dim=512, seed=5)
        blob_q4 = bytearray(
            encode_mongrel_kv_v1(
                scope="donor_23_only",
                quant="int4_g32",
                n_tokens=1,
                layers_kv={23: kv[23]},
            )
        )
        # Last 2 bytes are the last V FP16 scale -> poison with +Inf (0x7C00)
        blob_q4[-2:] = struct.pack("<H", 0x7C00)
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            parse_mongrel_kv(bytes(blob_q4))

        # Hybrid Q8_0 with NaN scale (0x7E00) fails closed
        bad_q8 = struct.pack("<H", 0x7E00) + bytes(32)
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            dequantize_hybrid_kv_tensor(
                bad_q8, kv_type=CHSP_KV_TYPE_Q8_0, n_pos=1, n_kv_heads=1, head_dim=32
            )
        # Hybrid F16 with -Inf (0xFC00) fails closed
        bad_f16 = struct.pack("<H", 0xFC00) + bytes(62)
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            dequantize_hybrid_kv_tensor(
                bad_f16, kv_type=CHSP_KV_TYPE_F16, n_pos=1, n_kv_heads=1, head_dim=32
            )

        # 3. extract_rope_params_from_model on real Gemma4RotaryEmbedding + NoPE layers
        class _Attn(torch.nn.Module):
            def __init__(self, rotary):
                super().__init__()
                if rotary is not None:
                    self.rotary_emb = rotary

        class _Layer(torch.nn.Module):
            def __init__(self, rotary):
                super().__init__()
                self.self_attn = _Attn(rotary)

        class _Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [
                        _Layer(None),
                        _Layer(
                            Gemma4RotaryEmbedding(
                                head_size=512,
                                rotary_dim=128,
                                max_position_embeddings=256,
                                base=1_000_000.0,
                                is_neox_style=True,
                                dtype=torch.float32,
                            )
                        ),
                    ]
                )

        class _Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _Inner()

        extracted = extract_rope_params_from_model(_Outer())
        assert extracted[0].rope_dim == 0
        assert extracted[1].proportional is True
        assert extracted[1].rope_dim == 128
        assert extracted[1].rope_base == 1_000_000.0

        # 4. TokenizedGenerateReqInput + MongrelKvRequestPlan msgspec IPC roundtrip
        p_ok = tmp_path / "ipc.mkkv"
        p_ok.write_bytes(
            encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=2,
                layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=9),
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                strict_bolt_geometry=True,
            )
        )
        plan = resolve_request_pages(policy, mongrel_kv_page="ipc.mkkv")
        assert plan is not None
        enc = msgspec.msgpack.encode(plan)
        dec_plan = msgspec.msgpack.decode(enc, type=type(plan))
        assert dec_plan == plan
        tok_req = TokenizedGenerateReqInput(
            rid="ipc-1",
            input_text="hi",
            input_ids=array("q", [1, 2]),
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            input_embeds=None,
            mongrel_kv_plan=plan,
        )
        assert tok_req.mongrel_kv_plan == plan

    def test_hybrid_release_kv_cache_scrubs_mamba_slot_and_frees_all_slots(
        self, tmp_path: Path, published_test_runtime
    ):
        page = _make_sample_chsp(kv_type=CHSP_KV_TYPE_F16, head_dim=64, n_pos=4)
        p_chsp = tmp_path / "cascade.chsp"
        p_chsp.write_bytes(encode_chsp_page(page, recurrent_quant="int8_g32"))
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan = resolve_request_pages(policy, mongrel_kv_page="cascade.chsp")
        assert plan is not None and plan.has_hybrid_state

        req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[0, 1],
            conv_dim=page.header.conv_dim,
            conv_kernel=page.header.ssm_conv_kernel,
            ssm_n_heads=page.header.ssm_n_heads,
            ssm_head_dim=page.header.ssm_head_dim,
            ssm_state_size=page.header.ssm_state_size,
        )
        kv_pool = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=page.header.n_kv_heads,
            head_dim=page.header.head_dim,
            full_attention_layer_ids=[2],
            mamba_pool=req_pool.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=32,
            dtype=torch.float32,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        tree_cache = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                disable=False,
            )
        )
        init_free_kv = allocator.available_size()

        req = Req(
            rid="hybrid-release-1",
            origin_input_text="go",
            origin_input_ids=[77],
            sampling_params=SamplingParams(max_new_tokens=2),
            mongrel_kv_plan=plan,
        )
        req.init_next_round_input(tree_cache)
        req_idx = req_pool.alloc_rows(1)[0]
        mamba_slot_t = req_pool.mamba_allocator.alloc(1)[0]
        mamba_slot = int(mamba_slot_t.item())
        req.kv.req_pool_idx = req_idx
        req.kv.mamba_pool_idx = mamba_slot_t
        req_pool.req_index_to_mamba_index_mapping[req_idx] = mamba_slot
        slots = allocator.alloc(5)
        req_pool.req_to_token[req_idx, :5] = slots
        req.kv.kv_allocated_len = 5
        req.kv.kv_committed_len = 5
        req.prefix_len = 5

        apply_mongrel_kv_plan(
            plan,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=slots[:4],
            mamba_slot_idx=mamba_slot,
            policy=policy,
        )
        assert (
            float(req_pool.mamba_pool.mamba_cache.temporal[:, mamba_slot].abs().sum())
            > 0.0
        )

        # release_kv_cache MUST scrub the Mamba slot AND free all 5 KV slots + req row!
        release_kv_cache(req, tree_cache, checkpoint=True)
        assert (
            float(req_pool.mamba_pool.mamba_cache.temporal[:, mamba_slot].abs().sum())
            == 0.0
        )
        for conv_buf in req_pool.mamba_pool.mamba_cache.conv:
            assert float(conv_buf[:, mamba_slot].abs().sum()) == 0.0
        assert allocator.available_size() == init_free_kv
        assert tree_cache.total_size() == 0

    def test_embedded_mindfall_rust_golden_vectors(self):
        """Self-contained byte-exact golden digests certified against Mindfall's Rust codecs."""

        def _det(shape: tuple[int, ...], salt: int) -> np.ndarray:
            n = int(np.prod(shape))
            idx = np.arange(n, dtype=np.int64)
            return (
                (((idx * 7 + salt * 13) % 23) - 11).astype(np.float32)
                * np.float32(0.0625)
            ).reshape(shape)

        expected = {
            "mkkv_v1_bf16": (
                32876,
                "87864947a72c4a02c8f2b9ce106a392525b1b8ce1cec055c815b4bb15fd38a61",
            ),
            "mkkv_v1_int8_g32": (
                17516,
                "4b361ea6c8cad0864ab6bceca570b66eb4b198e4641055d98f0bfce45ff0cd50",
            ),
            "mkkv_v1_int4_g32": (
                9324,
                "0d0feace5c5cc0f1c8f72eea3a8e3b03e103910525da32368862052794bb8337",
            ),
            "mkkv_v2_l23q8_restq4": (
                11380,
                "79204b8925fa9ba8f2c61ffef195b50cc643788ae8c6bb144d853b253f49cb09",
            ),
            "mhsp_fp32": (
                2260,
                "b4ec85b520c18e546670eedd85b595fc1277ef08adf1f4a8a4bc3602994b1975",
            ),
            "mhsp_int8_g32": (
                2166,
                "a67e2f8446866abbb209dc8d58ffc3c9e330b9c55499b6a0dc46c82f13d0422b",
            ),
            "mhsp_bf16": (
                2196,
                "41d6c91492067488cdae6828e25eb622a20a2c62df800495046f0b8d0391a816",
            ),
            "chsp_fp32": (
                831,
                "f95bd88dd529d80e792807bbd60b0f3cd06b7701ad17fc5dd0a97ddb9df46339",
            ),
            "chsp_int8_g32": (
                737,
                "2677a9224b856ea35cb6b6d552acd98b04146033fb67f729478b08406a67ac74",
            ),
            "chsp_bf16": (
                767,
                "9679d30e782fb8b9c84a27a094e94d54c4aa3d2ff86458898c8d5591cd8251aa",
            ),
        }

        layers_kv = {
            lid: (_det((2, 2, 512), lid), _det((2, 2, 512), lid + 100))
            for lid in (5, 11, 17, 23)
        }
        for q in ("bf16", "int8_g32", "int4_g32"):
            blob = encode_mongrel_kv_v1(
                scope="fa_5_11_17_23",
                quant=q,
                n_tokens=2,
                layers_kv=layers_kv,
                strict_bolt_geometry=True,
            )
            assert (len(blob), compute_sha256_hex(blob)) == expected[f"mkkv_v1_{q}"]
        blob_v2 = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=layers_kv,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        assert (len(blob_v2), compute_sha256_hex(blob_v2)) == expected[
            "mkkv_v2_l23q8_restq4"
        ]

        h_c = CascadeHeader(
            hidden=8,
            n_mamba=1,
            n_attn=1,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=8,
            ssm_n_groups=1,
            ssm_state_size=4,
            ssm_n_heads=2,
            ssm_head_dim=4,
            kv_type=CHSP_KV_TYPE_F16,
            last_hidden_valid=1,
            position_contract=b"engine_nope",
            layer_pattern=b"MA",
        )
        chsp_page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                family="cascade",
                version=1,
                flags=0,
                recurrent_quant="fp32",
                header_bytes=HYBRID_ENVELOPE_BYTES + h_c.encoded_len,
                payload_bytes=0,
                n_pos=2,
                tmax=32,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=_fp(4),
            ),
            header=h_c,
            mamba_layers=(
                CascadeMambaLayer(
                    conv_state=_det((h_c.conv_elements,), 1),
                    ssm_state=_det((h_c.ssm_elements,), 2),
                ),
            ),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=_det((2, 1, 32), 3).astype("<f2").tobytes(),
                    v_bytes=_det((2, 1, 32), 4).astype("<f2").tobytes(),
                ),
            ),
            last_hidden=_det((8,), 5),
            sha256="",
            crc32=0,
        )
        h_m = Qwen4Header(
            hidden=4,
            n_layers=2,
            n_qsa=1,
            n_gdn=1,
            n_kv_heads=1,
            head_dim=32,
            idx_hd=4,
            idx_kpool=2,
            ple_index=0,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=4,
            gdn_dv=4,
            gdn_dconv=3,
            ple_conv_k=2,
            ple_ngram=2,
            vocab=64,
            kv_type=MHSP_KV_TYPE_F16,
            has_mtp=0,
            enable_thinking=0,
            reserved=0,
        )
        mhsp_tok_hist = np.array([1, 2, 3, 4], dtype=np.int32)
        mhsp_page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                family="qwen4",
                version=1,
                flags=0,
                recurrent_quant="fp32",
                header_bytes=HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES,
                payload_bytes=0,
                n_pos=4,
                tmax=32,
                model_fingerprint=_fp(11),
                tokenizer_fingerprint=_fp(22),
                adapter_fingerprint=_fp(33),
                prefix_token_sha256=hashlib.sha256(
                    mhsp_tok_hist.astype("<i4").tobytes()
                ).digest(),
            ),
            header=h_m,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=2,
                        n_pool=2,
                        reserved=0,
                    ),
                    k_bytes=_det((4, 1, 32), 10).astype("<f2").tobytes(),
                    v_bytes=_det((4, 1, 32), 11).astype("<f2").tobytes(),
                    indexer_ring=_det((h_m.indexer_ring_elements,), 12),
                    indexer_pooled_keys=_det((2 * 4,), 13),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=4,
                        reserved=0,
                    ),
                    gdn_conv_state=_det((h_m.gdn_conv_elements,), 14),
                    gdn_state=_det((h_m.gdn_state_elements,), 15),
                ),
            ),
            ple_conv=_det((h_m.ple_conv_elements,), 16),
            tok_hist=np.array([1, 2, 3, 4], dtype=np.int32),
            last_h_nextn=_det((h_m.nextn_elements,), 17),
            sha256="",
            crc32=0,
        )
        for q in ("fp32", "int8_g32", "bf16"):
            bm = encode_mhsp_page(mhsp_page, recurrent_quant=q)
            bc = encode_chsp_page(chsp_page, recurrent_quant=q)
            assert (len(bm), compute_sha256_hex(bm)) == expected[f"mhsp_{q}"]
            assert (len(bc), compute_sha256_hex(bc)) == expected[f"chsp_{q}"]

    def test_chat_system_prompt_sha256_auto_base_fp_manifest_crosscheck_and_mhsp_fail_closed(
        self, tmp_path: Path
    ):
        pages_dir = tmp_path / "pages"
        model_dir = tmp_path / "model"
        pages_dir.mkdir()
        model_dir.mkdir()

        # 1. Auto-enforced model_path/mindfall_base_fingerprint.json via MongrelKvPolicy.from_server_args
        base_fp_good = "1" * 64
        base_fp_bad = "2" * 64
        (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
            json.dumps(
                {
                    "schema": "mindfall.base_vo_fingerprint.v1",
                    "vo_basis_sha256": base_fp_good,
                    "is_oscar_rv_folded": False,
                }
            )
        )
        sa = ServerArgs(model_path=str(model_dir), enable_mongrel_kv_dir=str(pages_dir))
        policy = MongrelKvPolicy.from_server_args(sa)
        assert policy is not None
        assert policy.expected_base_fingerprint == base_fp_good
        assert policy.expected_is_oscar_rv_folded is False

        sys_prompt = "You are a precise assistant."
        sys_sha = compute_chat_system_prompt_sha256(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "hi"},
            ]
        )
        # Structured OpenAI text-part system content produces the exact same digest
        assert sys_sha == compute_chat_system_prompt_sha256(
            [{"role": "system", "content": [{"type": "text", "text": sys_prompt}]}]
        )
        # Non-text content inside system role fails closed!
        with pytest.raises(MongrelKvSecurityError, match="non-text"):
            compute_chat_system_prompt_sha256(
                [
                    {
                        "role": "system",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ]
            )

        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=55),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        p = pages_dir / "chat.mkkv"
        p.write_bytes(blob)
        manifest_path = pages_dir / "chat.manifest.json"
        base_manifest = _make_canonical_manifest(
            system_prompt_sha256=sys_sha,
            base_fingerprint={
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": base_fp_good,
                "is_oscar_rv_folded": False,
            },
            quantization="mixed_v2",
            dtype="mixed_v2",
            shape=[4, 2, 2],
            layer_set=[5, 11, 17, 23],
        )
        manifest_path.write_text(json.dumps(base_manifest))

        # Matching chat system prompt + matching model base fingerprint passes
        plan = resolve_request_pages(
            policy,
            mongrel_kv_page="chat.mkkv",
            observed_system_prompt_sha256=sys_sha,
        )
        assert plan is not None

        # Omitting system message in chat -> sha256("") != sys_sha -> FAILS CLOSED!
        empty_sys_sha = compute_chat_system_prompt_sha256(
            [{"role": "user", "content": "hi"}]
        )
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                policy,
                mongrel_kv_page="chat.mkkv",
                observed_system_prompt_sha256=empty_sys_sha,
            )

        # Conflicting chat system prompt even when request specifies expected_system_prompt_sha256 -> FAILS CLOSED!
        other_sys_sha = compute_chat_system_prompt_sha256(
            [{"role": "system", "content": "Different prompt"}]
        )
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                policy,
                mongrel_kv_page={
                    "path": "chat.mkkv",
                    "expected_system_prompt_sha256": sys_sha,
                },
                observed_system_prompt_sha256=other_sys_sha,
            )

        # 2. Manifest cross-validation failures (enable_thinking non-false, wrong quant/shape/base_fp/fold)
        for mutate in (
            {"enable_thinking": 1},
            {"enable_thinking": "true"},
            {"quantization": "bf16"},
            {"shape": [4, 99, 2]},
            {
                "base_fingerprint": {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": base_fp_bad,
                    "is_oscar_rv_folded": False,
                }
            },
            {
                "base_fingerprint": {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": base_fp_good,
                    "is_oscar_rv_folded": True,
                }
            },
        ):
            bad_m = dict(base_manifest, **mutate)
            manifest_path.write_text(json.dumps(bad_m))
            with pytest.raises(MongrelKvSecurityError):
                resolve_request_pages(
                    policy,
                    mongrel_kv_page="chat.mkkv",
                    observed_system_prompt_sha256=sys_sha,
                )

        # Sidecar .raw content_hash mismatch fails closed even without "checksum"
        manifest_path.write_text(json.dumps(dict(base_manifest, content_hash="f" * 64)))
        (pages_dir / "chat.raw").write_bytes(b"some raw payload")
        with pytest.raises(MongrelKvSecurityError, match="content_hash"):
            resolve_request_pages(
                policy,
                mongrel_kv_page="chat.mkkv",
                observed_system_prompt_sha256=sys_sha,
            )
        (pages_dir / "chat.raw").unlink()

        # Broken symlink sidecar manifest fails closed (no os.path.exists bypass!)
        manifest_path.unlink()
        manifest_path.symlink_to("/nonexistent/outside.json")
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(policy, mongrel_kv_page="chat.mkkv")

        # 3. Hybrid manifest envelope cross-validation failure (family / n_pos mismatch)
        chsp_blob = encode_chsp_page(_make_sample_chsp(), recurrent_quant="int8_g32")
        cp = pages_dir / "h.chsp"
        cp.write_bytes(chsp_blob)
        cm = pages_dir / "h.manifest.json"
        cm.write_text(
            json.dumps(
                _make_canonical_manifest(
                    representation_kind="cascade_hybrid_state",
                    base_fingerprint={
                        "schema": "mindfall.base_vo_fingerprint.v2",
                        "vo_basis_sha256": base_fp_good,
                        "is_oscar_rv_folded": False,
                    },
                    family="qwen4",  # wrong family!
                )
            )
        )
        with pytest.raises(MongrelKvSecurityError, match="family"):
            resolve_request_pages(policy, mongrel_kv_page="h.chsp")

        # 4. MHSP fail-closed atomicity: missing indexer state / mismatched ple_index
        # must reject WITHOUT mutating MambaPool!
        mhsp_page = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=8)
        h = mhsp_page.header
        req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[1],
            conv_dim=h.gdn_c,
            conv_kernel=h.gdn_dconv,
            ssm_n_heads=h.gdn_nv,
            ssm_head_dim=h.gdn_dv,
            ssm_state_size=h.gdn_dk,
            short_conv_layer_ids=[99],  # intentionally wrong ple_index (page has 0)
            short_conv_state_shape=(h.hc * h.hidden, (h.ple_conv_k - 1) * h.ple_ngram),
            ngram_context_len=4,
        )
        qsa_pool = QSATokenToKVPool(
            size=32,
            dtype=torch.float32,
            page_size=4,
            head_num=h.n_kv_heads,
            head_dim=h.head_dim,
            full_attention_layer_ids=[0],
            mamba_pool=req_pool.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
            qsa_index_head_dim=h.idx_hd,
            qsa_index_kv_heads=1,
            qsa_compress_ratio=h.idx_kpool,
            qsa_token_topk=4,
            num_request_slots=5,
        )
        req_idx = req_pool.alloc_rows(1)[0]
        mamba_slot = int(req_pool.mamba_allocator.alloc(1).item())
        req_pool.mamba_pool.mamba_cache.temporal.fill_(3.25)
        slots = torch.arange(4, 12, dtype=torch.int64)
        with pytest.raises(MongrelKvInjectionError, match="ple_index"):
            inject_mhsp_into_pools(
                mhsp_page,
                token_to_kv_pool=qsa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=slots,
                mamba_slot_idx=mamba_slot,
            )
        # MambaPool must be completely untouched on fail-closed rejection!
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal == 3.25)

    def test_hybrid_tp2_per_component_sharding_decode_nan_kv_and_missing_raw_sidecar(
        self, tmp_path: Path
    ):
        # 1. MHSP GDN TP=2 per-component [Q, K, V] conv sharding & [NV//2, DV, DK] temporal sharding
        mhsp = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=8)
        hm = mhsp.header
        q_dim = hm.gdn_nk * hm.gdn_dk
        k_dim = hm.gdn_nk * hm.gdn_dk
        v_dim = hm.gdn_nv * hm.gdn_dv
        wire_conv_m = mhsp.layers[1].gdn_conv_state.reshape(hm.gdn_dconv - 1, hm.gdn_c)
        wire_state_m = mhsp.layers[1].gdn_state.reshape(hm.gdn_nv, hm.gdn_dv, hm.gdn_dk)

        for rank in (0, 1):
            req_pool = _make_hybrid_req_pool(
                num_slots=4,
                row_width=32,
                mamba_layers=[1],
                conv_dim=hm.gdn_c // 2,
                conv_kernel=hm.gdn_dconv,
                ssm_n_heads=hm.gdn_nv // 2,
                ssm_head_dim=hm.gdn_dv,
                ssm_state_size=hm.gdn_dk,
            )
            kv_pool = HybridLinearKVPool(
                size=32,
                dtype=torch.float32,
                page_size=1,
                head_num=hm.n_kv_heads // 2,
                head_dim=hm.head_dim,
                full_attention_layer_ids=[0],
                mamba_pool=req_pool.mamba_pool,
                device="cpu",
                enable_memory_saver=False,
            )
            req_idx = req_pool.alloc_rows(1)[0]
            mamba_slot = int(req_pool.mamba_allocator.alloc(1).item())
            inject_mhsp_into_pools(
                mhsp,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=torch.arange(4, 12, dtype=torch.int64),
                mamba_slot_idx=mamba_slot,
                tp_rank=rank,
                tp_size=2,
            )
            exp_conv_2d = np.concatenate(
                [
                    wire_conv_m[:, rank * (q_dim // 2) : (rank + 1) * (q_dim // 2)],
                    wire_conv_m[
                        :,
                        q_dim + rank * (k_dim // 2) : q_dim + (rank + 1) * (k_dim // 2),
                    ],
                    wire_conv_m[
                        :,
                        q_dim + k_dim + rank * (v_dim // 2) : q_dim
                        + k_dim
                        + (rank + 1) * (v_dim // 2),
                    ],
                ],
                axis=1,
            ).T
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.conv[0][0, mamba_slot].numpy(),
                exp_conv_2d,
                atol=1e-6,
            )
            exp_state = wire_state_m[
                rank * (hm.gdn_nv // 2) : (rank + 1) * (hm.gdn_nv // 2)
            ]
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.temporal[0, mamba_slot].numpy(),
                exp_state,
                atol=1e-6,
            )

        # 2. CHSP Mamba-2 TP=2 per-component [x, B, C] conv sharding & [H//2, D, S] temporal sharding
        chsp = _make_sample_chsp(kv_type=CHSP_KV_TYPE_F16, head_dim=64, n_pos=4)
        hc = chsp.header
        x_dim = hc.ssm_inner_size
        bc_dim = hc.ssm_n_groups * hc.ssm_state_size
        wire_conv_c = chsp.mamba_layers[0].conv_state.reshape(
            hc.ssm_conv_kernel - 1, hc.conv_dim
        )
        wire_ssm_c = chsp.mamba_layers[0].ssm_state.reshape(
            hc.ssm_n_heads, hc.ssm_head_dim, hc.ssm_state_size
        )
        for rank in (0, 1):
            req_pool = _make_hybrid_req_pool(
                num_slots=4,
                row_width=32,
                mamba_layers=[0, 1],
                conv_dim=hc.conv_dim // 2,
                conv_kernel=hc.ssm_conv_kernel,
                ssm_n_heads=hc.ssm_n_heads // 2,
                ssm_head_dim=hc.ssm_head_dim,
                ssm_state_size=hc.ssm_state_size,
            )
            kv_pool = HybridLinearKVPool(
                size=32,
                dtype=torch.float32,
                page_size=1,
                head_num=hc.n_kv_heads // 2,
                head_dim=hc.head_dim,
                full_attention_layer_ids=[2],
                mamba_pool=req_pool.mamba_pool,
                device="cpu",
                enable_memory_saver=False,
            )
            req_idx = req_pool.alloc_rows(1)[0]
            mamba_slot = int(req_pool.mamba_allocator.alloc(1).item())
            inject_chsp_into_pools(
                chsp,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=torch.arange(4, 8, dtype=torch.int64),
                mamba_slot_idx=mamba_slot,
                tp_rank=rank,
                tp_size=2,
            )
            exp_conv_2d = np.concatenate(
                [
                    wire_conv_c[:, rank * (x_dim // 2) : (rank + 1) * (x_dim // 2)],
                    wire_conv_c[
                        :,
                        x_dim + rank * (bc_dim // 2) : x_dim
                        + (rank + 1) * (bc_dim // 2),
                    ],
                    wire_conv_c[
                        :,
                        x_dim + bc_dim + rank * (bc_dim // 2) : x_dim
                        + bc_dim
                        + (rank + 1) * (bc_dim // 2),
                    ],
                ],
                axis=1,
            ).T
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.conv[0][0, mamba_slot].numpy(),
                exp_conv_2d,
                atol=1e-6,
            )
            exp_ssm = wire_ssm_c[
                rank * (hc.ssm_n_heads // 2) : (rank + 1) * (hc.ssm_n_heads // 2)
            ]
            np.testing.assert_allclose(
                req_pool.mamba_pool.mamba_cache.temporal[0, mamba_slot].numpy(),
                exp_ssm,
                atol=1e-6,
            )

        # 3. NaN FP16 K/V inside MHSP and CHSP fails closed directly at decode time!
        mhsp_raw = bytearray(encode_mhsp_page(mhsp, recurrent_quant="int8_g32"))
        # First KV tensor starts right after envelope + header + layer table
        kv_off_m = (
            HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES + len(mhsp.layers) * 16
        )
        mhsp_raw[kv_off_m : kv_off_m + 2] = struct.pack("<H", 0x7E00)  # FP16 NaN
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            decode_mhsp_page(bytes(mhsp_raw))

        chsp_raw = bytearray(encode_chsp_page(chsp, recurrent_quant="int8_g32"))
        # Attention KV sits right before trailing last_hidden (hidden * 4 bytes)
        kv_off_c = len(chsp_raw) - hc.hidden * 4 - 2
        chsp_raw[kv_off_c : kv_off_c + 2] = struct.pack("<H", 0x7C00)  # FP16 +Inf
        with pytest.raises(MongrelKvCodecError, match="non-finite"):
            decode_chsp_page(bytes(chsp_raw))

        # 4. Manifest declaring checksum/content_hash without companion .raw fails closed!
        p = tmp_path / "missing_raw.mkkv"
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=88),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        p.write_bytes(blob)
        (tmp_path / "missing_raw.manifest.json").write_text(
            json.dumps(_make_canonical_manifest(checksum="a" * 64))
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        with pytest.raises(MongrelKvSecurityError, match=r"\.raw sidecar is missing"):
            resolve_request_pages(policy, mongrel_kv_page="missing_raw.mkkv")


# ---------------------------------------------------------------------------
# 7. Verifier Round 1 Regressions (canonical Mindfall manifests/fingerprints,
#    /generate anti-spoofing, non-identity virtual-to-physical IDs, TP head/group
#    divisibility, strict layer_pattern/mamba_map, unsupported RoPE scaling, and
#    <page_path>.manifest.json sidecar fallback)
# ---------------------------------------------------------------------------


class TestVerifierRound1Regressions:
    def test_canonical_mindfall_base_fingerprint_and_manifest_shapes_and_fallback(
        self, tmp_path: Path
    ):
        model_dir = tmp_path / "model"
        pages_dir = tmp_path / "pages"
        model_dir.mkdir()
        pages_dir.mkdir()

        # 1. Real Mindfall mindfall_base_fingerprint.json uses "vo_basis_sha256" & schema v2
        vo_sha = "c" * 64
        (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
            json.dumps(
                {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "base_model_name_or_path": str(model_dir),
                    "vo_basis_sha256": vo_sha,
                    "is_oscar_rv_folded": False,
                }
            )
        )
        policy = MongrelKvPolicy.from_server_args(
            ServerArgs(model_path=str(model_dir), enable_mongrel_kv_dir=str(pages_dir))
        )
        assert policy is not None
        assert policy.expected_base_fingerprint == vo_sha

        # Non-boolean is_oscar_rv_folded ("false" string) fails closed!
        (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
            json.dumps(
                {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": vo_sha,
                    "is_oscar_rv_folded": "false",
                }
            )
        )
        with pytest.raises(MongrelKvSecurityError, match="is_oscar_rv_folded"):
            MongrelKvPolicy.from_server_args(
                ServerArgs(
                    model_path=str(model_dir), enable_mongrel_kv_dir=str(pages_dir)
                )
            )

        # 2. Canonical Mindfall MemoryPageManifest (quantization, dtype, shape=[n_layers, n_tokens, n_kv_heads])
        kv = _make_bolt_fa4_layers(n_tokens=3, head_dim=512, seed=61)
        for name, blob, q_label, d_label in (
            (
                "m_bf16.mkkv",
                encode_mongrel_kv_v1(
                    scope="fa_5_11_17_23",
                    quant="bf16",
                    n_tokens=3,
                    layers_kv=kv,
                    strict_bolt_geometry=True,
                ),
                "none",
                "bf16",
            ),
            (
                "m_q8.mkkv",
                encode_mongrel_kv_v1(
                    scope="fa_5_11_17_23",
                    quant="int8_g32",
                    n_tokens=3,
                    layers_kv=kv,
                    strict_bolt_geometry=True,
                ),
                "int8_g32",
                "int8",
            ),
            (
                "m_q4.mkkv",
                encode_mongrel_kv_v1(
                    scope="fa_5_11_17_23",
                    quant="int4_g32",
                    n_tokens=3,
                    layers_kv=kv,
                    strict_bolt_geometry=True,
                ),
                "int4_g32",
                "int4",
            ),
            (
                "m_v2.mkkv",
                encode_mongrel_kv_v2(
                    scope="fa_5_11_17_23",
                    n_tokens=3,
                    layers_kv=kv,
                    layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
                    strict_bolt_geometry=True,
                ),
                "mixed_v2",
                "mixed_v2",
            ),
        ):
            p = pages_dir / name
            p.write_bytes(blob)
            raw_bytes = b"canonical raw text"
            (pages_dir / f"{p.stem}.raw").write_bytes(raw_bytes)
            (pages_dir / f"{p.stem}.manifest.json").write_text(
                json.dumps(
                    _make_canonical_manifest(
                        content_hash=compute_sha256_hex(raw_bytes),
                        checksum=compute_combined_page_checksum(raw_bytes, blob),
                        base_fingerprint={
                            "schema": "mindfall.base_vo_fingerprint.v2",
                            "vo_basis_sha256": vo_sha,
                            "is_oscar_rv_folded": False,
                        },
                        layer_set=[5, 11, 17, 23],
                        shape=[4, 3, 2],
                        quantization=q_label,
                        dtype=d_label,
                    )
                )
            )
            plan = resolve_request_pages(policy, mongrel_kv_page=name)
            assert plan is not None
            assert plan.base_fingerprint == vo_sha

        # 3. Fallback sidecar <canonical_page_path>.manifest.json (e.g. fb.mkkv.manifest.json)
        p_fb = pages_dir / "fb.mkkv"
        blob_fb = encode_mongrel_kv_v1(
            scope="donor_23_only",
            quant="bf16",
            n_tokens=1,
            layers_kv={23: (kv[23][0][:1], kv[23][1][:1])},
        )
        p_fb.write_bytes(blob_fb)
        fb_base = {
            "schema": "mindfall.base_vo_fingerprint.v2",
            "vo_basis_sha256": vo_sha,
            "is_oscar_rv_folded": False,
        }
        (pages_dir / "fb.mkkv.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    base_fingerprint=fb_base,
                    layer_set=[23],
                    shape=[1, 1, 2],
                    quantization="none",
                    dtype="bf16",
                )
            )
        )
        plan_fb = resolve_request_pages(policy, mongrel_kv_page="fb.mkkv")
        assert plan_fb is not None and plan_fb.base_fingerprint == vo_sha

        # 4. Bool-as-int in manifest integer fields (True == 1) must fail closed!
        for bad_field in (
            {"memory_id": True},
            {"captured_token_origin": True},
            {"shape": [True, 1, 2]},
            {"layer_set": [True]},
        ):
            bad_m = _make_canonical_manifest(base_fingerprint=fb_base)
            bad_m.update(bad_field)
            (pages_dir / "fb.mkkv.manifest.json").write_text(json.dumps(bad_m))
            with pytest.raises(MongrelKvSecurityError, match="integer"):
                resolve_request_pages(policy, mongrel_kv_page="fb.mkkv")

    def test_generate_anti_spoofing_and_non_chat_empty_system_prompt_enforcement(
        self, tmp_path: Path
    ):
        # 1. GenerateReqInput does NOT accept mongrel_kv_observed_system_prompt_sha256 or _mongrel_kv_chat_system_sha256
        with pytest.raises(TypeError):
            GenerateReqInput(
                text="hi", mongrel_kv_observed_system_prompt_sha256="0" * 64
            )
        with pytest.raises(TypeError):
            GenerateReqInput(text="hi", _mongrel_kv_chat_system_sha256="0" * 64)

        # 2. HTTP /generate route rejects spoofed internal MongrelKV keys with HTTP 400
        import asyncio

        from sglang.srt.entrypoints.http_server import generate_request

        class _FakeReq:
            def __init__(self, body):
                self._body = body

            async def json(self):
                return self._body

        for bad_key in (
            "mongrel_kv_observed_system_prompt_sha256",
            "_mongrel_kv_chat_system_sha256",
        ):
            resp = asyncio.run(
                generate_request(
                    GenerateReqInput(text="hi"),
                    _FakeReq({"text": "hi", bad_key: "0" * 64}),
                )
            )
            assert resp.status_code == 400

        # 3. Non-chat endpoints pass EMPTY_SYSTEM_PROMPT_SHA256 -> page bound to non-empty
        # system_prompt_sha256 fails closed, while empty-bound page succeeds!
        p = tmp_path / "sys_bound.mkkv"
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=71),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        p.write_bytes(blob)
        non_empty_sys = compute_chat_system_prompt_sha256(
            [{"role": "system", "content": "Strict system prompt"}]
        )
        (tmp_path / "sys_bound.manifest.json").write_text(
            json.dumps(_make_canonical_manifest(system_prompt_sha256=non_empty_sys))
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                policy,
                mongrel_kv_page="sys_bound.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            )

        (tmp_path / "sys_bound.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256
                )
            )
        )
        assert (
            resolve_request_pages(
                policy,
                mongrel_kv_page="sys_bound.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            )
            is not None
        )

    def test_virtual_to_physical_state_and_request_id_translation_in_runner_and_release(
        self, tmp_path: Path, published_test_runtime
    ):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace

        page = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=8)
        h = page.header
        p_path = tmp_path / "q4_v2p.mhsp"
        p_path.write_bytes(encode_mhsp_page(page, recurrent_quant="int8_g32"))
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan = resolve_request_pages(policy, mongrel_kv_page="q4_v2p.mhsp")
        assert plan is not None

        req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[1],
            conv_dim=h.gdn_c,
            conv_kernel=h.gdn_dconv,
            ssm_n_heads=h.gdn_nv,
            ssm_head_dim=h.gdn_dv,
            ssm_state_size=h.gdn_dk,
            short_conv_layer_ids=[0],
            short_conv_state_shape=(h.hc * h.hidden, (h.ple_conv_k - 1) * h.ple_ngram),
            ngram_context_len=4,
        )
        qsa_pool = QSATokenToKVPool(
            size=32,
            dtype=torch.float32,
            page_size=4,
            head_num=h.n_kv_heads,
            head_dim=h.head_dim,
            full_attention_layer_ids=[0],
            mamba_pool=req_pool.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=h.idx_hd,
            qsa_compress_ratio=4,
            qsa_token_topk=4,
            num_request_slots=5,
        )
        allocator = TokenToKVPoolAllocator(
            size=32,
            dtype=torch.float32,
            device="cpu",
            kvcache=qsa_pool,
            need_sort=False,
        )
        # Non-identity virtual-to-physical map (mirrors UnitIds.slot_space):
        # logical 1 -> physical 3, logical 3 -> physical 1
        v2p = torch.tensor([0, 3, 2, 1, 4], dtype=torch.int64)
        state_space = IdSpace(
            key=("state", req_pool.state_sub_pool),
            write=lambda slots: v2p[slots].to(torch.int32),
            read_v2p=v2p,
            table=v2p,
        )
        req_space = IdSpace(
            key=("request", "qsa_req"),
            write=lambda slots: v2p[slots].to(torch.int32),
            read_v2p=v2p,
            table=v2p,
        )
        allocator.state_id_spaces = lambda: {req_pool.state_sub_pool: state_space}
        allocator.request_id_spaces = lambda: {"qsa_req": req_space}
        runner_ids = SimpleNamespace(
            is_translating=False,
            state_ids=lambda sub_pool: state_space,
            request_ids=lambda: req_space,
        )

        tree_cache = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                disable=False,
            )
        )
        req = Req(
            rid="v2p-req",
            origin_input_text="go",
            origin_input_ids=[99],
            sampling_params=SamplingParams(max_new_tokens=2),
            mongrel_kv_plan=plan,
        )
        req.init_next_round_input(tree_cache)
        logical_req_idx = 1
        logical_mamba_slot = 1
        phys_slot = 3
        req_pool.free_slots.remove(logical_req_idx)
        req_pool.mamba_allocator.free_slots = req_pool.mamba_allocator.free_slots[
            req_pool.mamba_allocator.free_slots != logical_mamba_slot
        ]
        req.kv.req_pool_idx = logical_req_idx
        req.kv.mamba_pool_idx = torch.tensor(logical_mamba_slot, dtype=torch.int64)
        req_pool.req_index_to_mamba_index_mapping[logical_req_idx] = logical_mamba_slot

        # Sentinel in physical slot 1 (unrelated tenant!) must NEVER be touched or scrubbed!
        req_pool.mamba_pool.mamba_cache.temporal[:, 1].fill_(7.5)
        qsa_pool.qsa_key_state_buffer_pool[0][4:8].fill_(7.5)

        kv_slots = torch.arange(4, 12, dtype=torch.int64)
        extra_slot = torch.tensor([12], dtype=torch.int64)
        allocator.free_pages = allocator.free_pages[
            ~torch.isin(allocator.free_pages, torch.cat([kv_slots, extra_slot]))
        ]
        req_pool.req_to_token[logical_req_idx, :9] = torch.cat([kv_slots, extra_slot])
        req.kv.kv_allocated_len = 9
        req.kv.kv_committed_len = 9
        req.prefix_len = 9

        pending = MongrelKvPendingInjection(
            req_pool_idx=logical_req_idx,
            slot_indices=kv_slots,
            mamba_slot_idx=logical_mamba_slot,
            plan=plan,
        )
        fwd_stub = SimpleNamespace(mongrel_kv_injections=(pending,))
        runner_stub = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=req_pool,
            token_to_kv_pool=qsa_pool,
            runner_ids=runner_ids,
            device="cpu",
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(runner_stub, fwd_stub)

        # 1. Physical slot 3 was populated, logical table entry stays logical 1, physical slot 1 untouched!
        assert (
            int(req_pool.req_index_to_mamba_index_mapping[logical_req_idx].item())
            == logical_mamba_slot
        )
        assert (
            float(req_pool.mamba_pool.mamba_cache.temporal[:, phys_slot].abs().sum())
            > 0.0
        )
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal[:, 1] == 7.5)
        assert torch.any(
            qsa_pool.qsa_key_state_buffer_pool[0][phys_slot * 4 : (phys_slot + 1) * 4]
            != 0
        )
        assert torch.all(qsa_pool.qsa_key_state_buffer_pool[0][4:8] == 7.5)

        # 2. release_kv_cache translates logical 1 -> physical 3 and scrubs ONLY physical slot 3!
        release_kv_cache(req, tree_cache, checkpoint=True)
        assert (
            float(req_pool.mamba_pool.mamba_cache.temporal[:, phys_slot].abs().sum())
            == 0.0
        )
        assert torch.all(
            qsa_pool.qsa_key_state_buffer_pool[0][phys_slot * 4 : (phys_slot + 1) * 4]
            == 0
        )
        assert torch.all(
            qsa_pool.qsa_rope_position_buffer[phys_slot * 4 : (phys_slot + 1) * 4] == 0
        )
        # Physical slot 1 remained 100% untouched!
        assert torch.all(req_pool.mamba_pool.mamba_cache.temporal[:, 1] == 7.5)
        assert torch.all(qsa_pool.qsa_key_state_buffer_pool[0][4:8] == 7.5)

    def test_tp_head_group_divisibility_layer_pattern_mamba_map_and_rope_scaling_guards(
        self,
    ):
        # 1. CHSP n_groups=1, ssm_state_size=8, tp_size=2 -> B & C REPLICATED (8 dims/rank), NOT split!
        hc1 = CascadeHeader(
            hidden=8,
            n_mamba=1,
            n_attn=1,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=16,
            ssm_n_groups=1,
            ssm_state_size=8,
            ssm_n_heads=4,
            ssm_head_dim=4,
            kv_type=CHSP_KV_TYPE_F16,
            last_hidden_valid=1,
            position_contract=b"engine_nope",
            layer_pattern=b"MA",
        )
        rng = np.random.default_rng(123)
        c_arr = rng.normal(size=(hc1.conv_elements,)).astype(np.float32)
        s_arr = rng.normal(size=(hc1.ssm_elements,)).astype(np.float32)
        chsp_g1 = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                family="cascade",
                version=1,
                flags=0,
                recurrent_quant="fp32",
                header_bytes=HYBRID_ENVELOPE_BYTES + hc1.encoded_len,
                payload_bytes=0,
                n_pos=2,
                tmax=32,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=_fp(4),
            ),
            header=hc1,
            mamba_layers=(CascadeMambaLayer(conv_state=c_arr, ssm_state=s_arr),),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=_pack_f16_kv(rng.normal(size=(2, 2, 64))),
                    v_bytes=_pack_f16_kv(rng.normal(size=(2, 2, 64))),
                ),
            ),
            last_hidden=np.zeros(8, dtype=np.float32),
            sha256="",
            crc32=0,
        )
        wire_2d = c_arr.reshape(3, hc1.conv_dim)
        for rank in (0, 1):
            # Per-rank conv_dim = (16/2) + 8 + 8 = 24 (NOT 16!)
            rp = _make_hybrid_req_pool(
                num_slots=4,
                row_width=32,
                mamba_layers=[0],
                conv_dim=24,
                conv_kernel=4,
                ssm_n_heads=2,
                ssm_head_dim=4,
                ssm_state_size=8,
            )
            kp = HybridLinearKVPool(
                size=32,
                dtype=torch.float32,
                page_size=1,
                head_num=1,
                head_dim=64,
                full_attention_layer_ids=[1],
                mamba_pool=rp.mamba_pool,
                device="cpu",
                enable_memory_saver=False,
            )
            ri = rp.alloc_rows(1)[0]
            ms = int(rp.mamba_allocator.alloc(1).item())
            inject_chsp_into_pools(
                chsp_g1,
                token_to_kv_pool=kp,
                req_to_token_pool=rp,
                req_pool_idx=ri,
                slot_indices=torch.tensor([2, 3], dtype=torch.int64),
                mamba_slot_idx=ms,
                tp_rank=rank,
                tp_size=2,
            )
            exp = np.concatenate(
                [
                    wire_2d[:, rank * 8 : (rank + 1) * 8],
                    wire_2d[:, 16:24],
                    wire_2d[:, 24:32],
                ],
                axis=1,
            ).T
            np.testing.assert_allclose(
                rp.mamba_pool.mamba_cache.conv[0][0, ms].numpy(), exp, atol=1e-6
            )

        # 2. CHSP n_groups=3 with tp_size=2 FAILS CLOSED instead of splitting groups!
        hc3 = CascadeHeader(
            hidden=8,
            n_mamba=1,
            n_attn=1,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=16,
            ssm_n_groups=3,
            ssm_state_size=8,
            ssm_n_heads=4,
            ssm_head_dim=4,
            kv_type=CHSP_KV_TYPE_F16,
            last_hidden_valid=1,
            position_contract=b"engine_nope",
            layer_pattern=b"MA",
        )
        chsp_g3 = CascadeStatePage(
            envelope=chsp_g1.envelope,
            header=hc3,
            mamba_layers=(
                CascadeMambaLayer(
                    conv_state=np.zeros(hc3.conv_elements, dtype=np.float32),
                    ssm_state=np.zeros(hc3.ssm_elements, dtype=np.float32),
                ),
            ),
            attn_layers=chsp_g1.attn_layers,
            last_hidden=chsp_g1.last_hidden,
            sha256="",
            crc32=0,
        )
        rp3 = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[0],
            conv_dim=hc3.conv_dim // 2,
            conv_kernel=4,
            ssm_n_heads=2,
            ssm_head_dim=4,
            ssm_state_size=8,
        )
        kp3 = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=1,
            head_dim=64,
            full_attention_layer_ids=[1],
            mamba_pool=rp3.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
        )
        with pytest.raises(MongrelKvInjectionError, match="not divisible"):
            inject_chsp_into_pools(
                chsp_g3,
                token_to_kv_pool=kp3,
                req_to_token_pool=rp3,
                req_pool_idx=rp3.alloc_rows(1)[0],
                slot_indices=torch.tensor([2, 3], dtype=torch.int64),
                mamba_slot_idx=int(rp3.mamba_allocator.alloc(1).item()),
                tp_rank=0,
                tp_size=2,
            )

        # 3. CHSP layer_pattern mismatch against pool's mamba_map / attn map FAILS CLOSED!
        rp_wrong = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[5],
            conv_dim=hc1.conv_dim,
            conv_kernel=4,
            ssm_n_heads=4,
            ssm_head_dim=4,
            ssm_state_size=8,
        )
        kp_wrong = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=2,
            head_dim=64,
            full_attention_layer_ids=[1],
            mamba_pool=rp_wrong.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
        )
        with pytest.raises(MongrelKvInjectionError, match="layer_pattern"):
            inject_chsp_into_pools(
                chsp_g1,
                token_to_kv_pool=kp_wrong,
                req_to_token_pool=rp_wrong,
                req_pool_idx=rp_wrong.alloc_rows(1)[0],
                slot_indices=torch.tensor([2, 3], dtype=torch.int64),
                mamba_slot_idx=int(rp_wrong.mamba_allocator.alloc(1).item()),
            )

        # 4. MHSP missing GDN layer_id in mamba_map & unaligned QSA slot_indices FAIL CLOSED!
        mhsp = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=8)
        hm = mhsp.header
        rp_bad_m = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[9],  # page has GDN layer 1
            conv_dim=hm.gdn_c,
            conv_kernel=hm.gdn_dconv,
            ssm_n_heads=hm.gdn_nv,
            ssm_head_dim=hm.gdn_dv,
            ssm_state_size=hm.gdn_dk,
        )
        kp_m = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=hm.n_kv_heads,
            head_dim=hm.head_dim,
            full_attention_layer_ids=[0],
            mamba_pool=rp_bad_m.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
        )
        with pytest.raises(MongrelKvInjectionError, match="mamba_map"):
            inject_mhsp_into_pools(
                mhsp,
                token_to_kv_pool=kp_m,
                req_to_token_pool=rp_bad_m,
                req_pool_idx=rp_bad_m.alloc_rows(1)[0],
                slot_indices=torch.arange(4, 12, dtype=torch.int64),
                mamba_slot_idx=int(rp_bad_m.mamba_allocator.alloc(1).item()),
            )

        rp_good_m = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[1],
            conv_dim=hm.gdn_c,
            conv_kernel=hm.gdn_dconv,
            ssm_n_heads=hm.gdn_nv,
            ssm_head_dim=hm.gdn_dv,
            ssm_state_size=hm.gdn_dk,
        )
        qsa_p = QSATokenToKVPool(
            size=32,
            dtype=torch.float32,
            page_size=4,
            head_num=hm.n_kv_heads,
            head_dim=hm.head_dim,
            full_attention_layer_ids=[0],
            mamba_pool=rp_good_m.mamba_pool,
            device="cpu",
            enable_memory_saver=False,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=hm.idx_hd,
            qsa_compress_ratio=4,
            qsa_token_topk=4,
            num_request_slots=5,
        )
        with pytest.raises(MongrelKvInjectionError, match="aligned"):
            inject_mhsp_into_pools(
                mhsp,
                token_to_kv_pool=qsa_p,
                req_to_token_pool=rp_good_m,
                req_pool_idx=rp_good_m.alloc_rows(1)[0],
                slot_indices=torch.arange(5, 13, dtype=torch.int64),  # 5 % 4 != 0!
                mamba_slot_idx=int(rp_good_m.mamba_allocator.alloc(1).item()),
            )

        # 5. extract_rope_params_from_model flags unsupported RoPE scaling subclasses (YaRN / Llama3)
        # so delta_pos == 0 still works while delta_pos > 0 fails closed!
        class _Attn(torch.nn.Module):
            def __init__(self, rotary):
                super().__init__()
                self.rotary_emb = rotary

        class _Layer(torch.nn.Module):
            def __init__(self, rotary):
                super().__init__()
                self.self_attn = _Attn(rotary)

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [
                        _Layer(
                            YaRNScalingRotaryEmbedding(
                                head_size=64,
                                rotary_dim=64,
                                max_position_embeddings=256,
                                base=10000.0,
                                is_neox_style=True,
                                scaling_factor=2.0,
                                dtype=torch.float32,
                            )
                        ),
                        _Layer(
                            Llama3RotaryEmbedding(
                                head_size=64,
                                rotary_dim=64,
                                max_position_embeddings=256,
                                base=500000.0,
                                is_neox_style=True,
                                dtype=torch.float32,
                                scaling_factor=8.0,
                                low_freq_factor=1.0,
                                high_freq_factor=4.0,
                                orig_max_position=8192,
                            )
                        ),
                    ]
                )

        extracted = extract_rope_params_from_model(_Model())
        assert extracted[0].unsupported_scaling == "YaRNScalingRotaryEmbedding"
        assert extracted[1].unsupported_scaling == "Llama3RotaryEmbedding"
        k_sample = np.ones((2, 2, 64), dtype=np.float32)
        # delta_pos == 0 passes cleanly; delta_pos > 0 fails closed!
        np.testing.assert_array_equal(
            rebase_rope_keys_f32(k_sample, delta_pos=0, params=extracted[0]), k_sample
        )
        with pytest.raises(MongrelKvInjectionError, match="YaRNScalingRotaryEmbedding"):
            rebase_rope_keys_f32(k_sample, delta_pos=4, params=extracted[0])
        with pytest.raises(MongrelKvInjectionError, match="Llama3RotaryEmbedding"):
            rebase_rope_keys_f32(k_sample, delta_pos=4, params=extracted[1])


class TestVerifierRound2Regressions:
    """Regression suite for Round 2 audit findings (translating virtual/physical & SWA slots)."""

    def test_translating_runner_preserves_virtual_req_to_token_while_writing_physical_kv(
        self, tmp_path: Path
    ):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind

        # 1. Global-only MKKV on SWAKVPool with is_translating=True:
        #    virtual [2, 3] -> physical FULL [10, 11], physical SWA [4, 5].
        global_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in global_layers]
        kv_data = _make_bolt_fa4_layers(n_tokens=2, head_dim=64, seed=401)
        mkkv_bytes = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=kv_data,
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=False,
        )
        mkkv_path = tmp_path / "translating_global.mkkv"
        mkkv_path.write_bytes(mkkv_bytes)
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan = resolve_request_pages(policy, mongrel_kv_page="translating_global.mkkv")
        assert plan is not None
        parsed_mkkv = parse_mongrel_kv(mkkv_bytes)

        swa_pool = SWAKVPool(
            size=32,
            size_swa=8,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        # Translating/unified-memory mode has no static full_to_swa_index_mapping
        swa_pool.full_to_swa_index_mapping = None
        for buf in swa_pool.full_kv_pool.k_buffer + swa_pool.full_kv_pool.v_buffer:
            buf.fill_(99.0)
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            buf.fill_(99.0)
            buf[4:6] = -4.5  # recycled tenant data in physical SWA [4, 5]

        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]
        virt_slots = torch.tensor([2, 3], dtype=torch.int64)
        req_pool.req_to_token[req_idx, :2] = virt_slots

        full_v2p = torch.arange(33, dtype=torch.int64)
        full_v2p[2] = 10
        full_v2p[3] = 11
        swa_v2p = torch.arange(33, dtype=torch.int64)
        swa_v2p[2] = 4
        swa_v2p[3] = 5
        full_space = IdSpace(
            key="full", write=lambda ids: full_v2p[ids], read_v2p=full_v2p
        )
        swa_space = IdSpace(key="swa", write=lambda ids: swa_v2p[ids], read_v2p=swa_v2p)
        spaces = {IdSpaceKind.FULL: full_space, IdSpaceKind.SLIDING_WINDOW: swa_space}
        runner_ids = SimpleNamespace(
            is_translating=True,
            space=lambda kind: spaces.get(kind),
            ids_in=lambda kind, ids: spaces[kind].ids(ids),
        )
        pending = MongrelKvPendingInjection(
            req_pool_idx=req_idx,
            slot_indices=virt_slots,
            mamba_slot_idx=None,
            plan=plan,
        )
        runner_stub = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=req_pool,
            token_to_kv_pool=swa_pool,
            runner_ids=runner_ids,
            device="cpu",
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(
                runner_stub, SimpleNamespace(mongrel_kv_injections=(pending,))
            )

        # req_to_token MUST keep virtual [2, 3] (never overwritten with physical [10, 11]!)
        assert torch.equal(req_pool.req_to_token[req_idx, :2], virt_slots)
        # Physical full [10, 11] received dequantized KV; physical full [2, 3] stays 99.0!
        for layer in parsed_mkkv.layers:
            exp_k, exp_v = dequantize_mkkv_layer(
                layer, parsed_mkkv.n_tokens, parsed_mkkv.n_kv_heads
            )
            k_buf, v_buf = swa_pool.get_kv_buffer(layer.layer_id)
            np.testing.assert_allclose(k_buf[[10, 11]].numpy(), exp_k, atol=1e-6)
            np.testing.assert_allclose(v_buf[[10, 11]].numpy(), exp_v, atol=1e-6)
            assert torch.all(k_buf[[2, 3]] == 99.0)
            assert torch.all(v_buf[[2, 3]] == 99.0)
        # Physical SWA [4, 5] zero-scrubbed; unrelated SWA [2, 3] stays 99.0!
        for buf in swa_pool.swa_kv_pool.k_buffer + swa_pool.swa_kv_pool.v_buffer:
            assert torch.all(buf[4:6] == 0.0)
            assert torch.all(buf[2:4] == 99.0)

        # 2. Hybrid CHSP with is_translating=True preserves virtual req_to_token [2..5]
        #    while writing physical KV [12..15] and physical mamba slot 3.
        chsp_page = _make_sample_chsp(kv_type=CHSP_KV_TYPE_F16, head_dim=64, n_pos=4)
        chsp_path = tmp_path / "translating.chsp"
        chsp_path.write_bytes(encode_chsp_page(chsp_page, recurrent_quant="int8_g32"))
        chsp_plan = resolve_request_pages(policy, mongrel_kv_page="translating.chsp")
        assert chsp_plan is not None

        h_req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=16,
            mamba_layers=[0, 1],
            conv_dim=chsp_page.header.conv_dim,
            conv_kernel=chsp_page.header.ssm_conv_kernel,
            ssm_n_heads=chsp_page.header.ssm_n_heads,
            ssm_head_dim=chsp_page.header.ssm_head_dim,
            ssm_state_size=chsp_page.header.ssm_state_size,
        )
        h_kv_pool = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=chsp_page.header.n_kv_heads,
            head_dim=chsp_page.header.head_dim,
            full_attention_layer_ids=[2],
            device="cpu",
            mamba_pool=h_req_pool.mamba_pool,
        )
        k_h, v_h = h_kv_pool.get_kv_buffer(2)
        k_h.fill_(88.0)
        v_h.fill_(88.0)
        h_req_idx = h_req_pool.alloc_rows(1)[0]
        h_virt = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
        h_req_pool.req_to_token[h_req_idx, :4] = h_virt
        h_req_pool.req_index_to_mamba_index_mapping[h_req_idx] = 1

        kv_v2p = torch.arange(33, dtype=torch.int64)
        kv_v2p[2:6] = torch.tensor([12, 13, 14, 15], dtype=torch.int64)
        st_v2p = torch.tensor([0, 3, 2, 1, 4], dtype=torch.int64)
        h_full_space = IdSpace(
            key="full", write=lambda ids: kv_v2p[ids], read_v2p=kv_v2p
        )
        h_state_space = IdSpace(
            key="state",
            write=lambda slots: st_v2p[slots].to(torch.int32),
            read_v2p=st_v2p,
        )
        h_req_space = IdSpace(key="req")
        h_runner_ids = SimpleNamespace(
            is_translating=True,
            space=lambda kind: h_full_space if kind == IdSpaceKind.FULL else None,
            ids_in=lambda kind, ids: h_full_space.ids(ids),
            state_ids=lambda sub_pool: h_state_space,
            request_ids=lambda: h_req_space,
        )
        h_pending = MongrelKvPendingInjection(
            req_pool_idx=h_req_idx,
            slot_indices=h_virt,
            mamba_slot_idx=1,
            plan=chsp_plan,
        )
        h_runner_stub = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=h_req_pool,
            token_to_kv_pool=h_kv_pool,
            runner_ids=h_runner_ids,
            device="cpu",
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(
                h_runner_stub, SimpleNamespace(mongrel_kv_injections=(h_pending,))
            )
        assert torch.equal(h_req_pool.req_to_token[h_req_idx, :4], h_virt)
        assert int(h_req_pool.req_index_to_mamba_index_mapping[h_req_idx].item()) == 1
        assert torch.all(k_h[2:6] == 88.0)
        assert torch.any(k_h[12:16] != 88.0)
        assert float(h_req_pool.mamba_pool.mamba_cache.temporal[:, 3].abs().sum()) > 0.0
        assert (
            float(h_req_pool.mamba_pool.mamba_cache.temporal[:, 1].abs().sum()) == 0.0
        )

    def test_local_and_global_mkkv_on_swakvpool_uses_swa_slot_space_and_fails_atomically(
        self, tmp_path: Path
    ):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind

        rng = np.random.default_rng(2026)
        # donor_22_23 has layer 22 (local SWA) + layer 23 (global full attention)
        layers_kv = {
            22: (
                rng.standard_normal((2, 2, 64)).astype(np.float32),
                rng.standard_normal((2, 2, 64)).astype(np.float32),
            ),
            23: (
                rng.standard_normal((2, 2, 64)).astype(np.float32),
                rng.standard_normal((2, 2, 64)).astype(np.float32),
            ),
        }
        donor_bytes = encode_mongrel_kv_v1(
            scope="donor_22_23",
            quant="bf16",
            n_tokens=2,
            layers_kv=layers_kv,
        )
        donor_page = parse_mongrel_kv(donor_bytes)
        assert donor_page.has_local_layers
        exp_k22, exp_v22 = dequantize_mkkv_layer(donor_page.layers[0], 2, 2)
        exp_k23, exp_v23 = dequantize_mkkv_layer(donor_page.layers[1], 2, 2)

        global_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in global_layers]
        swa_pool = SWAKVPool(
            size=32,
            size_swa=8,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        # Attach static full_to_swa_index_mapping (mirrors SWATokenToKVPoolAllocator:
        # size + 2 entries, trailing -1 sentinel): full [6, 7] -> SWA [2, 3],
        # full [12, 13] (> size_swa!) -> SWA [4, 5].
        swa_pool.full_to_swa_index_mapping = torch.full((34,), -1, dtype=torch.int64)
        swa_pool.full_to_swa_index_mapping[0] = 0
        swa_pool.full_to_swa_index_mapping[6] = 2
        swa_pool.full_to_swa_index_mapping[7] = 3
        swa_pool.full_to_swa_index_mapping[12] = 4
        swa_pool.full_to_swa_index_mapping[13] = 5

        k22_buf, v22_buf = swa_pool.get_kv_buffer(22)
        k23_buf, v23_buf = swa_pool.get_kv_buffer(23)
        # Tenant B lives in SWA slots [6, 7] (99.0); Tenant A's SWA slots [2, 3] hold stale -1.0
        k22_buf.fill_(-1.0)
        v22_buf.fill_(-1.0)
        k22_buf[[6, 7]] = 99.0
        v22_buf[[6, 7]] = 99.0
        k23_buf.fill_(77.0)
        v23_buf.fill_(77.0)

        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]

        # (a1) Static mapping: full [6, 7] -> SWA [2, 3] must NOT touch Tenant B at SWA [6, 7]!
        inject_mkkv_into_kv_pool(
            donor_page,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=torch.tensor([6, 7], dtype=torch.int64),
            allow_partial_global_layers=True,
        )
        np.testing.assert_allclose(k22_buf[[2, 3]].numpy(), exp_k22, atol=1e-6)
        np.testing.assert_allclose(v22_buf[[2, 3]].numpy(), exp_v22, atol=1e-6)
        np.testing.assert_allclose(k23_buf[[6, 7]].numpy(), exp_k23, atol=1e-6)
        np.testing.assert_allclose(v23_buf[[6, 7]].numpy(), exp_v23, atol=1e-6)
        assert torch.all(k22_buf[[6, 7]] == 99.0)
        assert torch.all(v22_buf[[6, 7]] == 99.0)

        # (a2) Full slots [12, 13] exceed size_swa=8, yet translate cleanly to SWA [4, 5]!
        inject_mkkv_into_kv_pool(
            donor_page,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=torch.tensor([12, 13], dtype=torch.int64),
            allow_partial_global_layers=True,
        )
        np.testing.assert_allclose(k22_buf[[4, 5]].numpy(), exp_k22, atol=1e-6)
        np.testing.assert_allclose(k23_buf[[12, 13]].numpy(), exp_k23, atol=1e-6)

        # (b) Atomic fail-closed on unmapped (-1) or OOB SWA slot: ZERO partial global writes!
        # Use top_17_23 (layer 17 GLOBAL first, layers 18..22 LOCAL SWA, layer 23 GLOBAL) so
        # a single-pass injector would have already mutated global layer 17 before hitting SWA.
        top_layers_kv = {
            lid: (
                rng.standard_normal((2, 2, 64)).astype(np.float32),
                rng.standard_normal((2, 2, 64)).astype(np.float32),
            )
            for lid in range(17, 24)
        }
        top_page = parse_mongrel_kv(
            encode_mongrel_kv_v1(
                scope="top_17_23", quant="bf16", n_tokens=2, layers_kv=top_layers_kv
            )
        )
        assert top_page.layers[0].layer_id == 17 and top_page.layers[0].is_global
        assert top_page.layers[1].layer_id == 18 and not top_page.layers[1].is_global
        k17_buf, v17_buf = swa_pool.get_kv_buffer(17)
        k17_buf[[8, 9]] = 77.0
        v17_buf[[8, 9]] = 77.0
        k23_buf[[8, 9]] = 77.0
        v23_buf[[8, 9]] = 77.0
        req_pool.req_to_token[req_idx, :2] = 55
        swa_pool.full_to_swa_index_mapping[8] = -1
        swa_pool.full_to_swa_index_mapping[9] = 2
        with pytest.raises(MongrelKvInjectionError, match="unmapped/padding SWA slot"):
            inject_mkkv_into_kv_pool(
                top_page,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=torch.tensor([8, 9], dtype=torch.int64),
                allow_partial_global_layers=True,
            )
        assert torch.all(k17_buf[[8, 9]] == 77.0)
        assert torch.all(k23_buf[[8, 9]] == 77.0)
        assert torch.all(req_pool.req_to_token[req_idx, :2] == 55)

        # OOB translated SWA slot (>= size_swa + 1) also fails atomically in Phase 1!
        swa_pool.full_to_swa_index_mapping[8] = 99
        with pytest.raises(MongrelKvInjectionError, match="out of valid range"):
            inject_mkkv_into_kv_pool(
                top_page,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=torch.tensor([8, 9], dtype=torch.int64),
                allow_partial_global_layers=True,
            )
        assert torch.all(k17_buf[[8, 9]] == 77.0)
        assert torch.all(k23_buf[[8, 9]] == 77.0)
        assert torch.all(req_pool.req_to_token[req_idx, :2] == 55)

        # Missing both swa_slot_indices and full_to_swa_index_mapping fails closed!
        swa_pool.full_to_swa_index_mapping = None
        with pytest.raises(MongrelKvInjectionError, match="swa_slot_indices"):
            inject_mkkv_into_kv_pool(
                top_page,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=torch.tensor([8, 9], dtype=torch.int64),
                allow_partial_global_layers=True,
            )
        assert torch.all(k17_buf[[8, 9]] == 77.0)
        assert torch.all(k23_buf[[8, 9]] == 77.0)

        # (c) Translating ModelRunner path (is_translating=True, full_to_swa_index_mapping=None):
        #     virtual [2, 3] -> physical FULL [14, 15], physical SWA [6, 7].
        #     First verify server path rejects partial-global donor_22_23 fail-closed,
        #     then verify full-global + SWA fa_plus_22 injects cleanly through translation!
        donor_path = tmp_path / "donor_22_23.mkkv"
        donor_path.write_bytes(donor_bytes)
        fa_plus_22_kv = {
            lid: (
                rng.standard_normal((2, 2, 64)).astype(np.float32),
                rng.standard_normal((2, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 22, 23)
        }
        fa_plus_22_kv[22] = layers_kv[22]
        fa_plus_22_kv[23] = layers_kv[23]
        fa_plus_22_bytes = encode_mongrel_kv_v1(
            scope="fa_plus_22",
            quant="bf16",
            n_tokens=2,
            layers_kv=fa_plus_22_kv,
        )
        fa_plus_22_path = tmp_path / "fa_plus_22.mkkv"
        fa_plus_22_path.write_bytes(fa_plus_22_bytes)
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        partial_plan = resolve_request_pages(policy, mongrel_kv_page="donor_22_23.mkkv")
        plan = resolve_request_pages(policy, mongrel_kv_page="fa_plus_22.mkkv")
        assert partial_plan is not None and plan is not None

        virt_slots = torch.tensor([2, 3], dtype=torch.int64)
        req_pool.req_to_token[req_idx, :2] = virt_slots
        k22_buf[[6, 7]] = -2.0
        v22_buf[[6, 7]] = -2.0
        k23_buf[[14, 15]] = -3.0
        v23_buf[[14, 15]] = -3.0

        full_v2p = torch.arange(33, dtype=torch.int64)
        full_v2p[2] = 14
        full_v2p[3] = 15
        swa_v2p = torch.arange(33, dtype=torch.int64)
        swa_v2p[2] = 6
        swa_v2p[3] = 7
        spaces = {
            IdSpaceKind.FULL: IdSpace(
                key="full", write=lambda ids: full_v2p[ids], read_v2p=full_v2p
            ),
            IdSpaceKind.SLIDING_WINDOW: IdSpace(
                key="swa", write=lambda ids: swa_v2p[ids], read_v2p=swa_v2p
            ),
        }
        runner_ids = SimpleNamespace(
            is_translating=True,
            space=lambda kind: spaces.get(kind),
            ids_in=lambda kind, ids: spaces[kind].ids(ids),
        )
        pending_partial = MongrelKvPendingInjection(
            req_pool_idx=req_idx,
            slot_indices=virt_slots,
            mamba_slot_idx=None,
            plan=partial_plan,
        )
        pending = MongrelKvPendingInjection(
            req_pool_idx=req_idx,
            slot_indices=virt_slots,
            mamba_slot_idx=None,
            plan=plan,
        )
        runner_stub = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=req_pool,
            token_to_kv_pool=swa_pool,
            runner_ids=runner_ids,
            device="cpu",
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            with pytest.raises(MongrelKvInjectionError, match=r"missing=\[5, 11, 17\]"):
                ModelRunner._apply_mongrel_kv_injections(
                    runner_stub,
                    SimpleNamespace(mongrel_kv_injections=(pending_partial,)),
                )
        assert torch.all(k22_buf[[6, 7]] == -2.0)
        assert torch.all(k23_buf[[14, 15]] == -3.0)

        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(
                runner_stub, SimpleNamespace(mongrel_kv_injections=(pending,))
            )
        assert torch.equal(req_pool.req_to_token[req_idx, :2], virt_slots)
        np.testing.assert_allclose(k22_buf[[6, 7]].numpy(), exp_k22, atol=1e-6)
        np.testing.assert_allclose(v22_buf[[6, 7]].numpy(), exp_v22, atol=1e-6)
        np.testing.assert_allclose(k23_buf[[14, 15]].numpy(), exp_k23, atol=1e-6)
        np.testing.assert_allclose(v23_buf[[14, 15]].numpy(), exp_v23, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. Canonical v1/v2 Conformance, 3-Family Pool Extract+Inject Roundtrips,
#    and Security / HTTP Hardening Suite
# ---------------------------------------------------------------------------


class TestSpecV2ConformanceExtractAndSecurity:
    def test_official_conformance_vectors_when_env_configured(self, tmp_path: Path):
        """Run all 59 official MongrelKV conformance vectors when MONGRELKV_CONFORMANCE_DIR is set."""
        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        if not conf_env:
            pytest.skip("MONGRELKV_CONFORMANCE_DIR not set")
        conf_dir = Path(conf_env)
        vec_file = conf_dir / "vectors.json"
        if not vec_file.is_file():
            pytest.skip("vectors.json not found in MONGRELKV_CONFORMANCE_DIR")
        spec = json.loads(vec_file.read_text(encoding="utf-8"))

        def _f32_arrays_sha256(arrs: list[np.ndarray]) -> str:
            h = hashlib.sha256()
            for a in arrs:
                h.update(np.ascontiguousarray(a, dtype="<f4").tobytes())
            return h.hexdigest()

        # 1. All 11 positive vectors (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2)
        for entry in spec["positive"]:
            raw = (conf_dir / entry["path"]).read_bytes()
            assert len(raw) == entry["byte_len"], entry["id"]
            assert compute_sha256_hex(raw) == entry["sha256"], entry["id"]
            assert compute_crc32(raw) == entry["crc32"], entry["id"]
            kind, page = parse_any_mongrel_page(raw, strict_bolt_geometry=False)
            if entry["format"] == "MKKV":
                assert kind == "mkkv"
                assert isinstance(page, type(parse_mongrel_kv(raw)))
                assert list(page.layer_ids) == entry["layer_ids"]
                assert [l.quant for l in page.layers] == entry["layer_quants"]
                f32_list: list[np.ndarray] = []
                for l in page.layers:
                    k, v = dequantize_mkkv_layer(l, page.n_tokens, page.n_kv_heads)
                    f32_list.extend([k, v])
                assert _f32_arrays_sha256(f32_list) == entry["dequant_f32_le_sha256"], (
                    entry["id"]
                )
            elif entry["format"] == "MHSP":
                assert kind == "mhsp"
                assert isinstance(page, Qwen4StatePage)
                assert page.envelope.recurrent_quant == entry["recurrent_quant"]
                assert (
                    encode_mhsp_page(page, recurrent_quant=entry["recurrent_quant"])
                    == raw
                ), entry["id"]
                kv_arrs = []
                gdn_arrs = []
                for l in page.layers:
                    if l.k_bytes is not None and l.v_bytes is not None:
                        kv_arrs.append(
                            dequantize_hybrid_kv_tensor(
                                l.k_bytes,
                                kv_type=page.header.kv_type,
                                n_pos=page.envelope.n_pos,
                                n_kv_heads=page.header.n_kv_heads,
                                head_dim=page.header.head_dim,
                            )
                        )
                        kv_arrs.append(
                            dequantize_hybrid_kv_tensor(
                                l.v_bytes,
                                kv_type=page.header.kv_type,
                                n_pos=page.envelope.n_pos,
                                n_kv_heads=page.header.n_kv_heads,
                                head_dim=page.header.head_dim,
                            )
                        )
                    if l.gdn_state is not None:
                        gdn_arrs.append(l.gdn_state)
                assert _f32_arrays_sha256(kv_arrs) == entry["decoded_kv_f32_le_sha256"]
                assert (
                    _f32_arrays_sha256(gdn_arrs) == entry["decoded_state_f32_le_sha256"]
                )
                assert (
                    _f32_arrays_sha256([page.ple_conv])
                    == entry["ple_conv_f32_le_sha256"]
                )
            elif entry["format"] == "CHSP":
                assert kind == "chsp"
                assert isinstance(page, CascadeStatePage)
                assert page.envelope.recurrent_quant == entry["recurrent_quant"]
                assert (
                    encode_chsp_page(page, recurrent_quant=entry["recurrent_quant"])
                    == raw
                ), entry["id"]
                kv_arrs = []
                for al in page.attn_layers:
                    kv_arrs.append(
                        dequantize_hybrid_kv_tensor(
                            al.k_bytes,
                            kv_type=page.header.kv_type,
                            n_pos=page.envelope.n_pos,
                            n_kv_heads=page.header.n_kv_heads,
                            head_dim=page.header.head_dim,
                        )
                    )
                    kv_arrs.append(
                        dequantize_hybrid_kv_tensor(
                            al.v_bytes,
                            kv_type=page.header.kv_type,
                            n_pos=page.envelope.n_pos,
                            n_kv_heads=page.header.n_kv_heads,
                            head_dim=page.header.head_dim,
                        )
                    )
                ssm_arrs = [ml.ssm_state for ml in page.mamba_layers]
                assert _f32_arrays_sha256(kv_arrs) == entry["decoded_kv_f32_le_sha256"]
                assert (
                    _f32_arrays_sha256(ssm_arrs) == entry["decoded_ssm_f32_le_sha256"]
                )
                assert (
                    _f32_arrays_sha256([page.last_hidden])
                    == entry["last_hidden_f32_le_sha256"]
                )

        # 2. All 33 negative binary vectors MUST fail closed
        for entry in spec["negative"]:
            raw = (conf_dir / entry["path"]).read_bytes()
            with pytest.raises((MongrelKvCodecError, MongrelKvSecurityError)):
                parse_any_mongrel_page(raw, strict_bolt_geometry=False)

        # 3. All 3 RoPE vectors (incl. negative delta & unrotated bit-identity)
        for entry in spec["rope"]:
            inp = np.frombuffer(
                (conf_dir / entry["input_f32_path"]).read_bytes(), dtype="<f4"
            ).reshape(entry["n_vectors"], 1, entry["head_dim"])
            exp = np.frombuffer(
                (conf_dir / entry["expected_f32_path"]).read_bytes(), dtype="<f4"
            ).reshape(entry["n_vectors"], 1, entry["head_dim"])
            style = entry["style"]
            params = RoPELayerParams(
                rope_dim=entry["rope_dim"],
                rope_base=entry["rope_base"],
                proportional=(style == "gemma4_proportional"),
                is_neox_style=(style != "norm"),
                freq_scale=entry["freq_scale"],
            )
            got = rebase_rope_keys_f32(inp, delta_pos=entry["delta_pos"], params=params)
            assert float(np.max(np.abs(got - exp))) <= entry["max_abs_tol"], entry["id"]
            for lo, hi in entry["unrotated_exact_ranges"]:
                np.testing.assert_array_equal(
                    got[:, :, lo:hi].view(np.uint32), inp[:, :, lo:hi].view(np.uint32)
                )

        # 4. Security goldens (HMAC compact & pretty, bound bundle, cache salt)
        hg = spec["security"]["hmac_golden"]
        for mpath in (hg["manifest_path"], hg["pretty_manifest_path"]):
            m_obj = parse_strict_json_object((conf_dir / mpath).read_bytes())
            assert (
                verify_manifest_hmac(m_obj, hg["hmac_key_utf8"])
                == hg["expected_hmac_hex"]
            )

        bb = spec["security"]["bound_bundle"]
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        for src_rel in (bb["page_path"], bb["manifest_path"], bb["raw_path"]):
            shutil.copy2(conf_dir / src_rel, bundle_dir / Path(src_rel).name)
        bundle_policy = MongrelKvPolicy(
            allowed_dir=str(bundle_dir),
            expected_base_fingerprint=bb["expected_vo_basis_sha256"],
            expected_is_oscar_rv_folded=bb["expected_is_oscar_rv_folded"],
            expected_system_prompt_sha256=bb["expected_system_prompt_sha256"],
            hmac_key=bb["hmac_key_utf8"].encode("utf-8"),
            require_manifest=True,
            require_checksum=True,
        )
        plan = resolve_request_pages(
            bundle_policy,
            mongrel_kv_page={
                "path": Path(bb["page_path"]).name,
                "expected_crc32": bb["expected_crc32"],
                "expected_sha256": bb["expected_page_sha256"],
            },
            observed_system_prompt_sha256=bb["expected_system_prompt_sha256"],
        )
        assert plan is not None
        assert plan.pages[0].sha256 == bb["expected_page_sha256"]

        sg = spec["security"]["cache_salt_golden"]
        assert (
            compute_prefix_cache_isolation_salt(
                sg["tenant_id"],
                sg["page_sha256s"],
                system_prompt_sha256=sg["system_prompt_sha256"],
                base_fingerprint=sg["base_fingerprint"],
                pos_offset=sg["pos_offset"],
            )
            == sg["expected_salt"]
        )

        # 5. All 8 negative_security vectors MUST fail closed
        for entry in spec["negative_security"]:
            eid = entry["id"]
            if eid == "corrupt_crc32":
                d = tmp_path / eid
                d.mkdir()
                shutil.copy2(conf_dir / entry["page_path"], d / "p.mkkv")
                with pytest.raises(MongrelKvSecurityError, match="CRC32"):
                    resolve_request_pages(
                        MongrelKvPolicy(allowed_dir=str(d)),
                        mongrel_kv_page={
                            "path": "p.mkkv",
                            "expected_crc32": entry["expected_crc32"],
                        },
                    )
            elif eid == "wrong_hmac_key":
                m_obj = parse_strict_json_object(
                    (conf_dir / entry["manifest_path"]).read_bytes()
                )
                with pytest.raises(MongrelKvSecurityError, match="HMAC"):
                    verify_manifest_hmac(m_obj, entry["wrong_hmac_key_utf8"])
            elif eid == "system_prompt_sha256_mismatch":
                with pytest.raises(MongrelKvSecurityError, match="system_prompt"):
                    resolve_request_pages(
                        MongrelKvPolicy(
                            allowed_dir=str(bundle_dir),
                            expected_system_prompt_sha256=entry[
                                "wrong_system_prompt_sha256"
                            ],
                        ),
                        mongrel_kv_page=Path(entry["page_path"]).name,
                    )
            elif eid == "base_fingerprint_mismatch":
                with pytest.raises(MongrelKvSecurityError, match="base_fingerprint"):
                    resolve_request_pages(
                        MongrelKvPolicy(
                            allowed_dir=str(bundle_dir),
                            expected_base_fingerprint=entry["wrong_vo_basis_sha256"],
                        ),
                        mongrel_kv_page=Path(entry["page_path"]).name,
                    )
            elif eid == "manifest_less_provenance_bypass":
                d = tmp_path / eid
                d.mkdir()
                shutil.copy2(conf_dir / entry["page_path"], d / "p.mkkv")
                with pytest.raises(MongrelKvSecurityError):
                    resolve_request_pages(
                        MongrelKvPolicy(
                            allowed_dir=str(d),
                            expected_system_prompt_sha256=entry[
                                "expected_system_prompt_sha256"
                            ],
                            expected_base_fingerprint=entry["expected_vo_basis_sha256"],
                        ),
                        mongrel_kv_page="p.mkkv",
                    )
            elif eid == "unbound_hmac_manifest":
                d = tmp_path / eid
                d.mkdir()
                shutil.copy2(conf_dir / entry["page_path"], d / "p.mkkv")
                shutil.copy2(conf_dir / entry["manifest_path"], d / "p.manifest.json")
                shutil.copy2(conf_dir / entry["raw_path"], d / "p.raw")
                with pytest.raises(MongrelKvSecurityError, match="content_hash"):
                    resolve_request_pages(
                        MongrelKvPolicy(
                            allowed_dir=str(d),
                            hmac_key=entry["hmac_key_utf8"].encode("utf-8"),
                        ),
                        mongrel_kv_page="p.mkkv",
                    )
            elif eid in ("unknown_field_manifest", "duplicate_key_manifest"):
                raw_m = (conf_dir / entry["manifest_path"]).read_bytes()
                with pytest.raises(MongrelKvSecurityError):
                    m_obj = parse_strict_json_object(raw_m)
                    verify_manifest_hmac(m_obj, entry["hmac_key_utf8"])

        # 6. Numeric parity: exact direct FP32 division Q8_0
        q8_vec = spec["numeric_parity"]["q8_0_direct_division_boundary"]
        arr = np.asarray(q8_vec["input_f32_32"], dtype=np.float32).reshape(1, 1, 32)
        got_q8 = encode_hybrid_kv_tensor(arr, kv_type=1)
        assert got_q8.hex() == q8_vec["expected_q8_0_hex"]

    def test_embedded_spec_v2_codec_and_numeric_parity(self):
        # 1. Golden HMAC vector (compact + reordered keys)
        golden_manifest = {
            "memory_id": 42,
            "revision_id": 1,
            "parent_id": None,
            "lineage_id": 7,
            "principal_scope": [100, 200],
            "policy_generation": 3,
            "transaction_generation": 9,
            "valid_from_ts": 1700000000,
            "valid_to_ts": 1800000000,
            "content_hash": "a" * 64,
            "source_byte_ranges": [[0, 12]],
            "tokenizer_fingerprint": "bolt-tok-v1",
            "token_ids": [1, 2, 3, 4],
            "byte_token_map": [[0, 0], [3, 1]],
            "embedder_fingerprint": "none",
            "representation_kind": "mongrel_kv",
            "model_fingerprint": "bolt-e4b-v1",
            "adapter_fingerprint": None,
            "layer_set": [5, 11, 17, 23],
            "shape": [4, 4, 2],
            "dtype": "mixed_v2",
            "quantization": "mixed_v2",
            "position_contract": "rope_delta",
            "payload_reference": "doc1.mkkv",
            "checksum": "b" * 64,
            "manifest_hmac_hex": "4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2",
        }
        assert (
            verify_manifest_hmac(golden_manifest, "mindfall-hmac-golden-key")
            == golden_manifest["manifest_hmac_hex"]
        )
        reordered = dict(reversed(list(golden_manifest.items())))
        assert canonical_manifest_signing_bytes(
            reordered
        ) == canonical_manifest_signing_bytes(golden_manifest)
        assert (
            verify_manifest_hmac(reordered, "mindfall-hmac-golden-key")
            == golden_manifest["manifest_hmac_hex"]
        )

        # 2. Golden spec/SECURITY.md §5 cache salt + standard escape
        got_salt = compute_prefix_cache_isolation_salt(
            "tenant-alpha",
            [
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
                "01" * 32,
            ],
            system_prompt_sha256="e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            base_fingerprint="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            pos_offset=128,
        )
        assert (
            got_salt
            == "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6"
        )
        assert (
            escape_standard_cache_salt(got_salt)
            == f"{STANDARD_SALT_ESCAPE_PREFIX}{got_salt}"
        )
        spoof_req = Req(
            rid="spoof-std",
            origin_input_text="hi",
            origin_input_ids=array("q", [1, 2]),
            sampling_params=SamplingParams(max_new_tokens=2),
            cache_salt=got_salt,
        )
        spoof_req.bind_multimodal_cache_namespace()
        assert spoof_req.cache_salt == f"standard:{got_salt}"

        # 3. Exact direct FP32 division Q8_0 boundary (q[1] == 2, not 1)
        q8_in = np.zeros((1, 1, 32), dtype=np.float32)
        q8_in[0, 0, 0] = np.float32(169.912109375)
        q8_in[0, 0, 1] = np.float32(2.0068359375)
        q8_in[0, 0, 2] = np.float32(-2.0068359375)
        assert (
            encode_hybrid_kv_tensor(q8_in, kv_type=1).hex() == "5a3d7f02fe" + "00" * 29
        )

        # 4. MKKV int8_g32 canonical rejections & subnormal clamp & relaxed odd head_dim
        k_small = np.full((1, 2, 32), np.float32(1e-7), dtype=np.float32)
        v_small = np.zeros((1, 2, 32), dtype=np.float32)
        sub_blob = encode_mongrel_kv_v1(
            scope="donor_23_only",
            quant="int8_g32",
            n_tokens=1,
            layers_kv={23: (k_small, v_small)},
        )
        sub_page = parse_mongrel_kv(sub_blob)
        assert struct.unpack_from("<H", sub_page.layers[0].k_scales_f16, 0)[0] == 0x0001

        # Mutate MKKV int8_g32: q == -128, negative scale, -0.0 scale, zero-scale nonzero-q
        base_q8 = encode_mongrel_kv_v1(
            scope="donor_23_only",
            quant="int8_g32",
            n_tokens=1,
            layers_kv={
                23: (
                    np.full((1, 2, 32), 1.0, dtype=np.float32),
                    np.full((1, 2, 32), -1.0, dtype=np.float32),
                )
            },
        )
        data_off = MONGREL_KV_HEADER_BYTES + 22
        k_scale_off = data_off + 64 + 64
        for mutator in (
            lambda b: b.__setitem__(data_off, 0x80),  # q == -128
            lambda b: b.__setitem__(
                slice(k_scale_off, k_scale_off + 2), struct.pack("<H", 0xBC00)
            ),  # -1.0 scale
            lambda b: b.__setitem__(
                slice(k_scale_off, k_scale_off + 2), struct.pack("<H", 0x8000)
            ),  # -0.0 scale
            lambda b: b.__setitem__(
                slice(k_scale_off, k_scale_off + 2), struct.pack("<H", 0x0000)
            ),  # 0 scale + nonzero q
        ):
            bad = bytearray(base_q8)
            mutator(bad)
            with pytest.raises(MongrelKvCodecError):
                parse_mongrel_kv(bytes(bad))

        # Relaxed odd head_dim=33 BF16 succeeds when strict_bolt_geometry=False
        odd_k = np.full((1, 2, 33), 0.5, dtype=np.float32)
        odd_v = np.full((1, 2, 33), -0.5, dtype=np.float32)
        odd_blob = encode_mongrel_kv_v1(
            scope="donor_23_only",
            quant="bf16",
            n_tokens=1,
            layers_kv={23: (odd_k, odd_v)},
            strict_bolt_geometry=False,
        )
        odd_page = parse_mongrel_kv(odd_blob, strict_bolt_geometry=False)
        assert odd_page.layers[0].head_dim == 33

        # 5. MHSP prefix_token_sha256 mismatch & MTP PRESENCE_INDEXER rejection
        mhsp = _make_sample_mhsp()
        mhsp_raw = bytearray(encode_mhsp_page(mhsp, recurrent_quant="fp32"))
        mhsp_bad_sha = bytearray(mhsp_raw)
        mhsp_bad_sha[120] ^= 0xFF
        with pytest.raises(MongrelKvCodecError, match="prefix_token_sha256"):
            decode_mhsp_page(bytes(mhsp_bad_sha))
        # MTP row (row index 2) setting PRESENCE_INDEXER bit fails closed
        mtp_row_off = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES + 2 * 16
        mhsp_bad_mtp = bytearray(mhsp_raw)
        mhsp_bad_mtp[mtp_row_off + 3] = MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER
        with pytest.raises(MongrelKvCodecError, match="MTP"):
            decode_mhsp_page(bytes(mhsp_bad_mtp))
        # QSA row with PRESENCE_INDEXER and header.idx_hd == 0 fails closed (both decode & encode)
        mhsp_zero_idx = Qwen4StatePage(
            envelope=mhsp.envelope,
            header=msgspec.structs.replace(mhsp.header, idx_hd=0),
            layers=tuple(
                msgspec.structs.replace(
                    layer,
                    indexer_ring=np.zeros((0,), dtype=np.float32)
                    if layer.indexer_ring is not None
                    else None,
                    indexer_pooled_keys=np.zeros((0,), dtype=np.float32)
                    if layer.indexer_pooled_keys is not None
                    else None,
                )
                for layer in mhsp.layers
            ),
            ple_conv=mhsp.ple_conv,
            tok_hist=mhsp.tok_hist,
            last_h_nextn=mhsp.last_h_nextn,
            sha256="",
            crc32=0,
        )
        with pytest.raises(MongrelKvCodecError, match="idx_hd"):
            encode_mhsp_page(mhsp_zero_idx, recurrent_quant="fp32")
        # Wire blob with idx_hd=0 and PRESENCE_INDEXER set (truncated indexer section to 0 bytes)
        mhsp_bad_idx_hdr = bytearray(mhsp_raw)
        struct.pack_into("<I", mhsp_bad_idx_hdr, HYBRID_ENVELOPE_BYTES + 24, 0)
        # Recompute exact payload after dropping the zero-width indexer bytes so length matches
        qsa_idx_bytes = (
            (MHSP_INDEXER_RING_ENTRIES + mhsp.layers[0].row.n_pool)
            * mhsp.header.idx_hd
            * 4
        )
        kv_bytes = mhsp.header.kv_tensor_bytes(mhsp.envelope.n_pos)
        idx_off = (
            HYBRID_ENVELOPE_BYTES
            + MHSP_FIXED_HEADER_BYTES
            + len(mhsp.layers) * 16
            + 2 * (2 * kv_bytes)
        )
        mhsp_zero_wire = bytearray(
            mhsp_bad_idx_hdr[:idx_off] + mhsp_bad_idx_hdr[idx_off + qsa_idx_bytes :]
        )
        struct.pack_into(
            "<I",
            mhsp_zero_wire,
            12,
            len(mhsp_zero_wire) - (HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES),
        )
        with pytest.raises(MongrelKvCodecError, match="idx_hd"):
            decode_mhsp_page(bytes(mhsp_zero_wire))

        # 6. CHSP ssm_inner_size mismatch, invalid layer_pattern 'X', NUL position_contract
        chsp = _make_sample_chsp()
        chsp_raw = bytearray(encode_chsp_page(chsp, recurrent_quant="fp32"))
        chsp_bad_inner = bytearray(chsp_raw)
        struct.pack_into("<I", chsp_bad_inner, HYBRID_ENVELOPE_BYTES + 32, 32)
        with pytest.raises(MongrelKvCodecError, match="ssm_inner_size"):
            decode_chsp_page(bytes(chsp_bad_inner))
        chsp_bad_pat = bytearray(chsp_raw)
        chsp_bad_pat[
            HYBRID_ENVELOPE_BYTES + 58 + len(chsp.header.position_contract)
        ] = ord("X")
        with pytest.raises(MongrelKvCodecError, match="layer_pattern"):
            decode_chsp_page(bytes(chsp_bad_pat))
        chsp_bad_nul = bytearray(chsp_raw)
        chsp_bad_nul[HYBRID_ENVELOPE_BYTES + 58] = 0
        with pytest.raises(MongrelKvCodecError, match="position_contract"):
            decode_chsp_page(bytes(chsp_bad_nul))

        # 7. RoPE negative delta, > 2^53-1 fail-closed, ext_factor != 0, NoPE validates params
        k_rope = np.ones((2, 1, 64), dtype=np.float32)
        p_neox = RoPELayerParams(rope_dim=32, rope_base=10000.0, proportional=False)
        k_fwd = rebase_rope_keys_f32(k_rope, delta_pos=16, params=p_neox)
        k_back = rebase_rope_keys_f32(k_fwd, delta_pos=-16, params=p_neox)
        np.testing.assert_allclose(k_back, k_rope, atol=1e-5)
        with pytest.raises(MongrelKvInjectionError, match="2\\^53|FP64"):
            rebase_rope_keys_f32(k_rope, delta_pos=1 << 53, params=p_neox)
        with pytest.raises(MongrelKvInjectionError, match="ext_factor"):
            rebase_rope_keys_f32(
                k_rope,
                delta_pos=4,
                params=RoPELayerParams(
                    rope_dim=32, rope_base=10000.0, proportional=False, ext_factor=1.0
                ),
            )
        # Pure NoPE (rope_dim=0) still validates invalid rope_base & post-RoPE K-norm!
        with pytest.raises(MongrelKvInjectionError, match="rope_base"):
            rebase_rope_keys_f32(
                k_rope,
                delta_pos=0,
                params=RoPELayerParams(rope_dim=0, rope_base=0.5),
            )
        with pytest.raises(MongrelKvInjectionError, match="K-norm"):
            rebase_rope_keys_f32(
                k_rope,
                delta_pos=4,
                params=RoPELayerParams(
                    rope_dim=0, rope_base=10000.0, has_k_norm_after_rope=True
                ),
            )

    def test_mkkv_v1_v2_extract_inject_roundtrip_and_captured_token_origin(
        self, tmp_path: Path, published_test_runtime
    ):
        # 1. Extract & re-inject Bolt E4B fa_5_11_17_23 v2 (l23q8_restq4) + fa_plus_22 v1 bf16 on SWAKVPool
        full_layers = [5, 11, 17, 23]
        swa_layers = [i for i in range(24) if i not in full_layers]
        swa_pool = SWAKVPool(
            size=32,
            size_swa=32,
            page_size=1,
            dtype=torch.float32,
            head_num=BOLT_E4B_KV_HEADS,
            head_dim=512,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=full_layers,
            device="cpu",
            swa_kv_pool_kwargs={
                "page_size": 1,
                "enable_memory_saver": False,
                "device": "cpu",
                "head_num": BOLT_E4B_KV_HEADS,
                "head_dim": 256,
                "allocation_label": "SWA",
            },
        )
        mapping = torch.arange(34, dtype=torch.int64)
        mapping[-1] = -1
        swa_pool.register_mapping(mapping)
        req_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        src_kv = _make_bolt_fa4_layers(n_tokens=4, head_dim=512, seed=91)
        src_kv[22] = (
            np.random.default_rng(92)
            .normal(0.0, 0.5, size=(4, 2, 256))
            .astype(np.float32),
            np.random.default_rng(93)
            .normal(0.0, 0.5, size=(4, 2, 256))
            .astype(np.float32),
        )
        src_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        dst_slots = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        for lid, (k_arr, v_arr) in src_kv.items():
            k_buf = swa_pool.get_key_buffer(lid)
            v_buf = swa_pool.get_value_buffer(lid)
            k_buf[src_slots] = torch.from_numpy(k_arr)
            v_buf[src_slots] = torch.from_numpy(v_arr)

        # Extract sparse global-only v2 l23q8_restq4 -> inject -> verify exact dequant match
        blob_v2, page_v2 = extract_mkkv_from_kv_pool(
            token_to_kv_pool=swa_pool,
            slot_indices=src_slots,
            scope="fa_5_11_17_23",
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        assert page_v2.version == 2
        assert page_v2.layer_quants == BOLT_E4B_L23Q8_RESTQ4_QUANTS
        inject_mkkv_into_kv_pool(
            page_v2,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=1,
            slot_indices=dst_slots,
        )
        for layer in page_v2.layers:
            k_exp, v_exp = dequantize_mkkv_layer(layer, 4, BOLT_E4B_KV_HEADS)
            np.testing.assert_allclose(
                swa_pool.get_key_buffer(layer.layer_id)[dst_slots].numpy(),
                k_exp,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                swa_pool.get_value_buffer(layer.layer_id)[dst_slots].numpy(),
                v_exp,
                atol=1e-6,
            )

        # Extract fa_plus_22 v1 bf16 (includes local SWA layer 22!) -> inject -> verify
        blob_22, page_22 = extract_mkkv_from_kv_pool(
            token_to_kv_pool=swa_pool,
            slot_indices=src_slots,
            scope="fa_plus_22",
            quant="bf16",
            strict_bolt_geometry=True,
        )
        assert page_22.layer_ids == (5, 11, 17, 22, 23)
        inject_mkkv_into_kv_pool(
            page_22,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=2,
            slot_indices=dst_slots,
        )
        k22_exp, _ = dequantize_mkkv_layer(page_22.layers[3], 4, BOLT_E4B_KV_HEADS)
        np.testing.assert_allclose(
            swa_pool.get_key_buffer(22)[dst_slots].numpy(), k22_exp, atol=1e-6
        )

        # 2. captured_token_origin (P_orig > 0) RoPE rebasing through resolve_request_pages + apply_mongrel_kv_plan
        p_orig_file = tmp_path / "p_orig.mkkv"
        p_orig_file.write_bytes(blob_v2)
        # Manifest declares captured_token_origin=4 -> injecting at pos_offset=0 rotates by delta=-4!
        (tmp_path / "p_orig.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    captured_token_origin=4,
                    layer_set=[5, 11, 17, 23],
                    shape=[4, 4, 2],
                    dtype="mixed_v2",
                    quantization="mixed_v2",
                )
            )
        )
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        plan_neg = resolve_request_pages(policy, mongrel_kv_page="p_orig.mkkv")
        assert plan_neg is not None
        assert plan_neg.pages[0].captured_token_origin == 4
        rope_map = {
            lid: RoPELayerParams(
                rope_dim=128, rope_base=1000000.0, proportional=True, is_neox_style=True
            )
            for lid in full_layers
        }
        apply_mongrel_kv_plan(
            plan_neg,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=3,
            slot_indices=dst_slots,
            policy=policy,
            rope_params_by_layer=rope_map,
        )
        k23_raw, _ = dequantize_mkkv_layer(page_v2.layers[3], 4, BOLT_E4B_KV_HEADS)
        k23_rot_neg4 = rebase_rope_keys_f32(k23_raw, delta_pos=-4, params=rope_map[23])
        np.testing.assert_allclose(
            swa_pool.get_key_buffer(23)[dst_slots].numpy(), k23_rot_neg4, atol=1e-5
        )

        # 3. Multi-page MKKV with mismatched layer scopes fails atomically in Phase 1
        p_donor = tmp_path / "donor23.mkkv"
        p_donor.write_bytes(
            encode_mongrel_kv_v1(
                scope="donor_23_only",
                quant="bf16",
                n_tokens=2,
                layers_kv={23: (src_kv[23][0][:2], src_kv[23][1][:2])},
            )
        )
        p_fa4 = tmp_path / "fa4.mkkv"
        p_fa4.write_bytes(blob_v2)
        plan_mix = resolve_request_pages(
            policy, mongrel_kv_pages=["fa4.mkkv", "donor23.mkkv"]
        )
        assert plan_mix is not None
        with pytest.raises(MongrelKvInjectionError, match="incompatible layer scopes"):
            apply_mongrel_kv_plan(
                plan_mix,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=3,
                slot_indices=torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.int64),
                policy=policy,
                rope_params_by_layer=rope_map,
            )

    def test_chsp_v1_v2_extract_inject_roundtrip_and_replayssm_scrub(
        self, tmp_path: Path, published_test_runtime
    ):
        for kv_type in (CHSP_KV_TYPE_F16, CHSP_KV_TYPE_Q8_0):
            for rq in ("fp32", "int8_g32", "bf16"):
                src_page = _make_sample_chsp(kv_type=kv_type, head_dim=64, n_pos=4)
                h = src_page.header
                req_pool = _make_hybrid_req_pool(
                    num_slots=8,
                    row_width=32,
                    mamba_layers=[0, 1],
                    conv_dim=h.conv_dim,
                    conv_kernel=h.ssm_conv_kernel,
                    ssm_n_heads=h.ssm_n_heads,
                    ssm_head_dim=h.ssm_head_dim,
                    ssm_state_size=h.ssm_state_size,
                )
                kv_pool = HybridLinearKVPool(
                    size=32,
                    dtype=torch.float32,
                    page_size=1,
                    head_num=h.n_kv_heads,
                    head_dim=h.head_dim,
                    full_attention_layer_ids=[2],
                    device="cpu",
                    mamba_pool=req_pool.mamba_pool,
                )
                slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
                raw_in = encode_chsp_page(src_page, recurrent_quant=rq)
                dec_in = decode_chsp_page(raw_in)
                inject_chsp_into_pools(
                    dec_in,
                    token_to_kv_pool=kv_pool,
                    req_to_token_pool=req_pool,
                    req_pool_idx=1,
                    slot_indices=slots,
                    mamba_slot_idx=1,
                )
                ext_blob, ext_page = extract_chsp_from_pools(
                    token_to_kv_pool=kv_pool,
                    req_to_token_pool=req_pool,
                    slot_indices=slots,
                    mamba_slot_idx=1,
                    last_hidden=dec_in.last_hidden,
                    tmax=dec_in.envelope.tmax,
                    model_fingerprint=dec_in.envelope.model_fingerprint,
                    tokenizer_fingerprint=dec_in.envelope.tokenizer_fingerprint,
                    adapter_fingerprint=dec_in.envelope.adapter_fingerprint,
                    prefix_token_sha256=dec_in.envelope.prefix_token_sha256,
                    n_heads=h.n_heads,
                    ssm_n_groups=h.ssm_n_groups,
                    ssm_conv_kernel=h.ssm_conv_kernel,
                    rope_dim=h.rope_dim,
                    kv_type=kv_type,
                    recurrent_quant=rq,
                    position_contract=h.position_contract,
                    layer_pattern=h.layer_pattern,
                )
                assert ext_page.envelope.recurrent_quant == rq
                assert ext_page.header.layer_pattern == h.layer_pattern
                for i in range(h.n_mamba):
                    np.testing.assert_allclose(
                        ext_page.mamba_layers[i].conv_state,
                        dec_in.mamba_layers[i].conv_state,
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        ext_page.mamba_layers[i].ssm_state,
                        dec_in.mamba_layers[i].ssm_state,
                        atol=1e-5 if rq != "int8_g32" else 0.05,
                    )
                k_orig = dequantize_hybrid_kv_tensor(
                    dec_in.attn_layers[0].k_bytes,
                    kv_type=kv_type,
                    n_pos=4,
                    n_kv_heads=h.n_kv_heads,
                    head_dim=h.head_dim,
                )
                k_ext = dequantize_hybrid_kv_tensor(
                    ext_page.attn_layers[0].k_bytes,
                    kv_type=kv_type,
                    n_pos=4,
                    n_kv_heads=h.n_kv_heads,
                    head_dim=h.head_dim,
                )
                np.testing.assert_allclose(
                    k_ext, k_orig, atol=1e-4 if kv_type == CHSP_KV_TYPE_F16 else 0.02
                )
                # Scrub clears slot completely
                scrub_injected_hybrid_slot(
                    req_to_token_pool=req_pool,
                    mamba_slot_idx=1,
                    token_to_kv_pool=kv_pool,
                    req_pool_idx=1,
                )
                assert (
                    float(req_pool.mamba_pool.mamba_cache.temporal[:, 1].abs().sum())
                    == 0.0
                )

        # Hybrid manifest with captured_token_origin != 0 fails closed
        chsp_p = tmp_path / "c.chsp"
        chsp_p.write_bytes(
            encode_chsp_page(_make_sample_chsp(), recurrent_quant="int8_g32")
        )
        (tmp_path / "c.manifest.json").write_text(
            json.dumps(
                _make_canonical_manifest(
                    representation_kind="cascade_hybrid_state",
                    captured_token_origin=8,
                )
            )
        )
        with pytest.raises(MongrelKvSecurityError, match="captured_token_origin"):
            resolve_request_pages(
                MongrelKvPolicy(allowed_dir=str(tmp_path)), mongrel_kv_page="c.chsp"
            )

    def test_mhsp_v1_v2_extract_inject_roundtrip_with_qsa_ring_wrap_and_ple(
        self, published_test_runtime
    ):
        # n_pos = 70 (> 64) exercises QSA indexer ring wraparound + compressed-K + PLE ShortConv + NGram!
        n_pos = 70
        for kv_type in (MHSP_KV_TYPE_F16, MHSP_KV_TYPE_Q8_0):
            for rq in ("fp32", "int8_g32", "bf16"):
                src_page = _make_sample_mhsp(kv_type=kv_type, head_dim=64, n_pos=n_pos)
                # Drop MTP row for clean 2-layer extract roundtrip comparison
                h_no_mtp = Qwen4Header(
                    hidden=src_page.header.hidden,
                    n_layers=src_page.header.n_layers,
                    n_qsa=src_page.header.n_qsa,
                    n_gdn=src_page.header.n_gdn,
                    n_kv_heads=src_page.header.n_kv_heads,
                    head_dim=src_page.header.head_dim,
                    idx_hd=src_page.header.idx_hd,
                    idx_kpool=src_page.header.idx_kpool,
                    ple_index=src_page.header.ple_index,
                    hc=src_page.header.hc,
                    gdn_nk=src_page.header.gdn_nk,
                    gdn_nv=src_page.header.gdn_nv,
                    gdn_dk=src_page.header.gdn_dk,
                    gdn_dv=src_page.header.gdn_dv,
                    gdn_dconv=src_page.header.gdn_dconv,
                    ple_conv_k=src_page.header.ple_conv_k,
                    ple_ngram=src_page.header.ple_ngram,
                    vocab=src_page.header.vocab,
                    kv_type=kv_type,
                    has_mtp=0,
                    enable_thinking=0,
                    reserved=0,
                )
                page_in = Qwen4StatePage(
                    envelope=src_page.envelope,
                    header=h_no_mtp,
                    layers=src_page.layers[:2],
                    ple_conv=src_page.ple_conv,
                    tok_hist=src_page.tok_hist,
                    last_h_nextn=src_page.last_h_nextn,
                    sha256="",
                    crc32=0,
                )
                dec_in = decode_mhsp_page(encode_mhsp_page(page_in, recurrent_quant=rq))
                h = dec_in.header
                req_pool = _make_hybrid_req_pool(
                    num_slots=8,
                    row_width=128,
                    mamba_layers=[1],
                    conv_dim=h.gdn_c,
                    conv_kernel=h.gdn_dconv,
                    ssm_n_heads=h.gdn_nv,
                    ssm_head_dim=h.gdn_dv,
                    ssm_state_size=h.gdn_dk,
                    short_conv_layer_ids=[h.ple_index],
                    short_conv_state_shape=(
                        h.hc * h.hidden,
                        (h.ple_conv_k - 1) * h.ple_ngram,
                    ),
                    ngram_context_len=h.ple_ngram - 1,
                )
                qsa_pool = QSATokenToKVPool(
                    size=128,
                    dtype=torch.float32,
                    page_size=4,
                    head_num=h.n_kv_heads,
                    head_dim=h.head_dim,
                    full_attention_layer_ids=[0],
                    device="cpu",
                    mamba_pool=req_pool.mamba_pool,
                    qsa_index_kv_heads=1,
                    qsa_index_head_dim=h.idx_hd,
                    qsa_compress_ratio=h.idx_kpool,
                    qsa_token_topk=16,
                    num_request_slots=8,
                )
                # Aligned physical slots starting at 4 (page_size=4, ratio=4 -> slots 4..73)
                slots = torch.arange(4, 4 + n_pos, dtype=torch.int64)
                inject_mhsp_into_pools(
                    dec_in,
                    token_to_kv_pool=qsa_pool,
                    req_to_token_pool=req_pool,
                    req_pool_idx=2,
                    slot_indices=slots,
                    mamba_slot_idx=1,
                    qsa_req_pool_idx=2,
                )
                # Verify MRoPE ring positions populated for active wrapped window [70 - ring_size, 70)
                r_sz = qsa_pool.qsa_ring_size
                r_base = 2 * r_sz
                for p in range(n_pos - r_sz, n_pos):
                    assert qsa_pool.qsa_rope_position_buffer[
                        r_base + (p % r_sz)
                    ].tolist() == [p, p, p]

                ext_blob, ext_page = extract_mhsp_from_pools(
                    token_to_kv_pool=qsa_pool,
                    req_to_token_pool=req_pool,
                    slot_indices=slots,
                    mamba_slot_idx=1,
                    qsa_req_pool_idx=2,
                    tok_hist=dec_in.tok_hist,
                    last_h_nextn=dec_in.last_h_nextn,
                    tmax=dec_in.envelope.tmax,
                    vocab=h.vocab,
                    model_fingerprint=dec_in.envelope.model_fingerprint,
                    tokenizer_fingerprint=dec_in.envelope.tokenizer_fingerprint,
                    adapter_fingerprint=dec_in.envelope.adapter_fingerprint,
                    hidden=h.hidden,
                    hc=h.hc,
                    ple_index=h.ple_index,
                    ple_conv_k=h.ple_conv_k,
                    ple_ngram=h.ple_ngram,
                    gdn_nk=h.gdn_nk,
                    gdn_dconv=h.gdn_dconv,
                    kv_type=kv_type,
                    recurrent_quant=rq,
                )
                assert ext_page.envelope.recurrent_quant == rq
                assert (
                    ext_page.envelope.prefix_token_sha256
                    == dec_in.envelope.prefix_token_sha256
                )
                np.testing.assert_allclose(
                    ext_page.ple_conv, dec_in.ple_conv, atol=1e-6
                )
                np.testing.assert_allclose(
                    ext_page.layers[1].gdn_conv_state,
                    dec_in.layers[1].gdn_conv_state,
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    ext_page.layers[1].gdn_state,
                    dec_in.layers[1].gdn_state,
                    atol=1e-5 if rq != "int8_g32" else 0.05,
                )
                # Compressed pooled keys match (within BF16 pool storage precision)
                np.testing.assert_allclose(
                    ext_page.layers[0].indexer_pooled_keys,
                    dec_in.layers[0].indexer_pooled_keys,
                    atol=1e-2,
                )
                # Active ring positions in [n_pos - ring_size, n_pos) round-trip cleanly!
                ext_ring = ext_page.layers[0].indexer_ring.reshape(64, h.idx_hd)
                in_ring = dec_in.layers[0].indexer_ring.reshape(64, h.idx_hd)
                for p in range(n_pos - r_sz, n_pos):
                    np.testing.assert_allclose(
                        ext_ring[p & 63], in_ring[p & 63], atol=1e-2
                    )
                # Tampering NGramPool fails closed on extraction!
                req_pool.ngram_pool.context[1, 0] = 99
                with pytest.raises(MongrelKvInjectionError, match="NGramPool"):
                    extract_mhsp_from_pools(
                        token_to_kv_pool=qsa_pool,
                        req_to_token_pool=req_pool,
                        slot_indices=slots,
                        mamba_slot_idx=1,
                        qsa_req_pool_idx=2,
                        tok_hist=dec_in.tok_hist,
                        last_h_nextn=dec_in.last_h_nextn,
                        tmax=dec_in.envelope.tmax,
                        vocab=h.vocab,
                        model_fingerprint=dec_in.envelope.model_fingerprint,
                        tokenizer_fingerprint=dec_in.envelope.tokenizer_fingerprint,
                        hidden=h.hidden,
                        hc=h.hc,
                        ple_index=h.ple_index,
                        ple_conv_k=h.ple_conv_k,
                        ple_ngram=h.ple_ngram,
                        gdn_nk=h.gdn_nk,
                        gdn_dconv=h.gdn_dconv,
                        kv_type=kv_type,
                        recurrent_quant=rq,
                    )

    def test_hmac_confinement_identity_separation_thinking_multimodal_spec_and_model_info(
        self, tmp_path: Path, monkeypatch
    ):
        pages_dir = tmp_path / "pages"
        pages_dir.mkdir()
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=123),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        raw_doc = b"grounded source document"
        (pages_dir / "p.mkkv").write_bytes(blob)
        (pages_dir / "p.raw").write_bytes(raw_doc)

        # 1. HMAC key file: 0600 passes, 0644 fails, symlink fails, mutual exclusion fails, repr redacts!
        key_file = tmp_path / "hmac.key"
        key_file.write_bytes(b"super-secret-hmac-key\n")
        os.chmod(key_file, 0o644)
        with pytest.raises(MongrelKvSecurityError, match="0600"):
            MongrelKvPolicy.from_server_args(
                ServerArgs(
                    model_path="dummy",
                    enable_mongrel_kv_dir=str(pages_dir),
                    mongrel_kv_hmac_key_file=str(key_file),
                )
            )
        os.chmod(key_file, 0o600)
        key_link = tmp_path / "hmac_link.key"
        key_link.symlink_to(key_file)
        with pytest.raises(MongrelKvSecurityError, match="symlink"):
            MongrelKvPolicy.from_server_args(
                ServerArgs(
                    model_path="dummy",
                    enable_mongrel_kv_dir=str(pages_dir),
                    mongrel_kv_hmac_key_file=str(key_link),
                )
            )
        monkeypatch.setenv("TEST_MONGREL_HMAC_KEY", "super-secret-hmac-key")
        with pytest.raises(MongrelKvSecurityError, match="at most one"):
            MongrelKvPolicy.from_server_args(
                ServerArgs(
                    model_path="dummy",
                    enable_mongrel_kv_dir=str(pages_dir),
                    mongrel_kv_hmac_key_file=str(key_file),
                    mongrel_kv_hmac_key_env="TEST_MONGREL_HMAC_KEY",
                )
            )
        pol_file = MongrelKvPolicy.from_server_args(
            ServerArgs(
                model_path="dummy",
                enable_mongrel_kv_dir=str(pages_dir),
                mongrel_kv_hmac_key_file=str(key_file),
            )
        )
        assert pol_file is not None
        assert "super-secret-hmac-key" not in repr(pol_file)
        assert "<redacted>" in repr(pol_file)

        # Signed manifest with bound .raw + checksum succeeds
        vo_sha = "d" * 64
        good_m = _make_canonical_manifest(
            content_hash=compute_sha256_hex(raw_doc),
            checksum=compute_combined_page_checksum(raw_doc, blob),
            model_fingerprint="e" * 64,
            layer_set=[5, 11, 17, 23],
            shape=[4, 2, 2],
            dtype="mixed_v2",
            quantization="mixed_v2",
            base_fingerprint={
                "schema": "mindfall.base_vo_fingerprint.v2",
                "vo_basis_sha256": vo_sha,
                "is_oscar_rv_folded": True,
            },
            hmac_key=b"super-secret-hmac-key",
        )
        (pages_dir / "p.manifest.json").write_text(json.dumps(good_m))
        assert resolve_request_pages(pol_file, mongrel_kv_page="p.mkkv") is not None

        # Unbound HMAC manifest (empty content_hash / checksum) MUST fail closed!
        unbound_m = _make_canonical_manifest(
            content_hash="", checksum="", hmac_key=b"super-secret-hmac-key"
        )
        (pages_dir / "p.manifest.json").write_text(json.dumps(unbound_m))
        with pytest.raises(MongrelKvSecurityError, match="content_hash"):
            resolve_request_pages(pol_file, mongrel_kv_page="p.mkkv")

        # Duplicate JSON key fails closed
        (pages_dir / "p.manifest.json").write_text(
            '{"memory_id":1,"memory_id":2}', encoding="utf-8"
        )
        with pytest.raises(MongrelKvSecurityError, match="Duplicate"):
            resolve_request_pages(pol_file, mongrel_kv_page="p.mkkv")

        # Unknown top-level alias fails closed
        bad_alias = dict(good_m)
        bad_alias["vo_basis_sha256"] = vo_sha
        (pages_dir / "p.manifest.json").write_text(json.dumps(bad_alias))
        with pytest.raises(MongrelKvSecurityError, match="unknown"):
            resolve_request_pages(pol_file, mongrel_kv_page="p.mkkv")

        # 2. Strict identity separation: expected_base_fingerprint NEVER falls back to model_fingerprint!
        no_bfp_m = _make_canonical_manifest(
            content_hash=compute_sha256_hex(raw_doc),
            checksum=compute_combined_page_checksum(raw_doc, blob),
            model_fingerprint=vo_sha,  # matches vo_sha, but base_fingerprint is ABSENT!
            layer_set=[5, 11, 17, 23],
            shape=[4, 2, 2],
            dtype="mixed_v2",
            quantization="mixed_v2",
        )
        (pages_dir / "p.manifest.json").write_text(json.dumps(no_bfp_m))
        # Even if a directory-wide mindfall_base_fingerprint.json sits in allowed_dir, MUST fail closed!
        (pages_dir / BASE_FINGERPRINT_FILENAME).write_text(
            json.dumps(
                {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": vo_sha,
                    "is_oscar_rv_folded": True,
                }
            )
        )
        with pytest.raises(MongrelKvSecurityError, match="base_fingerprint"):
            resolve_request_pages(
                MongrelKvPolicy(
                    allowed_dir=str(pages_dir),
                    expected_base_fingerprint=vo_sha,
                    expected_is_oscar_rv_folded=True,
                ),
                mongrel_kv_page="p.mkkv",
            )

        # 3. Thinking / reasoning / multimodal / speculative decoding fail closed
        validate_mongrel_kv_request_constraints(
            has_multimodal=False,
            chat_template_kwargs={"enable_thinking": False},
            reasoning_effort="none",
            thinking={"type": "disabled"},
            require_reasoning=False,
            speculative_algorithm=None,
        )
        for bad_kwargs in (
            {"has_multimodal": True},
            {"require_reasoning": True},
            {"reasoning_effort": "high"},
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            {"thinking": {"type": "adaptive"}},
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"chat_template_kwargs": {"thinking_budget": 256}},
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            {"speculative_algorithm": "EAGLE"},
        ):
            with pytest.raises((MongrelKvSecurityError, MongrelKvInjectionError)):
                validate_mongrel_kv_request_constraints(**bad_kwargs)

        # ModelRunner rejects is_draft_worker=True with pending MongrelKV injection!
        draft_runner = SimpleNamespace(
            is_draft_worker=True,
            mongrel_kv_policy=pol_file,
        )
        with pytest.raises(MongrelKvInjectionError, match="draft"):
            ModelRunner._apply_mongrel_kv_injections(
                draft_runner, SimpleNamespace(mongrel_kv_injections=(object(),))
            )

        # 4. /model_info capability reporting (absent when disabled, dynamic per family when enabled!)
        from sglang.srt.entrypoints.server_utils import build_model_info_fields

        for mtype, extra_cfg, exp_fmts, exp_full, exp_mamba, exp_sc in (
            (
                "gemma4",
                {
                    "layer_types": ["sliding_attention"] * 5
                    + ["full_attention"]
                    + ["sliding_attention"] * 5
                    + ["full_attention"]
                    + ["sliding_attention"] * 5
                    + ["full_attention"]
                    + ["sliding_attention"] * 5
                    + ["full_attention"]
                    + ["full_attention"] * 2,
                    "num_kv_shared_layers": 2,
                },
                ["mkkv"],
                [5, 11, 17, 23],
                [],
                [],
            ),
            (
                "nemotron_h",
                {"hybrid_override_pattern": "M-M*-E"},
                ["chsp"],
                [3],
                [0, 2],
                [],
            ),
            (
                "qwen4_exp_text",
                {
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "qwen_sparse_attention",
                        "indexed_attention",
                    ],
                    "ple_layer_ids": [1, 2],
                },
                ["mhsp"],
                [2, 3],
                [0, 1],
                [0, 1],
            ),
        ):
            fake_mc = SimpleNamespace(
                is_multimodal=False,
                is_image_understandable_model=False,
                is_audio_understandable_model=False,
                hf_config=SimpleNamespace(model_type=mtype, architectures=[]),
                hf_text_config=SimpleNamespace(model_type=mtype, **extra_cfg),
                embedding_model_spec=None,
            )
            sa_off = ServerArgs(model_path="dummy")
            info_off = build_model_info_fields(fake_mc, sa_off)
            assert "mongrel_kv" not in info_off

            sa_on = ServerArgs(
                model_path="dummy",
                enable_mongrel_kv_dir=str(pages_dir),
                mongrel_kv_hmac_key_file=str(key_file),
                mongrel_kv_require_manifest=True,
            )
            info_on = build_model_info_fields(fake_mc, sa_on)
            mk_info = info_on["mongrel_kv"]
            assert mk_info["enabled"] is True
            assert mk_info["supported_formats"] == exp_fmts
            assert mk_info["full_attention_layer_ids"] == exp_full
            assert mk_info["mamba_layer_ids"] == exp_mamba
            assert mk_info["short_conv_layer_ids"] == exp_sc
            assert mk_info["hmac_required"] is True
            assert mk_info["require_manifest"] is True
            assert str(pages_dir) not in json.dumps(mk_info)
            assert str(key_file) not in json.dumps(mk_info)

            # Auto-loaded mindfall_base_fingerprint.json in model_path sets base_fingerprint_configured
            model_dir = tmp_path / f"model_fp_{mtype}"
            model_dir.mkdir()
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": "mindfall.base_vo_fingerprint.v1",
                        "vo_basis_sha256": vo_sha,
                        "is_oscar_rv_folded": False,
                    }
                )
            )
            sa_auto_fp = ServerArgs(
                model_path=str(model_dir),
                enable_mongrel_kv_dir=str(pages_dir),
            )
            info_auto_fp = build_model_info_fields(fake_mc, sa_auto_fp)
            assert info_auto_fp["mongrel_kv"]["base_fingerprint_configured"] is True
            assert str(model_dir) not in json.dumps(info_auto_fp["mongrel_kv"])

            # Speculative decoding blocks supported_formats dynamically
            sa_spec = ServerArgs(
                model_path="dummy",
                enable_mongrel_kv_dir=str(pages_dir),
                speculative_algorithm="EAGLE",
            )
            info_spec = build_model_info_fields(fake_mc, sa_spec)
            assert info_spec["mongrel_kv"]["speculative_decoding_blocked"] is True
            assert info_spec["mongrel_kv"]["supported_formats"] == []

        # 5. Single-rank pool extractors fail closed when tp_size != 1
        with pytest.raises(MongrelKvInjectionError, match="tp_size == 1"):
            extract_mkkv_from_kv_pool(
                token_to_kv_pool=None,
                slot_indices=torch.tensor([1], dtype=torch.int64),
                quant="bf16",
                tp_size=2,
            )
        with pytest.raises(MongrelKvInjectionError, match="tp_size == 1"):
            extract_chsp_from_pools(
                token_to_kv_pool=None,
                req_to_token_pool=None,
                slot_indices=torch.tensor([1], dtype=torch.int64),
                mamba_slot_idx=1,
                last_hidden=np.zeros((8,), dtype=np.float32),
                tmax=8,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                n_heads=1,
                ssm_n_groups=1,
                ssm_conv_kernel=4,
                tp_size=2,
            )
        with pytest.raises(MongrelKvInjectionError, match="tp_size == 1"):
            extract_mhsp_from_pools(
                token_to_kv_pool=None,
                req_to_token_pool=None,
                slot_indices=torch.tensor([1], dtype=torch.int64),
                mamba_slot_idx=1,
                qsa_req_pool_idx=1,
                tok_hist=[1],
                last_h_nextn=np.zeros((8,), dtype=np.float32),
                tmax=8,
                vocab=128,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                hidden=8,
                hc=1,
                ple_index=0,
                ple_conv_k=2,
                ple_ngram=2,
                gdn_nk=1,
                gdn_dconv=4,
                tp_size=2,
            )

    def test_pr_review_rope_vlm_nemotron_qwen4_reasoning_effort_and_batch_validation(
        self,
    ):
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.layers.rotary_embedding.rope_variant import (
            Gemma4RotaryEmbedding,
        )

        # 1. Gemma4ForConditionalGeneration-style VLM: language_model in _modules,
        #    .model exposed only as a @property (not in _modules).
        class _FakeGemma4Attn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rotary_emb = Gemma4RotaryEmbedding(
                    head_size=512,
                    rotary_dim=128,
                    max_position_embeddings=2048,
                    base=1000000.0,
                    is_neox_style=True,
                    dtype=torch.float32,
                )

        class _FakeGemma4Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _FakeGemma4Attn()

        class _FakeGemma4TextModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_FakeGemma4Layer()])

        class _FakeGemma4VLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = _FakeGemma4TextModel()

            @property
            def model(self):
                return self.language_model

        g4_vlm = _FakeGemma4VLM()
        assert "model" not in g4_vlm._modules
        g4_params = extract_rope_params_from_model(g4_vlm)
        assert 0 in g4_params
        assert g4_params[0].proportional is True
        assert g4_params[0].rope_dim == 128
        assert g4_params[0].rope_base == 1000000.0

        # 2. NemotronH-style attention on .mixer (pure NoPE, rope_dim=0 even if
        #    config carries unused partial_rotary_factor) + non-attention MLP mixer skipped.
        class _FakeNemotronAttnMixer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv_proj = torch.nn.Identity()
                self.attn = torch.nn.Identity()
                self.partial_rotary_factor = 1.0  # unused; must remain pure NoPE

        class _FakeNemotronMlpMixer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up_proj = torch.nn.Identity()

        class _FakeNemotronLayer(torch.nn.Module):
            def __init__(self, mixer):
                super().__init__()
                self.mixer = mixer

        class _FakeNemotronModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [
                        _FakeNemotronLayer(_FakeNemotronMlpMixer()),
                        _FakeNemotronLayer(_FakeNemotronAttnMixer()),
                    ]
                )

        class _FakeNemotronCausal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _FakeNemotronModel()

        nh_params = extract_rope_params_from_model(_FakeNemotronCausal())
        assert 0 not in nh_params
        assert 1 in nh_params
        assert nh_params[1].rope_dim == 0

        # 3. Qwen4Exp-style decoder layer holding rotary_emb on the layer itself.
        class _FakeQwen4AttnLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.rotary_emb = RotaryEmbedding(
                    head_size=128,
                    rotary_dim=64,
                    max_position_embeddings=2048,
                    base=1000000.0,
                    is_neox_style=True,
                    dtype=torch.float32,
                )

        class _FakeQwen4Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_FakeQwen4AttnLayer()])

        q4_params = extract_rope_params_from_model(_FakeQwen4Model())
        assert 0 in q4_params
        assert q4_params[0].rope_dim == 64
        assert q4_params[0].proportional is False

        # 4. Qwen4 chat_template_kwargs["reasoning_effort"] rejected when non-disabled.
        validate_mongrel_kv_request_constraints(
            chat_template_kwargs={"reasoning_effort": "none"}
        )
        validate_mongrel_kv_request_constraints(
            chat_template_kwargs={"reasoning_effort": None}
        )
        for bad_eff in ("low", "medium", "high", True, 1):
            with pytest.raises(MongrelKvSecurityError, match="reasoning_effort"):
                validate_mongrel_kv_request_constraints(
                    chat_template_kwargs={"reasoning_effort": bad_eff}
                )

        # 5. Batch GenerateReqInput._normalize_mongrel_kv rejects invalid element types / empty lists.
        req_bad_batch_page = GenerateReqInput(
            text=["a", "b"], mongrel_kv_page=[123, "p.mkkv"]
        )
        with pytest.raises(ValueError, match="mongrel_kv_page"):
            req_bad_batch_page.normalize_batch_and_arguments()

        req_bad_batch_pages = GenerateReqInput(
            text=["a", "b"], mongrel_kv_pages=[[], ["p.mkkv"]]
        )
        with pytest.raises(ValueError, match="mongrel_kv_pages"):
            req_bad_batch_pages.normalize_batch_and_arguments()

        req_bad_batch_item = GenerateReqInput(
            text=["a", "b"], mongrel_kv_pages=[["p.mkkv"], [123]]
        )
        with pytest.raises(ValueError, match="mongrel_kv_pages"):
            req_bad_batch_item.normalize_batch_and_arguments()

        req_ok_batch = GenerateReqInput(
            text=["a", "b"], mongrel_kv_pages=[["p1.mkkv"], None]
        )
        req_ok_batch.normalize_batch_and_arguments()
        assert req_ok_batch[0].mongrel_kv_pages == ["p1.mkkv"]
        assert req_ok_batch[1].mongrel_kv_pages is None

    def test_pass2_strict_fp_prefill_pricing_batch_clear_atomicity_and_ingress(
        self, tmp_path: Path
    ):
        from types import SimpleNamespace

        from sglang.srt.managers.req import Req
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            PrefillAdder,
        )
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.mem_cache.memory_pool import (
            HybridLinearKVPool,
            MHATokenToKVPool,
            ReqToTokenPool,
        )
        from sglang.srt.mem_cache.mongrelkv import (
            MongrelKvPendingInjection,
            MongrelKvRequestPlan,
            VerifiedMongrelKvPage,
        )
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.sampling.sampling_params import SamplingParams

        # 1. strict_fingerprints cannot be bypassed by client-supplied request specs
        #    and rejects all-zero model/tokenizer fingerprints on both MKKV and CHSP.
        model_fp = "11" * 32
        tok_fp = "22" * 32
        zero_fp = "00" * 32
        rng = np.random.default_rng(777)
        k_t = rng.standard_normal((2, 2, 32)).astype(np.float32) * 0.25
        v_t = rng.standard_normal((2, 2, 32)).astype(np.float32) * 0.25
        mkkv_blob = encode_mongrel_kv_v1(
            scope="donor_23_only",
            quant="bf16",
            n_tokens=2,
            layers_kv={23: (k_t, v_t)},
            n_kv_heads=2,
        )
        p_mkkv = tmp_path / "strict_mkkv.mkkv"
        p_mkkv.write_bytes(mkkv_blob)
        man_mkkv = {
            "memory_id": 1,
            "revision_id": 1,
            "parent_id": None,
            "lineage_id": 1,
            "principal_scope": [1, 1],
            "policy_generation": 1,
            "transaction_generation": 1,
            "valid_from_ts": 0,
            "valid_to_ts": 0,
            "content_hash": "",
            "source_byte_ranges": [],
            "tokenizer_fingerprint": tok_fp,
            "token_ids": [],
            "byte_token_map": [],
            "embedder_fingerprint": "",
            "representation_kind": "mongrel_kv",
            "model_fingerprint": model_fp,
            "adapter_fingerprint": None,
            "layer_set": [23],
            "shape": [1, 2, 2],
            "dtype": "bf16",
            "quantization": "bf16",
            "position_contract": "rope_rebase",
            "payload_reference": "strict_mkkv.mkkv",
            "checksum": "",
        }
        (tmp_path / "strict_mkkv.manifest.json").write_text(
            json.dumps(man_mkkv), encoding="utf-8"
        )

        # Client tries to satisfy strict_fingerprints without server-configured policy fps.
        pol_unpinned = MongrelKvPolicy(
            allowed_dir=str(tmp_path), strict_fingerprints=True
        )
        with pytest.raises(MongrelKvSecurityError, match="server-configured"):
            resolve_request_pages(
                pol_unpinned,
                mongrel_kv_page={
                    "path": "strict_mkkv.mkkv",
                    "model_fingerprint": model_fp,
                    "tokenizer_fingerprint": tok_fp,
                },
            )

        # All-zero server-configured fingerprints rejected under strict_fingerprints.
        p_zero = tmp_path / "zero_mkkv.mkkv"
        p_zero.write_bytes(mkkv_blob)
        man_zero = dict(
            man_mkkv, model_fingerprint=zero_fp, tokenizer_fingerprint=zero_fp
        )
        (tmp_path / "zero_mkkv.manifest.json").write_text(
            json.dumps(man_zero), encoding="utf-8"
        )
        pol_zero = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            expected_model_fingerprint=zero_fp,
            expected_tokenizer_fingerprint=zero_fp,
            strict_fingerprints=True,
        )
        with pytest.raises(MongrelKvSecurityError, match="all-zero"):
            resolve_request_pages(pol_zero, mongrel_kv_page="zero_mkkv.mkkv")

        # Same checks for CHSP hybrid-state pages (client bypass + all-zero envelope fp).
        import msgspec

        base_chsp = _make_sample_chsp(n_pos=2)
        chsp_zero_page = msgspec.structs.replace(
            base_chsp,
            envelope=msgspec.structs.replace(
                base_chsp.envelope,
                model_fingerprint=bytes.fromhex(zero_fp),
                tokenizer_fingerprint=bytes.fromhex(zero_fp),
            ),
        )
        chsp_zero_blob = encode_chsp_page(chsp_zero_page, recurrent_quant="int8_g32")
        (tmp_path / "zero.chsp").write_bytes(chsp_zero_blob)
        with pytest.raises(MongrelKvSecurityError, match="server-configured"):
            resolve_request_pages(
                pol_unpinned,
                mongrel_kv_page={
                    "path": "zero.chsp",
                    "model_fingerprint": zero_fp,
                    "tokenizer_fingerprint": zero_fp,
                },
            )
        with pytest.raises(MongrelKvSecurityError, match="all-zero"):
            resolve_request_pages(pol_zero, mongrel_kv_page="zero.chsp")

        # 2. PrefillAdder._price_prefill and _paged_input reserve uninjected MongrelKV slots
        #    so multiple MongrelKV requests in one batch cannot overcommit KV memory.
        plan_10 = MongrelKvRequestPlan(
            pages=(
                VerifiedMongrelKvPage(
                    page_kind="mkkv",
                    canonical_path=str(p_mkkv),
                    pos_offset=0,
                    n_tokens=10,
                    sha256="ab" * 32,
                    crc32=1,
                    scope_id=SCOPE_TO_WIRE_ID["donor_23_only"],
                    rel_path="strict_mkkv.mkkv",
                ),
            ),
            total_injected_tokens=10,
            radix_cache_salt="mongrelkv:" + "ab" * 32,
            has_hybrid_state=False,
        )
        req_m = Req(
            rid="prefill-price-1",
            origin_input_text="",
            origin_input_ids=[101, 102, 103],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_10,
        )
        req_m.prefix_len = 10
        req_m.refresh_fill_ids()

        fake_alloc = SimpleNamespace(
            page_size=4,
            available_size=lambda: 40,
            state=None,
            forward_steps=None,
            request_slot_reserve=lambda **_kw: 0,
        )
        fake_tree = SimpleNamespace(
            page_size=4,
            evictable_size=lambda: 0,
            supports_mamba=lambda: False,
            request_mamba_only=False,
            transfers_in_flight=lambda: False,
        )
        budget = PrefillBudget(fake_alloc, fake_tree, num_mixed_decode_tokens=0)
        adder = object.__new__(PrefillAdder)
        adder.page_size = 4
        adder.logical_page_size = 4
        adder.per_req_token_overhead = 4
        adder.rem_chunk_tokens = None
        adder.memory_budget = budget
        adder.counted_reqs = []
        adder.estimator = SimpleNamespace(admitted_decode=lambda _r: 4)

        cost_uninj = adder._price_prefill(
            req_m,
            prefix_len=10,
            extend_len=3,
            max_new_tokens=4,
            state_slots=0,
            chunk_limit=None,
            is_chunked=False,
            commit_unfinished=False,
        )
        # ceil_paged_tokens(3)=4 + ceil_paged_tokens(10)=12 + overhead(4) = 20 step tokens.
        assert cost_uninj.step.full_tokens == 20
        assert cost_uninj.committed.full_tokens == 24
        assert adder._paged_input(req_m) == 4 + 12 + 4
        budget.reserve(cost_uninj)
        # After reserving 24 of 40 tokens, remaining_total=16 cannot fit a second 24-token req!
        assert budget.remaining_total == 16
        assert not budget._future_fits(24, 0, None)

        # Once injected (continuation chunk), extra MongrelKV prefix slots drop to 0.
        req_m.mongrel_kv_injected = True
        cost_inj = adder._price_prefill(
            req_m,
            prefix_len=10,
            extend_len=3,
            max_new_tokens=4,
            state_slots=0,
            chunk_limit=None,
            is_chunked=False,
            commit_unfinished=False,
            continuation=True,
        )
        assert cost_inj.step.full_tokens == 8
        assert adder._paged_input(req_m) == 4 + 4

        # 3. ScheduleBatch.filter_batch clears pending_mongrel_kv_injections on BOTH
        #    unchanged and empty fast paths, and _merge_rows never re-propagates them.
        dummy_pending = (
            MongrelKvPendingInjection(
                req_pool_idx=1,
                slot_indices=torch.tensor([1, 2], dtype=torch.int64),
                mamba_slot_idx=None,
                plan=plan_10,
            ),
        )
        req_alive = Req(
            rid="sb-alive",
            origin_input_text="",
            origin_input_ids=[1, 2],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        sb = ScheduleBatch(
            reqs=[req_alive],
            batch_is_full=False,
            pending_mongrel_kv_injections=dummy_pending,
        )
        sb.filter_batch()  # unchanged fast path
        assert sb.pending_mongrel_kv_injections == ()

        sb.pending_mongrel_kv_injections = dummy_pending
        sb.filter_batch(reqs_to_exclude=[req_alive])  # empty fast path
        assert sb.pending_mongrel_kv_injections == ()

        sb_run = ScheduleBatch(
            reqs=[req_alive],
            batch_is_full=False,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
            seq_lens=torch.tensor([4], dtype=torch.int64),
            orig_seq_lens=torch.tensor([4], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([4], dtype=torch.int64),
            input_ids=torch.tensor([1], dtype=torch.int64),
            pending_mongrel_kv_injections=(),
        )
        sb_other = ScheduleBatch(
            reqs=[req_alive],
            batch_is_full=False,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            req_pool_indices=torch.tensor([2], dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
            seq_lens=torch.tensor([4], dtype=torch.int64),
            orig_seq_lens=torch.tensor([4], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([4], dtype=torch.int64),
            input_ids=torch.tensor([2], dtype=torch.int64),
            pending_mongrel_kv_injections=dummy_pending,
        )
        sb_run.merge_batch(sb_other)
        assert sb_run.pending_mongrel_kv_injections == ()

        # 4. Multi-page apply_mongrel_kv_plan is all-or-nothing across pages: if page 1
        #    fails staging (missing RoPE params for non-zero offset), page 0 is NOT committed.
        kv_pool = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=32,
            layer_num=24,
            device="cpu",
            enable_memory_saver=False,
        )
        kv_pool.k_buffer[23].fill_(7.0)
        kv_pool.v_buffer[23].fill_(9.0)
        req_pool = ReqToTokenPool(
            size=4, row_width=32, device="cpu", enable_memory_saver=False
        )
        req_pool.req_to_token.fill_(0)
        p_mkkv2 = tmp_path / "strict_mkkv_2.mkkv"
        p_mkkv2.write_bytes(mkkv_blob)
        pol_plain = MongrelKvPolicy(allowed_dir=str(tmp_path))
        two_page_plan = resolve_request_pages(
            pol_plain,
            mongrel_kv_pages=[
                {"path": "strict_mkkv.mkkv", "pos_offset": 0},
                {"path": "strict_mkkv_2.mkkv", "pos_offset": 2},
            ],
        )
        slots_4 = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        with pytest.raises(MongrelKvInjectionError, match="RoPELayerParams"):
            apply_mongrel_kv_plan(
                two_page_plan,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=1,
                slot_indices=slots_4,
                policy=pol_plain,
                rope_params_by_layer={},  # missing layer 23 -> page 1 fails staging
                allow_partial_global_layers=True,
            )
        # Page 0 slots [1, 2] and req_to_token[1, :4] must remain strictly untouched!
        assert torch.all(req_pool.req_to_token[1, :4] == 0)
        assert torch.all(kv_pool.k_buffer[23][slots_4] == 7.0)
        assert torch.all(kv_pool.v_buffer[23][slots_4] == 9.0)

        # 5. ModelRunner._apply_mongrel_kv_injections handles runner_ids=None cleanly
        #    even when pool.holds_state_slots is True.
        chsp_page = _make_sample_chsp(n_pos=2)
        chsp_blob = encode_chsp_page(chsp_page, recurrent_quant="int8_g32")
        (tmp_path / "runner_none.chsp").write_bytes(chsp_blob)
        chsp_plan = resolve_request_pages(pol_plain, mongrel_kv_page="runner_none.chsp")
        h = chsp_page.header
        hyb_req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=32,
            mamba_layers=[0, 1],
            conv_dim=h.conv_dim,
            conv_kernel=h.ssm_conv_kernel,
            ssm_n_heads=h.ssm_n_heads,
            ssm_head_dim=h.ssm_head_dim,
            ssm_state_size=h.ssm_state_size,
        )
        m_pool = hyb_req_pool.mamba_pool
        hyb_kv = HybridLinearKVPool(
            size=32,
            dtype=torch.float32,
            page_size=1,
            head_num=h.n_kv_heads,
            head_dim=h.head_dim,
            full_attention_layer_ids=[2],
            device="cpu",
            mamba_pool=m_pool,
        )
        fake_runner = object.__new__(ModelRunner)
        fake_runner.is_draft_worker = False
        fake_runner.mongrel_kv_policy = pol_plain
        fake_runner._mongrel_kv_rope_params = {}
        fake_runner.req_to_token_pool = hyb_req_pool
        fake_runner.token_to_kv_pool = hyb_kv
        fake_runner.runner_ids = None
        fake_runner.device = "cpu"
        fb = SimpleNamespace(
            mongrel_kv_injections=(
                MongrelKvPendingInjection(
                    req_pool_idx=1,
                    slot_indices=torch.tensor([1, 2], dtype=torch.int64),
                    mamba_slot_idx=1,
                    plan=chsp_plan,
                ),
            )
        )
        with get_parallel().override(tp_rank=0, tp_size=1):
            ModelRunner._apply_mongrel_kv_injections(fake_runner, fb)
        assert fb.mongrel_kv_injections == ()
        decoded_chsp = decode_chsp_page(chsp_blob)
        assert torch.equal(
            m_pool.mamba_cache.temporal[0, 1],
            torch.from_numpy(
                decoded_chsp.mamba_layers[0].ssm_state.reshape(
                    h.ssm_n_heads, h.ssm_head_dim, h.ssm_state_size
                )
            ),
        )

        # 6. Extended thinking / budget / mode constraints & TokenizerManager ingress guards.
        validate_mongrel_kv_request_constraints(
            thinking={"type": "disabled", "effort": "none", "budget_tokens": 0},
            thinking_budget=0,
            chat_template_kwargs={"thinking_mode": "disabled"},
        )
        with pytest.raises(MongrelKvSecurityError, match="thinking"):
            validate_mongrel_kv_request_constraints(thinking={"effort": "high"})
        with pytest.raises(MongrelKvSecurityError, match="thinking_budget"):
            validate_mongrel_kv_request_constraints(thinking_budget=128)
        with pytest.raises(MongrelKvSecurityError, match="thinking_mode"):
            validate_mongrel_kv_request_constraints(
                chat_template_kwargs={"thinking_mode": "enabled"}
            )

        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        fake_tm = object.__new__(TokenizerManager)
        fake_tm.mongrel_kv_policy = pol_plain
        fake_tm.preferred_sampling_params = None
        fake_tm.sampling_params_class = SamplingParams
        fake_tm.tokenizer = None
        fake_tm.model_config = SimpleNamespace(
            token_id_vocab_size=32000, hidden_size=16, context_len=4
        )
        fake_tm.server_args = SimpleNamespace(speculative_algorithm=None)
        fake_tm.max_req_len = 4
        fake_tm.fake_bootstrap_room_counter = 0

        # input_embeds must raise ValueError (HTTP 400), never TypeError on len(None).
        with pytest.raises(ValueError, match="input_embeds"):
            TokenizerManager._create_tokenized_object(
                fake_tm,
                GenerateReqInput(
                    input_embeds=[[0.1] * 16],
                    sampling_params={},
                    mongrel_kv_page="strict_mkkv.mkkv",
                ),
                input_text="",
                input_ids=None,
                input_embeds=[[0.1] * 16],
            )
        # streaming session_id rejected fail-closed.
        with pytest.raises(ValueError, match="streaming sessions"):
            TokenizerManager._create_tokenized_object(
                fake_tm,
                GenerateReqInput(
                    input_ids=[1],
                    sampling_params={},
                    session_id="sess-1",
                    mongrel_kv_page="strict_mkkv.mkkv",
                ),
                input_text="",
                input_ids=[1],
            )
        # max_thinking_tokens rejected fail-closed.
        with pytest.raises(MongrelKvSecurityError, match="thinking_budget"):
            TokenizerManager._create_tokenized_object(
                fake_tm,
                GenerateReqInput(
                    input_ids=[1],
                    sampling_params={},
                    max_thinking_tokens=32,
                    mongrel_kv_page="strict_mkkv.mkkv",
                ),
                input_text="",
                input_ids=[1],
            )
        # total_injected_tokens (2) + live_suffix (3) = 5 > max_req_len (4) rejected.
        with pytest.raises(ValueError, match="exceeds maximum request length"):
            TokenizerManager._create_tokenized_object(
                fake_tm,
                GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={},
                    mongrel_kv_page="strict_mkkv.mkkv",
                ),
                input_text="",
                input_ids=[1, 2, 3],
            )

    def test_mixed_chunk_rollback_budget_and_partial_mkkv_scrub_regressions(
        self, tmp_path: Path, published_test_runtime
    ):
        """Regression tests for:
        1) mix_with_running preserves pending_mongrel_kv_injections; merge_batch clears it.
        2) alloc_for_extend rollback frees shared boundary page once (no double-free).
        3) TokenizerManager total-token budget/clamp + SWAPrefillBudget + preempt_to_schedule include n_pos.
        4) Partial MKKV scope (fa_plus_22 / donor_23_only) scrubs unpopulated layers."""
        from types import SimpleNamespace

        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.mem_cache.allocation import alloc_for_extend
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.mongrelkv import (
            MongrelKvPolicy,
            apply_mongrel_kv_plan,
            encode_mongrel_kv_v1,
            resolve_request_pages,
        )
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.sampling.sampling_params import SamplingParams

        # 1) _merge_rows (used by mix_with_running) preserves pending_mongrel_kv_injections;
        #    merge_batch clears it after extend finishes.
        def _mini_batch(req_id: str, pool_idx: int, pending=()):
            b = object.__new__(ScheduleBatch)
            b.model_config = SimpleNamespace(is_encoder_decoder=False)
            b.req_pool_indices = torch.tensor([pool_idx], dtype=torch.int64)
            b.req_pool_indices_cpu = torch.tensor([pool_idx], dtype=torch.int64)
            b.seq_lens = torch.tensor([4], dtype=torch.int64)
            b.orig_seq_lens = torch.tensor([4], dtype=torch.int64)
            b.seq_lens_cpu = torch.tensor([4], dtype=torch.int64)
            b.input_ids = torch.tensor([1, 2], dtype=torch.int64)
            b.out_cache_loc = None
            b.seq_lens_sum = None
            b.return_logprob = False
            b.top_logprobs_nums = [0]
            b.token_ids_logprobs = [None]
            b.reqs = [SimpleNamespace(rid=req_id, beam_group=None)]
            b.pending_mongrel_kv_injections = pending
            b.multimodal_inputs = None
            b.has_grammar = False
            b.has_bidir_reqs = False
            b.return_hidden_states_mode = CaptureHiddenMode.NULL
            b.return_hidden_states = False
            b.is_prefill_only = False
            b.spec_info = None
            b.forward_mode = SimpleNamespace(is_extend=lambda: True)
            b.state_track_metadata = None
            b.decode_tracking = None
            return b

        sentinel = (SimpleNamespace(req_pool_idx=2),)
        prefill_b = _mini_batch("r_mk", 2, pending=sentinel)
        running_b = _mini_batch("r_dec", 1, pending=())
        prefill_b._merge_rows(running_b)
        assert prefill_b.pending_mongrel_kv_injections == sentinel
        prefill_b.merge_batch(_mini_batch("r_dec2", 3, pending=()))
        assert prefill_b.pending_mongrel_kv_injections == ()

        # 2) alloc_for_extend rollback on page_size=4, n_inj=5, extend_len=3 (shared page 2)
        swa_pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=4,
            dtype=torch.float32,
            head_num=2,
            head_dim=4,
            swa_attention_layer_ids=[0, 1],
            full_attention_layer_ids=[2, 3],
            device="cpu",
            enable_memory_saver=False,
        )
        swa_alloc = SWATokenToKVPoolAllocator(
            size=64,
            size_swa=64,
            page_size=4,
            dtype=torch.float32,
            device="cpu",
            kvcache=swa_pool,
            need_sort=False,
        )
        swa_alloc.full_attn_allocator.use_triton_kernels = False
        swa_alloc.swa_attn_allocator.use_triton_kernels = False
        from sglang.srt.managers.req import Req
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixCache

        avail_before = swa_alloc.available_size()
        req_pool = ReqToTokenPool(
            size=8, row_width=64, device="cpu", enable_memory_saver=False
        )
        tree_cache_rb = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=swa_alloc,
                page_size=4,
                disable=False,
            )
        )
        fake_req = Req(
            rid="r_rb",
            origin_input_text="suffix",
            origin_input_ids=[201, 202, 203],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=SimpleNamespace(
                total_injected_tokens=5,
                radix_cache_salt="mongrelkv:rbtest",
                pages=(),
            ),
        )
        fake_req.init_next_round_input(tree_cache_rb)
        fake_req.extend_end = len(fake_req.origin_input_ids)

        def _boom_aux(*a, **kw):
            raise RuntimeError("injected alloc_aux_to_lengths failure")

        req_pool.alloc_aux_to_lengths = _boom_aux  # type: ignore[method-assign]
        fake_batch = SimpleNamespace(
            reqs=[fake_req],
            tree_cache=tree_cache_rb,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=swa_alloc,
            device="cpu",
            prefix_lens=[5],
            extend_lens=[3],
            seq_lens=torch.tensor([8], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int64),
            extend_num_tokens=3,
            hisparse_coordinator=None,
            maybe_evict_swa=lambda: None,
            is_dllm=lambda: False,
        )
        with pytest.raises(RuntimeError, match="injected alloc_aux_to_lengths failure"):
            alloc_for_extend(fake_batch)
        assert swa_alloc.available_size() == avail_before
        assert fake_req.mongrel_kv_prefix_slots is None

        # 3) TokenizerManager total-token budget/clamp + SWAPrefillBudget + preempt_to_schedule
        k = np.ones((2, 2, 4), dtype=np.float32)
        v = np.ones((2, 2, 4), dtype=np.float32)
        blob_p = encode_mongrel_kv_v1(
            scope="donor_23_only", quant="bf16", n_tokens=2, layers_kv={23: (k, v)}
        )
        # Use a small valid scope matching custom layer ids for SWAKVPool test below too
        (tmp_path / "p2.mkkv").write_bytes(blob_p)
        pol = MongrelKvPolicy(allowed_dir=str(tmp_path))
        fake_tm = object.__new__(TokenizerManager)
        fake_tm.mongrel_kv_policy = pol
        fake_tm.preferred_sampling_params = None
        fake_tm.sampling_params_class = SamplingParams
        fake_tm.tokenizer = None
        fake_tm.model_config = SimpleNamespace(
            token_id_vocab_size=32000, hidden_size=16, context_len=10
        )
        fake_tm.server_args = SimpleNamespace(speculative_algorithm=None)
        fake_tm.max_req_len = 10
        fake_tm.max_req_input_len = 8
        fake_tm.num_reserved_tokens = 1
        fake_tm.validate_total_tokens = True
        fake_tm.allow_auto_truncate = False
        fake_tm.fake_bootstrap_room_counter = 0

        # n_pos(2) + suffix(3) + reserved(1) + max_new_tokens(5) = 11 > max_req_len(10) -> rejected
        with pytest.raises(ValueError, match="maximum context length"):
            TokenizerManager._create_tokenized_object(
                fake_tm,
                GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={"max_new_tokens": 5},
                    mongrel_kv_page="p2.mkkv",
                ),
                input_text="",
                input_ids=[1, 2, 3],
            )
        # With allow_auto_truncate=True, max_new_tokens is clamped to 10 - (2 + 3 + 1) = 4
        fake_tm.allow_auto_truncate = True
        fake_tm.rid_to_state = {
            "req-clamp": SimpleNamespace(
                time_stats=SimpleNamespace(set_tokenize_finish_time=lambda: None)
            )
        }
        tok_ok = TokenizerManager._create_tokenized_object(
            fake_tm,
            GenerateReqInput(
                rid="req-clamp",
                input_ids=[1, 2, 3],
                sampling_params={"max_new_tokens": 8},
                mongrel_kv_page="p2.mkkv",
            ),
            input_text="",
            input_ids=[1, 2, 3],
        )
        assert tok_ok.sampling_params.max_new_tokens == 4

        # SWAPrefillBudget charges extra_window_tokens (n_pos) on check_prefill and price
        fake_tree = SimpleNamespace(
            sliding_window_size=16,
            evictable_size=lambda: 0,
            swa_evictable_size=lambda: 0,
            full_evictable_size=lambda: 0,
            full_protected_size=lambda: 0,
            swa_protected_size=lambda: 0,
            window_evictable_size=lambda _name=None: 0,
            window_protected_size=lambda _name=None: 0,
        )
        swa_budget = SWAPrefillBudget(swa_alloc, fake_tree)
        admitted_small, _ = swa_budget.check_prefill(
            extend_input_len=4,
            total_tokens=20,
            max_new_tokens=4,
            input_tokens=8,
            chunk_limit=None,
            extra_window_tokens=64,
        )
        assert admitted_small is False
        cost_with_mk = swa_budget.price(
            PrefillWrite(
                extend_input_len=4,
                max_new_tokens=4,
                extra_tokens=16,
                extra_window_tokens=16,
            )
        )
        cost_without_mk = swa_budget.price(
            PrefillWrite(
                extend_input_len=4,
                max_new_tokens=4,
                extra_tokens=0,
                extra_window_tokens=0,
            )
        )
        assert (
            next(iter(cost_with_mk.required.window_tokens.values()))
            == next(iter(cost_without_mk.required.window_tokens.values())) + 16
        )

        # 4) Partial MKKV scope (donor_22_23) scrubs unpopulated SWA AND full-attention layers
        swa_pool_p = SWAKVPool(
            size=32,
            size_swa=32,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=4,
            swa_attention_layer_ids=[0, 22],
            full_attention_layer_ids=[5, 23],
            device="cpu",
            enable_memory_saver=False,
        )
        # Fill every KV buffer with sentinel 9.0 to simulate recycled prior-tenant KV
        for sub in (swa_pool_p.full_kv_pool, swa_pool_p.swa_kv_pool):
            for buf in (*sub.k_buffer, *sub.v_buffer):
                buf.fill_(9.0)
        # Map full slots [1, 2] -> swa slots [1, 2]
        swa_pool_p.full_to_swa_index_mapping = torch.arange(33, dtype=torch.int64)
        swa_pool_p.full_to_swa_index_mapping[-1] = -1
        # Partial scope fa_plus_22? Use donor_22_23 (layer 22 SWA + layer 23 Global), leaving 0 (SWA) and 5 (Global) unpopulated!
        blob_22_23 = encode_mongrel_kv_v1(
            scope="donor_22_23",
            quant="bf16",
            n_tokens=2,
            layers_kv={22: (k, v), 23: (k, v)},
        )
        (tmp_path / "d22_23.mkkv").write_bytes(blob_22_23)
        plan_22_23 = resolve_request_pages(pol, mongrel_kv_page="d22_23.mkkv")
        req_pool_p = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        apply_mongrel_kv_plan(
            plan_22_23,
            token_to_kv_pool=swa_pool_p,
            req_to_token_pool=req_pool_p,
            req_pool_idx=1,
            slot_indices=torch.tensor([1, 2], dtype=torch.int64),
            swa_slot_indices=torch.tensor([1, 2], dtype=torch.int64),
            policy=pol,
            allow_partial_global_layers=True,
        )
        # Populated layers (22 SWA -> local 1, 23 Full -> local 1) hold injected 1.0
        assert torch.all(swa_pool_p.swa_kv_pool.k_buffer[1][1:3] == 1.0)
        assert torch.all(swa_pool_p.full_kv_pool.k_buffer[1][1:3] == 1.0)
        # Unpopulated layers (0 SWA -> local 0, 5 Full -> local 0) were zeroed at [1, 2], untouched at [3]
        assert torch.all(swa_pool_p.swa_kv_pool.k_buffer[0][1:3] == 0.0)
        assert torch.all(swa_pool_p.full_kv_pool.k_buffer[0][1:3] == 0.0)
        assert torch.all(swa_pool_p.swa_kv_pool.k_buffer[0][3] == 9.0)
        assert torch.all(swa_pool_p.full_kv_pool.k_buffer[0][3] == 9.0)

    def test_fast_path_bit_exact_parity_cpu_and_cuda(self, tmp_path: Path):
        """Bit-exact parity between direct-dtype / GPU-dequant fast paths and
        reference FP32 unpack + RoPE rebase + .to(dtype) across CPU and CUDA
        for MKKV (BF16, INT8, INT4, mixed v2, pos_offset > 0, TP=2), MHSP, and CHSP."""
        from sglang.srt.mem_cache.mongrelkv import (
            _dequant_hybrid_kv_to_target,
        )

        def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
            a = actual.detach().cpu()
            e = expected.detach().cpu()
            assert a.dtype == e.dtype
            assert a.shape == e.shape
            if a.dtype in (torch.bfloat16, torch.float16):
                assert torch.equal(a.view(torch.int16), e.view(torch.int16))
            else:
                assert torch.equal(a, e)

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        rng = np.random.default_rng(707)
        n_tokens = 16
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, (n_tokens, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.5, (n_tokens, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        mkkv_blobs = {
            "bf16": encode_mongrel_kv_v1(
                scope="fa_5_11_17_23",
                quant="bf16",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
            "int8": encode_mongrel_kv_v1(
                scope="fa_5_11_17_23",
                quant="int8_g32",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
            "int4": encode_mongrel_kv_v1(
                scope="fa_5_11_17_23",
                quant="int4_g32",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
            ),
            "mixed_v2": encode_mongrel_kv_v2(
                scope="fa_5_11_17_23",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            ),
        }
        for name, blob in mkkv_blobs.items():
            (tmp_path / f"{name}.mkkv").write_bytes(blob)
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))

        rope_params = {
            lid: RoPELayerParams(
                rope_dim=128,
                rope_base=1_000_000.0,
                is_neox_style=True,
                proportional=True,
            )
            for lid in (5, 11, 17, 23)
        }

        for device in devices:
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                kv_pool = MHATokenToKVPool(
                    size=64,
                    page_size=1,
                    dtype=dtype,
                    head_num=2,
                    head_dim=512,
                    layer_num=24,
                    device=device,
                    enable_memory_saver=False,
                )
                req_pool = ReqToTokenPool(
                    size=4, row_width=64, device=device, enable_memory_saver=False
                )
                slots = torch.arange(1, n_tokens + 1, dtype=torch.int64, device=device)

                for name, blob in mkkv_blobs.items():
                    page_ref = parse_mongrel_kv(blob)
                    assert isinstance(page_ref.layers[0].k_data, memoryview)
                    plan = resolve_request_pages(policy, mongrel_kv_page=f"{name}.mkkv")
                    assert plan is not None
                    apply_mongrel_kv_plan(
                        plan,
                        token_to_kv_pool=kv_pool,
                        req_to_token_pool=req_pool,
                        req_pool_idx=1,
                        slot_indices=slots,
                        policy=policy,
                        scrub_unpopulated_swa=False,
                        allow_partial_global_layers=True,
                    )
                    for layer in page_ref.layers:
                        k_ref, v_ref = dequantize_mkkv_layer(
                            layer, page_ref.n_tokens, page_ref.n_kv_heads
                        )
                        _assert_bit_exact(
                            kv_pool.k_buffer[layer.layer_id][slots],
                            torch.from_numpy(k_ref).to(dtype=dtype),
                        )
                        _assert_bit_exact(
                            kv_pool.v_buffer[layer.layer_id][slots],
                            torch.from_numpy(v_ref).to(dtype=dtype),
                        )

                # Non-zero pos_offset RoPE rebase parity (bf16 + mixed_v2)
                for name in ("bf16", "mixed_v2"):
                    page_ref = parse_mongrel_kv(mkkv_blobs[name])
                    inject_mkkv_into_kv_pool(
                        page_ref,
                        token_to_kv_pool=kv_pool,
                        req_to_token_pool=req_pool,
                        req_pool_idx=2,
                        slot_indices=slots,
                        pos_offset=16,
                        captured_token_origin=0,
                        rope_params_by_layer=rope_params,
                        allow_partial_global_layers=True,
                    )
                    for layer in page_ref.layers:
                        k_raw, v_ref = dequantize_mkkv_layer(
                            layer, page_ref.n_tokens, page_ref.n_kv_heads
                        )
                        k_ref = rebase_rope_keys_f32(
                            k_raw,
                            delta_pos=16,
                            params=rope_params[layer.layer_id],
                        )
                        _assert_bit_exact(
                            kv_pool.k_buffer[layer.layer_id][slots],
                            torch.from_numpy(k_ref).to(dtype=dtype),
                        )
                        _assert_bit_exact(
                            kv_pool.v_buffer[layer.layer_id][slots],
                            torch.from_numpy(v_ref).to(dtype=dtype),
                        )

            # TP=2 head-sharding parity on mixed_v2 (bfloat16)
            kv_pool_tp = MHATokenToKVPool(
                size=64,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=512,
                layer_num=24,
                device=device,
                enable_memory_saver=False,
            )
            req_pool_tp = ReqToTokenPool(
                size=4, row_width=64, device=device, enable_memory_saver=False
            )
            slots_tp = torch.arange(1, n_tokens + 1, dtype=torch.int64, device=device)
            page_mix = parse_mongrel_kv(mkkv_blobs["mixed_v2"])
            for tp_rank in (0, 1):
                inject_mkkv_into_kv_pool(
                    page_mix,
                    token_to_kv_pool=kv_pool_tp,
                    req_to_token_pool=req_pool_tp,
                    req_pool_idx=1,
                    slot_indices=slots_tp,
                    tp_rank=tp_rank,
                    tp_size=2,
                    allow_partial_global_layers=True,
                )
                for layer in page_mix.layers:
                    k_full, v_full = dequantize_mkkv_layer(
                        layer, page_mix.n_tokens, page_mix.n_kv_heads
                    )
                    k_ref = k_full[:, tp_rank : tp_rank + 1, :]
                    v_ref = v_full[:, tp_rank : tp_rank + 1, :]
                    _assert_bit_exact(
                        kv_pool_tp.k_buffer[layer.layer_id][slots_tp],
                        torch.from_numpy(k_ref).to(dtype=torch.bfloat16),
                    )
                    _assert_bit_exact(
                        kv_pool_tp.v_buffer[layer.layer_id][slots_tp],
                        torch.from_numpy(v_ref).to(dtype=torch.bfloat16),
                    )

            # Hybrid F16 & Q8_0 direct-dtype dequant parity across all target dtypes
            t_arr = rng.normal(0.0, 0.5, (n_tokens, 2, 64)).astype(np.float32)
            for kv_type in (MHSP_KV_TYPE_F16, MHSP_KV_TYPE_Q8_0):
                raw_h = encode_hybrid_kv_tensor(t_arr, kv_type=kv_type)
                ref_f32 = dequantize_hybrid_kv_tensor(
                    raw_h,
                    kv_type=kv_type,
                    n_pos=n_tokens,
                    n_kv_heads=2,
                    head_dim=64,
                    label="ref-h",
                )
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    got_h = _dequant_hybrid_kv_to_target(
                        raw_h,
                        kv_type=kv_type,
                        n_pos=n_tokens,
                        n_kv_heads=2,
                        head_dim=64,
                        h0=0,
                        h1=2,
                        device=torch.device(device),
                        dtype=dtype,
                        label="fast-h",
                    )
                    _assert_bit_exact(got_h, torch.from_numpy(ref_f32).to(dtype=dtype))

    def test_fast_path_rejects_nonfinite_overflow_hoisted_bounds_and_single_pass_hashing(
        self, tmp_path: Path, monkeypatch
    ):
        """Verify fast-path fail-closed guards:
        1) Reject NaN/Inf, BF16->FP16 overflow, INT8/INT4/Q8_0->FP16 overflow,
           and non-canonical INT8 -128 on both CPU and CUDA.
        2) Hoisted slot_indices bounds check fails closed before mutating any layer.
        3) resolve_request_pages + load_verified_page_payload eliminate duplicate
           CRC32 / redundant SHA-256 hashing while still failing closed on TOCTOU."""
        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.mongrelkv import (
            _dequant_hybrid_kv_to_target,
            _dequant_mkkv_tensor_to_target,
        )

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        # 1) Non-finite and FP16 overflow rejections on CPU + CUDA
        for dev_str in devices:
            dev = torch.device(dev_str)
            # BF16 NaN
            bf16_nan = np.full((1, 1, 32), 0x7FC0, dtype="<u2").tobytes()
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_mkkv_tensor_to_target(
                    bf16_nan,
                    b"",
                    "bf16",
                    (1, 1, 32),
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.bfloat16,
                    label="bf16-nan",
                )
            # BF16 -> FP16 overflow (65536.0)
            bf16_ovf = np.full((1, 1, 32), 0x4780, dtype="<u2").tobytes()
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_mkkv_tensor_to_target(
                    bf16_ovf,
                    b"",
                    "bf16",
                    (1, 1, 32),
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.float16,
                    label="bf16-fp16-ovf",
                )
            # INT8 non-canonical -128
            int8_bad = np.full((1, 1, 32), -128, dtype=np.int8).tobytes()
            with pytest.raises(MongrelKvCodecError, match="-128"):
                _dequant_mkkv_tensor_to_target(
                    int8_bad,
                    np.array([1.0], dtype="<f2").tobytes(),
                    "int8_g32",
                    (1, 1, 32),
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.bfloat16,
                    label="int8-neg128",
                )
            # INT8 -> FP16 overflow (600 * 127 = 76200)
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_mkkv_tensor_to_target(
                    np.full((1, 1, 32), 127, dtype=np.int8).tobytes(),
                    np.array([600.0], dtype="<f2").tobytes(),
                    "int8_g32",
                    (1, 1, 32),
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.float16,
                    label="int8-fp16-ovf",
                )
            # INT4 -> FP16 overflow (10000 * 7 = 70000)
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_mkkv_tensor_to_target(
                    np.full((1, 1, 16), 0x77, dtype=np.uint8).tobytes(),
                    np.array([10000.0], dtype="<f2").tobytes(),
                    "int4_g32",
                    (1, 1, 32),
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.float16,
                    label="int4-fp16-ovf",
                )
            # Hybrid F16 NaN & Q8_0 FP16 overflow
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_hybrid_kv_to_target(
                    np.full((1, 1, 32), 0x7E00, dtype="<u2").tobytes(),
                    kv_type=MHSP_KV_TYPE_F16,
                    n_pos=1,
                    n_kv_heads=1,
                    head_dim=32,
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.float16,
                    label="f16-nan",
                )
            q8_ovf = np.empty((1, 34), dtype=np.uint8)
            q8_ovf[:, :2] = np.array([600.0], dtype="<f2").view(np.uint8)
            q8_ovf[:, 2:] = np.full((1, 32), 127, dtype=np.int8).view(np.uint8)
            with pytest.raises(MongrelKvCodecError, match="non-finite"):
                _dequant_hybrid_kv_to_target(
                    q8_ovf.tobytes(),
                    kv_type=MHSP_KV_TYPE_Q8_0,
                    n_pos=1,
                    n_kv_heads=1,
                    head_dim=32,
                    h0=0,
                    h1=1,
                    device=dev,
                    dtype=torch.float16,
                    label="q8-fp16-ovf",
                )

        # 2) Hoisted slot_indices bounds check rejects out-of-range slots before touching any layer
        k = np.ones((2, 2, 512), dtype=np.float32)
        v = np.ones((2, 2, 512), dtype=np.float32)
        blob = encode_mongrel_kv_v1(
            scope="fa_5_11_17_23",
            quant="bf16",
            n_tokens=2,
            layers_kv={lid: (k, v) for lid in (5, 11, 17, 23)},
        )
        page = parse_mongrel_kv(blob)
        pool = MHATokenToKVPool(
            size=8,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=512,
            layer_num=24,
            device="cpu",
            enable_memory_saver=False,
        )
        for buf in (*pool.k_buffer, *pool.v_buffer):
            buf.fill_(5.0)
        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        with pytest.raises(MongrelKvInjectionError, match="out of valid range"):
            inject_mkkv_into_kv_pool(
                page,
                token_to_kv_pool=pool,
                req_to_token_pool=req_pool,
                req_pool_idx=1,
                slot_indices=torch.tensor([1, 99], dtype=torch.int64),
                allow_partial_global_layers=True,
            )
        assert torch.all(pool.k_buffer[5] == 5.0)

        # 3) Single-pass hashing across resolve_request_pages + load_verified_page_payload
        raw_doc = b"grounded source text for single-pass hashing test"
        hmac_key = b"sglang-single-pass-hmac"
        (tmp_path / "p.mkkv").write_bytes(blob)
        (tmp_path / "p.raw").write_bytes(raw_doc)
        (tmp_path / "p.crc32").write_text(
            f"{compute_crc32(blob):08x}\n", encoding="utf-8"
        )
        man = _make_canonical_manifest(
            content_hash=compute_sha256_hex(raw_doc),
            checksum=compute_combined_page_checksum(raw_doc, blob),
            layer_set=[5, 11, 17, 23],
            shape=[4, 2, 2],
            dtype="bf16",
            quantization="bf16",
        )
        man["manifest_hmac_hex"] = sign_manifest_hmac(man, hmac_key)
        (tmp_path / "p.manifest.json").write_text(json.dumps(man), encoding="utf-8")

        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            hmac_key=hmac_key,
            require_manifest=True,
            require_checksum=True,
        )

        sha_calls = 0
        crc_calls = 0
        orig_sha = mk_mod.compute_sha256_hex
        orig_crc = mk_mod.compute_crc32

        def _count_sha(b):
            nonlocal sha_calls
            sha_calls += 1
            return orig_sha(b)

        def _count_crc(b):
            nonlocal crc_calls
            crc_calls += 1
            return orig_crc(b)

        monkeypatch.setattr(mk_mod, "compute_sha256_hex", _count_sha)
        monkeypatch.setattr(mk_mod, "compute_crc32", _count_crc)

        plan = resolve_request_pages(pol, mongrel_kv_page="p.mkkv")
        assert plan is not None
        assert (
            sha_calls == 1
        )  # page blob hashed once; .raw + combined uses single h_raw.copy()
        assert crc_calls == 1  # CRC32 computed once and reused for .crc32 check

        loaded = load_verified_page_payload(pol, plan.pages[0], validate_numeric=False)
        assert isinstance(loaded.layers[0].k_data, memoryview)
        assert (
            sha_calls == 2
        )  # +1 TOCTOU SHA-256 on worker reload (0 duplicate inside parse!)
        assert (
            crc_calls == 2
        )  # +1 TOCTOU CRC32 verified alongside SHA-256 on worker disk reload (Issue 3)

        # 1-byte TOCTOU tamper still fails closed
        tampered = bytearray(blob)
        tampered[-1] ^= 0x01
        (tmp_path / "p.mkkv").write_bytes(bytes(tampered))
        with pytest.raises(MongrelKvSecurityError, match="TOCTOU"):
            load_verified_page_payload(pol, plan.pages[0], validate_numeric=False)


# ---------------------------------------------------------------------------
# 10. Canonical MKKV scope_id = 8 (generic_global) & 100% Global-Layer Coverage
#     for Gemma 4 30L (26B-A4B), Gemma 4 60L (31B), Gemma 4 E2B, & Pure-GQA
# ---------------------------------------------------------------------------


class TestGenericGlobalScope8AndFullCoverage:
    def test_scope_id_8_wire_contract_and_negative_cases(self):
        assert MONGREL_KV_SCOPE_GENERIC_GLOBAL == 8
        assert SCOPE_TO_WIRE_ID["generic_global"] == 8
        assert WIRE_ID_TO_SCOPE[8] == "generic_global"
        assert scope_has_local_layers(8) is False
        assert scope_has_local_layers(9) is True  # unknown scope fails closed

        rng = np.random.default_rng(4026)
        n_tokens, n_kv_heads, head_dim = 4, 2, 128
        e2b_lids = (4, 9, 14)
        e2b_kv = {
            lid: (
                rng.normal(0.0, 0.5, (n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
                rng.normal(0.0, 0.5, (n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
            )
            for lid in e2b_lids
        }

        # v1 (bf16, int8_g32, int4_g32): is_global MUST be 1 on every layer (even 4, 9, 14)
        for q in ("bf16", "int8_g32", "int4_g32"):
            blob_v1 = encode_mongrel_kv_v1(
                scope="generic_global",
                quant=q,
                n_tokens=n_tokens,
                layers_kv=e2b_kv,
                n_kv_heads=n_kv_heads,
            )
            assert blob_v1[6] == 8
            parsed_v1 = parse_mongrel_kv(blob_v1)
            assert parsed_v1.scope == "generic_global"
            assert parsed_v1.scope_id == 8
            assert parsed_v1.layer_ids == e2b_lids
            assert not parsed_v1.has_local_layers
            assert all(layer.is_global for layer in parsed_v1.layers)

            # strict_bolt_geometry MUST reject scope_id = 8 on parse & encode
            with pytest.raises(MongrelKvCodecError, match="strict_bolt_geometry"):
                parse_mongrel_kv(blob_v1, strict_bolt_geometry=True)
            with pytest.raises(MongrelKvCodecError, match="strict_bolt_geometry"):
                encode_mongrel_kv_v1(
                    scope="generic_global",
                    quant=q,
                    n_tokens=n_tokens,
                    layers_kv=e2b_kv,
                    n_kv_heads=n_kv_heads,
                    strict_bolt_geometry=True,
                )

        # v2 mixed precision (lastq8_restq4 on E2B [4, 9, 14])
        e2b_quants = {4: "int4_g32", 9: "int4_g32", 14: "int8_g32"}
        blob_v2 = encode_mongrel_kv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            layers_kv=e2b_kv,
            layer_quants=e2b_quants,
            n_kv_heads=n_kv_heads,
        )
        assert blob_v2[6] == 8
        parsed_v2 = parse_mongrel_kv(blob_v2)
        assert parsed_v2.version == 2
        assert parsed_v2.scope == "generic_global"
        assert parsed_v2.scope_id == 8
        assert parsed_v2.layer_ids == e2b_lids
        assert parsed_v2.layer_quants == e2b_quants
        assert all(layer.is_global for layer in parsed_v2.layers)
        assert not parsed_v2.has_local_layers

        with pytest.raises(MongrelKvCodecError, match="strict_bolt_geometry"):
            parse_mongrel_kv(blob_v2, strict_bolt_geometry=True)
        with pytest.raises(MongrelKvCodecError, match="strict_bolt_geometry"):
            encode_mongrel_kv_v2(
                scope="generic_global",
                n_tokens=n_tokens,
                layers_kv=e2b_kv,
                layer_quants=e2b_quants,
                n_kv_heads=n_kv_heads,
                strict_bolt_geometry=True,
            )

        # Negative cases: n_layers = 0 and n_layers = 65 fail closed
        with pytest.raises(MongrelKvCodecError, match="1..=64"):
            encode_mongrel_kv_v1(
                scope="generic_global",
                quant="bf16",
                n_tokens=1,
                layers_kv={},
                n_kv_heads=1,
            )
        tiny = (
            np.zeros((1, 1, 32), dtype=np.float32),
            np.zeros((1, 1, 32), dtype=np.float32),
        )
        too_many_kv = {lid: tiny for lid in range(65)}
        with pytest.raises(MongrelKvCodecError, match="exceeds max 64"):
            encode_mongrel_kv_v1(
                scope="generic_global",
                quant="bf16",
                n_tokens=1,
                layers_kv=too_many_kv,
                n_kv_heads=1,
            )
        with pytest.raises(MongrelKvCodecError, match="exceeds max 64"):
            encode_mongrel_kv_v2(
                scope="generic_global",
                n_tokens=1,
                layers_kv=too_many_kv,
                layer_quants={lid: "bf16" for lid in range(65)},
                n_kv_heads=1,
            )

        # Wire header n_layers = 0 and n_layers = 65 fail closed in parse_mongrel_kv
        for bad_n_layers in (0, 65):
            hdr_bad = bytearray(blob_v2[:MONGREL_KV_HEADER_BYTES])
            struct.pack_into("<H", hdr_bad, 16, bad_n_layers)
            with pytest.raises(MongrelKvCodecError, match="n_layers"):
                parse_mongrel_kv(bytes(hdr_bad))

        # Wire v1 negative checks: is_global=0, is_global=2, unsorted & duplicate layer_ids
        blob_v1_two = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=1,
            layers_kv={5: tiny, 11: tiny},
            n_kv_heads=1,
        )
        # Mutate layer 0 is_global byte (offset 20 + 4 = 24) to 0 and 2
        for bad_ig in (0, 2):
            mut = bytearray(blob_v1_two)
            mut[MONGREL_KV_HEADER_BYTES + 4] = bad_ig
            with pytest.raises(MongrelKvCodecError, match="is_global"):
                parse_mongrel_kv(bytes(mut))

        # Unsorted (11, 5) and duplicate (5, 5) layer IDs in v1 & v2 fail closed
        v1_stride = 22 + (32 * 2) * 2
        for l0, l1 in ((11, 5), (5, 5)):
            mut_v1 = bytearray(blob_v1_two)
            struct.pack_into("<H", mut_v1, MONGREL_KV_HEADER_BYTES, l0)
            struct.pack_into("<H", mut_v1, MONGREL_KV_HEADER_BYTES + v1_stride, l1)
            with pytest.raises(MongrelKvCodecError, match="strictly ascending"):
                parse_mongrel_kv(bytes(mut_v1))

        blob_v2_two = encode_mongrel_kv_v2(
            scope="generic_global",
            n_tokens=1,
            layers_kv={5: tiny, 11: tiny},
            layer_quants={5: "bf16", 11: "int8_g32"},
            n_kv_heads=1,
        )
        v2_l0_stride = MONGREL_KV_V2_DESC_BYTES + (32 * 2) * 2
        for l0, l1 in ((11, 5), (5, 5)):
            mut_v2 = bytearray(blob_v2_two)
            struct.pack_into("<H", mut_v2, MONGREL_KV_HEADER_BYTES, l0)
            struct.pack_into("<H", mut_v2, MONGREL_KV_HEADER_BYTES + v2_l0_stride, l1)
            with pytest.raises(MongrelKvCodecError, match="strictly ascending"):
                parse_mongrel_kv(bytes(mut_v2))

        # v2 layer_quant_id=0 and non-zero reserved0/reserved1 fail closed
        mut_q0 = bytearray(blob_v2_two)
        mut_q0[MONGREL_KV_HEADER_BYTES + 4] = 0
        with pytest.raises(MongrelKvCodecError, match="layer_quant_id"):
            parse_mongrel_kv(bytes(mut_q0))
        for res_off in (6, 7):
            mut_r = bytearray(blob_v2_two)
            mut_r[MONGREL_KV_HEADER_BYTES + res_off] = 1
            with pytest.raises(MongrelKvCodecError, match="reserved"):
                parse_mongrel_kv(bytes(mut_r))

    @pytest.mark.parametrize(
        "model_name,total_layers,global_layers,swa_heads,global_heads,swa_hd,global_hd",
        [
            (
                "gemma-4-26B-A4B-30L",
                30,
                [5, 11, 17, 23, 29],
                8,
                2,
                256,
                512,
            ),
            (
                "gemma-4-31B-60L",
                60,
                [5, 11, 17, 23, 29, 35, 41, 47, 53, 59],
                8,
                2,
                256,
                512,
            ),
            (
                "gemma-4-E2B-15L-owners",
                15,
                [4, 9, 14],
                4,
                2,
                256,
                512,
            ),
        ],
    )
    def test_gemma4_fail_closed_partial_rejection_and_generic_global_roundtrip(
        self,
        tmp_path: Path,
        published_test_runtime,
        model_name: str,
        total_layers: int,
        global_layers: list[int],
        swa_heads: int,
        global_heads: int,
        swa_hd: int,
        global_hd: int,
    ):
        swa_layers = [i for i in range(total_layers) if i not in global_layers]
        swa_pool = SWAKVPool(
            size=32,
            size_swa=32,
            page_size=1,
            dtype=torch.float32,
            head_num=global_heads,
            head_dim=global_hd,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=global_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
            swa_kv_pool_kwargs={
                "page_size": 1,
                "enable_memory_saver": False,
                "device": "cpu",
                "head_num": swa_heads,
                "head_dim": swa_hd,
                "allocation_label": "SWA",
            },
        )
        # Seed every SWA buffer with distinct sentinel so we prove SWA is 100% untouched.
        for idx, (kb, vb) in enumerate(
            zip(swa_pool.swa_kv_pool.k_buffer, swa_pool.swa_kv_pool.v_buffer)
        ):
            kb.fill_(float(idx + 1) * 0.25)
            vb.fill_(-float(idx + 1) * 0.25)
        swa_k_before = [b.clone() for b in swa_pool.swa_kv_pool.k_buffer]
        swa_v_before = [b.clone() for b in swa_pool.swa_kv_pool.v_buffer]

        req_pool = ReqToTokenPool(
            size=8, row_width=64, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]

        n_tokens = 4
        src_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        dst_slots = torch.tensor([10, 11, 12, 13], dtype=torch.int64)

        # 1. Fail-closed rejection: Bolt 24L fa_5_11_17_23 MUST be rejected on Gemma 4 30L/60L/E2B!
        bolt_blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tokens,
            layers_kv=_make_bolt_fa4_layers(
                n_tokens=n_tokens, n_kv_heads=global_heads, head_dim=global_hd, seed=71
            ),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
        )
        bolt_page = parse_mongrel_kv(bolt_blob)
        expected_missing = [lid for lid in global_layers if lid not in (5, 11, 17, 23)]
        assert expected_missing, (
            f"{model_name} must differ from Bolt 4-layer global set"
        )

        bolt_path = tmp_path / f"{model_name}_bolt_fa4.mkkv"
        bolt_path.write_bytes(bolt_blob)
        policy = MongrelKvPolicy(allowed_dir=str(tmp_path))
        bolt_plan = resolve_request_pages(policy, mongrel_kv_page=bolt_path.name)
        assert bolt_plan is not None

        for buf in (*swa_pool.full_kv_pool.k_buffer, *swa_pool.full_kv_pool.v_buffer):
            buf.fill_(42.0)

        with pytest.raises(
            MongrelKvInjectionError,
            match=re.escape(f"missing={expected_missing}"),
        ):
            inject_mkkv_into_kv_pool(
                bolt_page,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=dst_slots,
            )
        with pytest.raises(
            MongrelKvInjectionError,
            match=re.escape(f"missing={expected_missing}"),
        ):
            apply_mongrel_kv_plan(
                bolt_plan,
                token_to_kv_pool=swa_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=dst_slots,
                policy=policy,
            )
        # Zero mutation on failed injection
        assert torch.all(req_pool.req_to_token[req_idx] == 0)
        for buf in (*swa_pool.full_kv_pool.k_buffer, *swa_pool.full_kv_pool.v_buffer):
            assert torch.all(buf == 42.0)

        # 2. Populate all global layers at src_slots -> extract with scope="auto" & "generic_global"
        rng = np.random.default_rng(100 + total_layers)
        for lid in global_layers:
            k_arr = rng.normal(0.0, 0.75, (n_tokens, global_heads, global_hd)).astype(
                np.float32
            )
            v_arr = rng.normal(0.0, 0.75, (n_tokens, global_heads, global_hd)).astype(
                np.float32
            )
            swa_pool.get_key_buffer(lid)[src_slots] = torch.from_numpy(k_arr)
            swa_pool.get_value_buffer(lid)[src_slots] = torch.from_numpy(v_arr)

        lastq8_restq4 = {
            lid: ("int8_g32" if lid == global_layers[-1] else "int4_g32")
            for lid in global_layers
        }
        blob_auto_v2, page_auto_v2 = extract_mkkv_from_kv_pool(
            token_to_kv_pool=swa_pool,
            slot_indices=src_slots,
            scope="auto",
            layer_quants=lastq8_restq4,
        )
        assert page_auto_v2.version == 2
        assert page_auto_v2.scope == "generic_global"
        assert page_auto_v2.scope_id == 8
        assert page_auto_v2.layer_ids == tuple(global_layers)
        assert page_auto_v2.layer_quants == lastq8_restq4
        assert not page_auto_v2.has_local_layers
        assert all(layer.is_global for layer in page_auto_v2.layers)

        blob_gen_v1, page_gen_v1 = extract_mkkv_from_kv_pool(
            token_to_kv_pool=swa_pool,
            slot_indices=src_slots,
            scope="generic_global",
            quant="bf16",
        )
        assert page_gen_v1.version == 1
        assert page_gen_v1.scope == "generic_global"
        assert page_gen_v1.scope_id == 8
        assert page_gen_v1.layer_ids == tuple(global_layers)
        assert all(layer.is_global for layer in page_gen_v1.layers)

        # 3. Inject generic_global v2 with non-zero pos_offset (Gemma-4 proportional RoPE rebase!)
        pos_offset = 12
        rope_map = {
            lid: RoPELayerParams(
                rope_dim=128,
                rope_base=1_000_000.0,
                proportional=True,
                is_neox_style=True,
            )
            for lid in global_layers
        }
        res = inject_mkkv_into_kv_pool(
            page_auto_v2,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=dst_slots,
            pos_offset=pos_offset,
            rope_params_by_layer=rope_map,
        )
        assert res.layers_written == tuple(global_layers)
        assert res.n_tokens == n_tokens
        assert res.pos_offset == pos_offset
        assert (
            req_pool.req_to_token[req_idx, pos_offset : pos_offset + n_tokens].tolist()
            == dst_slots.tolist()
        )
        for layer in page_auto_v2.layers:
            k_raw, v_exp = dequantize_mkkv_layer(layer, n_tokens, global_heads)
            k_exp = rebase_rope_keys_f32(
                k_raw, delta_pos=pos_offset, params=rope_map[layer.layer_id]
            )
            k_got, v_got = swa_pool.get_kv_buffer(layer.layer_id)
            np.testing.assert_allclose(k_got[dst_slots].numpy(), k_exp, atol=1e-5)
            np.testing.assert_allclose(v_got[dst_slots].numpy(), v_exp, atol=1e-6)

        # Also verify end-to-end apply_mongrel_kv_plan with generic_global v1 + v2 pages!
        gen_path = tmp_path / f"{model_name}_gen_v2.mkkv"
        gen_path.write_bytes(blob_auto_v2)
        gen_plan = resolve_request_pages(policy, mongrel_kv_page=gen_path.name)
        assert gen_plan is not None
        assert gen_plan.pages[0].scope_id == 8
        req_idx2 = req_pool.alloc_rows(1)[0]
        dst_slots2 = torch.tensor([18, 19, 20, 21], dtype=torch.int64)
        plan_res = apply_mongrel_kv_plan(
            gen_plan,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx2,
            slot_indices=dst_slots2,
            policy=policy,
            rope_params_by_layer=rope_map,
            scrub_unpopulated_swa=False,
        )
        assert len(plan_res) == 1
        assert plan_res[0].layers_written == tuple(global_layers)

        # ALL SWA layers (25 on 30L, 50 on 60L, 12 on E2B) stay 100% bit-exact untouched!
        for b_before, b_after in zip(swa_k_before, swa_pool.swa_kv_pool.k_buffer):
            assert torch.equal(b_before, b_after)
        for b_before, b_after in zip(swa_v_before, swa_pool.swa_kv_pool.v_buffer):
            assert torch.equal(b_before, b_after)

        # Also verify that Gemma 4 30L page (5 global layers) fails closed if fed to 60L!
        if total_layers == 60:
            g30_lids = (5, 11, 17, 23, 29)
            g30_blob = encode_mongrel_kv_v1(
                scope="generic_global",
                quant="bf16",
                n_tokens=n_tokens,
                layers_kv={
                    lid: (
                        swa_pool.get_key_buffer(lid)[src_slots].numpy(),
                        swa_pool.get_value_buffer(lid)[src_slots].numpy(),
                    )
                    for lid in g30_lids
                },
                n_kv_heads=global_heads,
            )
            g30_page = parse_mongrel_kv(g30_blob)
            with pytest.raises(
                MongrelKvInjectionError,
                match=re.escape("missing=[35, 41, 47, 53, 59]"),
            ):
                inject_mkkv_into_kv_pool(
                    g30_page,
                    token_to_kv_pool=swa_pool,
                    req_to_token_pool=req_pool,
                    req_pool_idx=req_idx,
                    slot_indices=dst_slots,
                )

    def test_pure_gqa_48l_and_bolt_auto_scope_selection(self, published_test_runtime):
        # 1. Pure-GQA 48L (e.g. Hy-MT3 48L): scope="auto" discovers 0..47 -> generic_global (scope_id=8)
        n_layers = 48
        n_tokens = 3
        n_kv_heads = 4
        head_dim = 64
        mha_pool = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.float32,
            head_num=n_kv_heads,
            head_dim=head_dim,
            layer_num=n_layers,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=32, device="cpu", enable_memory_saver=False
        )
        req_idx = req_pool.alloc_rows(1)[0]
        src_slots = torch.tensor([1, 2, 3], dtype=torch.int64)
        dst_slots = torch.tensor([10, 11, 12], dtype=torch.int64)

        rng = np.random.default_rng(4848)
        for lid in range(n_layers):
            mha_pool.k_buffer[lid][src_slots] = torch.from_numpy(
                rng.normal(0.0, 0.5, (n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                )
            )
            mha_pool.v_buffer[lid][src_slots] = torch.from_numpy(
                rng.normal(0.0, 0.5, (n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                )
            )

        # Partial Bolt fa_5_11_17_23 fails closed on 48L pure-GQA pool
        bolt_blob = encode_mongrel_kv_v1(
            scope="fa_5_11_17_23",
            quant="bf16",
            n_tokens=n_tokens,
            layers_kv=_make_bolt_fa4_layers(
                n_tokens=n_tokens, n_kv_heads=n_kv_heads, head_dim=head_dim, seed=7
            ),
            n_kv_heads=n_kv_heads,
        )
        with pytest.raises(MongrelKvInjectionError, match="100% of target pool"):
            inject_mkkv_into_kv_pool(
                parse_mongrel_kv(bolt_blob),
                token_to_kv_pool=mha_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=req_idx,
                slot_indices=dst_slots,
            )

        # Full 48L generic_global extract (scope="auto") + inject + NeoX RoPE rebase
        blob_48, page_48 = extract_mkkv_from_kv_pool(
            token_to_kv_pool=mha_pool,
            slot_indices=src_slots,
            scope="auto",
            layer_quants={
                lid: ("int8_g32" if lid == n_layers - 1 else "int4_g32")
                for lid in range(n_layers)
            },
        )
        assert page_48.scope == "generic_global"
        assert page_48.scope_id == 8
        assert page_48.layer_ids == tuple(range(n_layers))
        assert all(layer.is_global for layer in page_48.layers)

        rope_map = {
            lid: RoPELayerParams(
                rope_dim=head_dim,
                rope_base=1_000_000.0,
                proportional=False,
                is_neox_style=True,
            )
            for lid in range(n_layers)
        }
        res = inject_mkkv_into_kv_pool(
            page_48,
            token_to_kv_pool=mha_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=dst_slots,
            pos_offset=7,
            rope_params_by_layer=rope_map,
        )
        assert res.layers_written == tuple(range(n_layers))
        for lid in (0, 23, 47):
            k_raw, v_exp = dequantize_mkkv_layer(
                page_48.layers[lid], n_tokens, n_kv_heads
            )
            k_exp = rebase_rope_keys_f32(k_raw, delta_pos=7, params=rope_map[lid])
            np.testing.assert_allclose(
                mha_pool.k_buffer[lid][dst_slots].numpy(), k_exp, atol=1e-5
            )
            np.testing.assert_allclose(
                mha_pool.v_buffer[lid][dst_slots].numpy(), v_exp, atol=1e-6
            )

        # 2. Bolt 24L SWAKVPool with scope="auto" preserves legacy scope_id=4 (fa_5_11_17_23)
        bolt_global = [5, 11, 17, 23]
        bolt_pool = SWAKVPool(
            size=16,
            size_swa=16,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=512,
            swa_attention_layer_ids=[i for i in range(24) if i not in bolt_global],
            full_attention_layer_ids=bolt_global,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        _, bolt_auto_page = extract_mkkv_from_kv_pool(
            token_to_kv_pool=bolt_pool,
            slot_indices=torch.tensor([1, 2], dtype=torch.int64),
            scope="auto",
            quant="bf16",
            strict_bolt_geometry=True,
        )
        assert bolt_auto_page.scope == "fa_5_11_17_23"
        assert bolt_auto_page.scope_id == 4

        # Explicit scope="generic_global" with strict_bolt_geometry=True fails closed
        with pytest.raises(MongrelKvCodecError, match="strict_bolt_geometry"):
            extract_mkkv_from_kv_pool(
                token_to_kv_pool=bolt_pool,
                slot_indices=torch.tensor([1, 2], dtype=torch.int64),
                scope="generic_global",
                quant="bf16",
                strict_bolt_geometry=True,
            )


# ---------------------------------------------------------------------------
# 11. Wave 1 Cross-Engine Audit Fixes (Issues 3, 4, 5, 6, 7, 8, 11 + F2-F10)
# ---------------------------------------------------------------------------


class TestWave1MongrelKvAuditFixes:
    def test_issue3_worker_verifies_both_crc32_and_sha256_on_disk_reload(
        self, tmp_path: Path, monkeypatch
    ):
        """Worker load_verified_page_payload MUST verify both CRC32 and SHA-256
        on every disk read; digest reuse is permitted only when backed by an
        explicit in-process immutable bytes object."""
        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.mongrelkv import VerifiedMongrelKvPage

        rng = np.random.default_rng(3003)
        k = rng.normal(0.0, 0.3, (2, 2, 64)).astype(np.float32)
        v = rng.normal(0.0, 0.3, (2, 2, 64)).astype(np.float32)
        blob = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=2,
            layers_kv={0: (k, v)},
        )
        (tmp_path / "sec.mkkv").write_bytes(blob)
        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        plan = resolve_request_pages(pol, mongrel_kv_page="sec.mkkv")
        assert plan is not None
        ref = plan.pages[0]

        # Tamper ONLY the pinned crc32 (SHA-256 still matches disk!): MUST fail closed!
        bad_crc_ref = VerifiedMongrelKvPage(
            page_kind=ref.page_kind,
            canonical_path=ref.canonical_path,
            pos_offset=ref.pos_offset,
            n_tokens=ref.n_tokens,
            sha256=ref.sha256,
            crc32=ref.crc32 ^ 0x1,
            scope_id=ref.scope_id,
            rel_path=ref.rel_path,
            layer_ids=ref.layer_ids,
            has_local_layers=ref.has_local_layers,
        )
        with pytest.raises(MongrelKvSecurityError, match="CRC32"):
            load_verified_page_payload(pol, bad_crc_ref, validate_numeric=False)

        # Passing precomputed_verified_digests WITHOUT raw_blob_override MUST NOT skip disk verification.
        with pytest.raises(MongrelKvSecurityError, match="CRC32"):
            load_verified_page_payload(
                pol,
                bad_crc_ref,
                validate_numeric=False,
                precomputed_verified_digests=(ref.sha256, ref.crc32 ^ 0x1),
            )

        # Explicit immutable in-process bytes override reuses verified digests without re-hashing.
        sha_calls = 0
        crc_calls = 0
        orig_sha = mk_mod.compute_sha256_hex
        orig_crc = mk_mod.compute_crc32

        def _c_sha(b):
            nonlocal sha_calls
            sha_calls += 1
            return orig_sha(b)

        def _c_crc(b):
            nonlocal crc_calls
            crc_calls += 1
            return orig_crc(b)

        monkeypatch.setattr(mk_mod, "compute_sha256_hex", _c_sha)
        monkeypatch.setattr(mk_mod, "compute_crc32", _c_crc)

        loaded = load_verified_page_payload(
            pol,
            ref,
            validate_numeric=False,
            raw_blob_override=blob,
            precomputed_verified_digests=(ref.sha256, ref.crc32),
        )
        assert loaded.n_tokens == 2
        assert sha_calls == 0
        assert crc_calls == 0

    def test_issue5_sparse_global_mkkv_persistent_swa_min_pos_zero_dilution(
        self, tmp_path: Path
    ):
        """Sparse global-only MKKV MUST set persistent req_to_token_pool.swa_min_pos
        and produce exact zero softmax dilution on SWA layers during extend & decode."""
        from sglang.srt.layers.attention.torch_native_backend import (
            TorchNativeAttnBackend,
        )
        from sglang.srt.mem_cache.mongrelkv_kernels import prepare_swa_window_lens

        rng = np.random.default_rng(5005)
        n_prefix, n_suffix, n_kv_heads, head_dim = 4, 4, 2, 64
        full_layers = [1, 3]
        swa_layers = [0, 2]
        blob = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=n_prefix,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.3, (n_prefix, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                    rng.normal(0.0, 0.3, (n_prefix, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                )
                for lid in full_layers
            },
        )
        (tmp_path / "sparse.mkkv").write_bytes(blob)
        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        plan = resolve_request_pages(pol, mongrel_kv_page="sparse.mkkv")
        assert plan is not None

        swa_pool = SWAKVPool(
            size=32,
            size_swa=32,
            page_size=1,
            dtype=torch.float32,
            head_num=n_kv_heads,
            head_dim=head_dim,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=full_layers,
            device="cpu",
            enable_memory_saver=False,
            enable_kv_cache_copy=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=32, device="cpu", enable_memory_saver=False
        )
        req_idx = 1
        prefix_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        suffix_slots = torch.tensor([5, 6, 7, 8], dtype=torch.int64)
        req_pool.req_to_token[req_idx, :n_prefix] = prefix_slots.to(torch.int32)
        req_pool.req_to_token[req_idx, n_prefix : n_prefix + n_suffix] = (
            suffix_slots.to(torch.int32)
        )

        # Put non-zero sentinel values in SWA prefix slots [1..4] to verify they are
        # masked out by swa_min_pos rather than diluted into attention.
        for lid in swa_layers:
            k_swa, v_swa = swa_pool.get_kv_buffer(lid)
            k_swa[prefix_slots] = 0.0
            v_swa[prefix_slots] = 0.0

        apply_mongrel_kv_plan(
            plan,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=req_idx,
            slot_indices=prefix_slots,
            policy=pol,
        )
        assert req_pool.has_active_swa_min_pos is True
        assert int(req_pool.swa_min_pos[req_idx].item()) == n_prefix

        # Verify exact zero softmax dilution on SWA layer 0 via TorchNativeAttnBackend
        # during EXTEND (suffix positions [4..8)) and DECODE (position 8).
        torch.manual_seed(55)
        q_ext = torch.randn((n_suffix, n_kv_heads, head_dim), dtype=torch.float32)
        k_suf = torch.randn((n_suffix, n_kv_heads, head_dim), dtype=torch.float32)
        v_suf = torch.randn((n_suffix, n_kv_heads, head_dim), dtype=torch.float32)
        k_swa0, v_swa0 = swa_pool.get_kv_buffer(0)
        k_swa0[suffix_slots] = k_suf
        v_swa0[suffix_slots] = v_suf

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=n_kv_heads,
            tp_k_head_num=n_kv_heads,
            tp_v_head_num=n_kv_heads,
            head_dim=head_dim,
            v_head_dim=head_dim,
            scaling=head_dim**-0.5,
            logit_cap=0.0,
            sliding_window_size=16,
            k_scale=None,
            v_scale=None,
            k_scale_float=None,
            v_scale_float=None,
        )
        backend = object.__new__(TorchNativeAttnBackend)
        backend.req_to_token_pool = req_pool
        req_pool_indices = torch.tensor([req_idx], dtype=torch.int64)
        seq_lens_ext = torch.tensor([n_prefix + n_suffix], dtype=torch.int32)
        extend_prefix_lens = torch.tensor([n_prefix], dtype=torch.int32)
        extend_seq_lens = torch.tensor([n_suffix], dtype=torch.int32)
        out_ext = torch.empty_like(q_ext)
        backend._run_sdpa_forward_extend(
            q_ext,
            out_ext,
            k_swa0,
            v_swa0,
            req_pool.req_to_token,
            req_pool_indices,
            seq_lens_ext,
            extend_prefix_lens,
            extend_seq_lens,
            scaling=layer.scaling,
            causal=True,
            sliding_window_size=16,
        )
        # Standalone reference: pure causal attention over suffix [0..4) ONLY!
        ref_ext = (
            torch.nn.functional.scaled_dot_product_attention(
                q_ext.transpose(0, 1).unsqueeze(0),
                k_suf.transpose(0, 1).unsqueeze(0),
                v_suf.transpose(0, 1).unsqueeze(0),
                is_causal=True,
                scale=layer.scaling,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        torch.testing.assert_close(out_ext, ref_ext, atol=1e-5, rtol=1e-5)

        # Compare against old zero-KV dilution (swa_min_pos = 0): MUST diverge!
        req_pool.clear_swa_min_pos(req_idx)
        out_diluted = torch.empty_like(q_ext)
        backend._run_sdpa_forward_extend(
            q_ext,
            out_diluted,
            k_swa0,
            v_swa0,
            req_pool.req_to_token,
            req_pool_indices,
            seq_lens_ext,
            extend_prefix_lens,
            extend_seq_lens,
            scaling=layer.scaling,
            causal=True,
            sliding_window_size=16,
        )
        assert float((out_diluted - ref_ext).abs().max().item()) > 1e-2

        # Restore swa_min_pos and verify DECODE (1 new token at slot 9, pos 8)
        req_pool.set_swa_min_pos(req_idx, n_prefix)
        decode_slot = 9
        req_pool.req_to_token[req_idx, n_prefix + n_suffix] = decode_slot
        q_dec = torch.randn((1, n_kv_heads, head_dim), dtype=torch.float32)
        k_dec = torch.randn((1, n_kv_heads, head_dim), dtype=torch.float32)
        v_dec = torch.randn((1, n_kv_heads, head_dim), dtype=torch.float32)
        k_swa0[decode_slot] = k_dec[0]
        v_swa0[decode_slot] = v_dec[0]
        seq_lens_dec = torch.tensor([n_prefix + n_suffix + 1], dtype=torch.int32)
        out_dec = torch.empty_like(q_dec)
        backend._run_sdpa_forward_decode(
            q_dec,
            out_dec,
            k_swa0,
            v_swa0,
            req_pool.req_to_token,
            req_pool_indices,
            seq_lens_dec,
            scaling=layer.scaling,
            causal=False,
            sliding_window_size=16,
        )
        k_live_all = torch.cat([k_suf, k_dec], dim=0)
        v_live_all = torch.cat([v_suf, v_dec], dim=0)
        ref_dec = (
            torch.nn.functional.scaled_dot_product_attention(
                q_dec.transpose(0, 1).unsqueeze(0),
                k_live_all.transpose(0, 1).unsqueeze(0),
                v_live_all.transpose(0, 1).unsqueeze(0),
                is_causal=False,
                scale=layer.scaling,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        torch.testing.assert_close(out_dec, ref_dec, atol=1e-5, rtol=1e-5)

        # Freeing the row clears swa_min_pos automatically.
        req_pool.free_rows([req_idx])
        assert int(req_pool.swa_min_pos[req_idx].item()) == 0
        assert req_pool.has_active_swa_min_pos is False

        # Verify persistent device-side Triton prepare_swa_window_lens on CPU + CUDA.
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
            sl = torch.tensor([10, 10, 20, 4], dtype=torch.int32, device=dev)
            mp = torch.tensor([0, 4, 2, 8], dtype=torch.int32, device=dev)
            w_lens, s_pos = prepare_swa_window_lens(
                req_pool_indices=rp,
                seq_lens=sl,
                sliding_window_size=8,
                swa_min_pos=mp,
            )
            assert w_lens.cpu().tolist() == [8, 6, 8, 0]
            assert s_pos.cpu().tolist() == [2, 4, 12, 4]

    def test_f2_phase2_rollback_journal_restores_kv_req_to_token_and_mamba(
        self, tmp_path: Path, monkeypatch
    ):
        """Mid-commit failure in Phase 2 MUST roll back all earlier KV layers,
        req_to_token writes, swa_min_pos, and MambaPool state (F2)."""
        import sglang.srt.mem_cache.mongrelkv_kernels as mk_k
        from sglang.srt.mem_cache.mongrelkv import slice_mongrel_kv_plan

        rng = np.random.default_rng(2002)
        n_tokens, n_kv_heads, head_dim = 4, 2, 64
        blob = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=n_tokens,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.4, (n_tokens, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                    rng.normal(0.0, 0.4, (n_tokens, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                )
                for lid in (0, 1)
            },
        )
        (tmp_path / "rb.mkkv").write_bytes(blob)
        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        plan = resolve_request_pages(pol, mongrel_kv_page="rb.mkkv")
        assert plan is not None
        sliced = slice_mongrel_kv_plan(plan, start_token=2)

        mha_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float32,
            head_num=n_kv_heads,
            head_dim=head_dim,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        for lid in (0, 1):
            mha_pool.k_buffer[lid].fill_(7.25)
            mha_pool.v_buffer[lid].fill_(-3.5)

        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        req_pool.req_to_token[1, 0] = 11
        req_pool.req_to_token[1, 1] = 12
        req_pool.req_to_token[1, 2] = 99
        req_pool.req_to_token[1, 3] = 100

        # Mutate layer 0 through the real scatter helper (populating rollback_journal),
        # then raise mid-scatter on layer 1!
        real_scatter = mk_k.scatter_kv_layers_batched

        def _boom_scatter(dst_buffers, src_tensors, slot_indices, **kwargs):
            real_scatter(
                dst_buffers[:1],
                src_tensors[:1],
                slot_indices,
                is_hnd=kwargs.get("is_hnd", False),
                page_size=kwargs.get("page_size", 1),
                rollback_journal=kwargs.get("rollback_journal"),
            )
            raise RuntimeError("simulated mid-scatter GPU error")

        monkeypatch.setattr(mk_k, "scatter_kv_layers_batched", _boom_scatter)

        with pytest.raises(RuntimeError, match="simulated mid-scatter"):
            apply_mongrel_kv_plan(
                sliced,
                token_to_kv_pool=mha_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=1,
                slot_indices=torch.tensor([5, 6], dtype=torch.int64),
                policy=pol,
            )

        # Touched KV slots [5, 6] on layer 0 MUST be scrubbed to 0.0 (zero partial
        # residue), untouched slots keep 7.25/-3.5, pre-existing [0, 2) preserved,
        # and [2, 4) restored to [99, 100]!
        assert torch.all(mha_pool.k_buffer[0][torch.tensor([5, 6])] == 0.0)
        assert torch.all(mha_pool.k_buffer[0][torch.tensor([0, 1, 2, 3, 4, 7])] == 7.25)
        assert torch.all(mha_pool.v_buffer[0] == -3.5)
        assert req_pool.req_to_token[1, :4].tolist() == [11, 12, 99, 100]

        # Now test MHSP rollback (MambaPool conv + temporal restored on KV scatter crash).
        sample_mhsp = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=4)
        mhsp_blob = encode_mhsp_page(sample_mhsp, recurrent_quant="int8_g32")
        (tmp_path / "rb.mhsp").write_bytes(mhsp_blob)
        mhsp_plan = resolve_request_pages(pol, mongrel_kv_page="rb.mhsp")
        assert mhsp_plan is not None
        h_mhsp = sample_mhsp.header
        hy_kv = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float32,
            head_num=h_mhsp.n_kv_heads,
            head_dim=h_mhsp.head_dim,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
        )
        hy_kv.k_buffer[0].fill_(2.5)
        hy_kv.v_buffer[0].fill_(1.5)
        hy_req_pool = _make_hybrid_req_pool(
            num_slots=4,
            row_width=16,
            mamba_layers=[1],
            conv_dim=h_mhsp.gdn_c,
            conv_kernel=h_mhsp.gdn_dconv,
            ssm_n_heads=h_mhsp.gdn_nv,
            ssm_head_dim=h_mhsp.gdn_dv,
            ssm_state_size=h_mhsp.gdn_dk,
        )
        for conv_buf in hy_req_pool.mamba_pool.mamba_cache.conv:
            conv_buf.fill_(9.0)
        hy_req_pool.mamba_pool.mamba_cache.temporal.fill_(-4.0)
        hy_req_pool.req_to_token[2, :4] = 77
        with pytest.raises(RuntimeError, match="simulated mid-scatter"):
            apply_mongrel_kv_plan(
                mhsp_plan,
                token_to_kv_pool=hy_kv,
                req_to_token_pool=hy_req_pool,
                req_pool_idx=2,
                slot_indices=torch.tensor([3, 4, 5, 6], dtype=torch.int64),
                mamba_slot_idx=1,
                policy=pol,
            )
        # Touched Mamba slot 1 and KV slots [3..6] MUST be scrubbed to 0.0 while
        # unrelated Mamba slots (0, 2, 3) and KV slots stay completely untouched!
        for conv_buf in hy_req_pool.mamba_pool.mamba_cache.conv:
            assert torch.all(conv_buf[:, 1] == 0.0)
            assert torch.all(conv_buf[:, 0] == 9.0)
        assert torch.all(hy_req_pool.mamba_pool.mamba_cache.temporal[:, 1] == 0.0)
        assert torch.all(hy_req_pool.mamba_pool.mamba_cache.temporal[:, 2] == -4.0)
        assert torch.all(hy_req_pool.req_to_token[2, :4] == 77)
        assert torch.all(hy_kv.k_buffer[0][torch.tensor([3, 4, 5, 6])] == 0.0)
        assert torch.all(hy_kv.k_buffer[0][torch.tensor([0, 1, 2, 7])] == 2.5)

    def test_issue4_pure_gqa_salted_radix_cache_and_partial_overlap_rope_no_double_shift(
        self, tmp_path: Path, published_test_runtime
    ):
        """Pure-GQA full-layer MKKV enables salted RadixCache isolation, skips
        injection on full HBM hit, and slice-injects partial overlap without
        double-shifting RoPE delta_pos = pos_offset - captured_token_origin."""
        from sglang.srt.mem_cache.allocation import alloc_for_extend
        from sglang.srt.mem_cache.mongrelkv import (
            is_pure_gqa_mongrel_kv_eligible,
            slice_mongrel_kv_plan,
        )

        rng = np.random.default_rng(4004)
        n_layers, n_kv_heads, head_dim = 2, 2, 64
        p1_toks, p2_toks = 4, 4
        blob1 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=p1_toks,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.3, (p1_toks, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                    rng.normal(0.0, 0.3, (p1_toks, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                )
                for lid in range(n_layers)
            },
        )
        blob2 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="bf16",
            n_tokens=p2_toks,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.3, (p2_toks, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                    rng.normal(0.0, 0.3, (p2_toks, n_kv_heads, head_dim)).astype(
                        np.float32
                    ),
                )
                for lid in range(n_layers)
            },
        )
        (tmp_path / "p1.mkkv").write_bytes(blob1)
        (tmp_path / "p2.mkkv").write_bytes(blob2)

        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        plan_t1 = resolve_request_pages(
            pol,
            mongrel_kv_pages=[
                {
                    "path": "p1.mkkv",
                    "pos_offset": 0,
                    "captured_token_origin": 0,
                    "tenant_id": "tenant-alpha",
                },
                {
                    "path": "p2.mkkv",
                    "pos_offset": 4,
                    "captured_token_origin": 1,
                    "tenant_id": "tenant-alpha",
                },
            ],
        )
        plan_t2 = resolve_request_pages(
            pol,
            mongrel_kv_pages=[
                {
                    "path": "p1.mkkv",
                    "pos_offset": 0,
                    "captured_token_origin": 0,
                    "tenant_id": "tenant-beta",
                },
                {
                    "path": "p2.mkkv",
                    "pos_offset": 4,
                    "captured_token_origin": 1,
                    "tenant_id": "tenant-beta",
                },
            ],
        )
        assert plan_t1 is not None and plan_t2 is not None
        assert plan_t1.is_pure_attention_mkkv is True
        assert plan_t1.radix_cache_salt != plan_t2.radix_cache_salt

        pure_gqa_cfg = SimpleNamespace(
            is_hybrid_swa=False,
            is_hybrid_linear=False,
            is_hybrid=False,
            sliding_window_size=None,
            is_encoder_decoder=False,
            use_mla=False,
            num_hidden_layers=n_layers,
        )
        swa_cfg = SimpleNamespace(
            is_hybrid_swa=True,
            is_hybrid_linear=False,
            is_hybrid=False,
            sliding_window_size=512,
            is_encoder_decoder=False,
            use_mla=False,
            num_hidden_layers=n_layers,
        )
        assert (
            is_pure_gqa_mongrel_kv_eligible(plan_t1, model_config=pure_gqa_cfg) is True
        )
        assert is_pure_gqa_mongrel_kv_eligible(plan_t1, model_config=swa_cfg) is False

        # Verify Req + RadixCache full hit, cross-tenant isolation, and partial overlap!
        kv_pool = MHATokenToKVPool(
            size=64,
            page_size=1,
            dtype=torch.float32,
            head_num=n_kv_heads,
            head_dim=head_dim,
            layer_num=n_layers,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=64,
            dtype=torch.float32,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        req_pool = ReqToTokenPool(
            size=8, row_width=32, device="cpu", enable_memory_saver=False
        )
        tree_cache = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                disable=False,
            )
        )
        assert (
            is_pure_gqa_mongrel_kv_eligible(
                plan_t1, model_config=pure_gqa_cfg, tree_cache=tree_cache
            )
            is True
        )

        # Cold request: inserts [0]*8 + [101, 102] under tenant-alpha's salt
        req1 = Req(
            rid="gqa-cold",
            origin_input_text="",
            origin_input_ids=[101, 102],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_t1,
            allow_mongrel_kv_radix_cache=True,
        )
        assert req1.skip_radix_cache_insert is False
        assert req1.cache_salt == plan_t1.radix_cache_salt
        req1.init_next_round_input(tree_cache)
        assert req1.mongrel_kv_inject_start_pos == 0
        assert req1.prefix_len == 8

        # Simulate inserting [0]*8 prefix slots into RadixCache under tenant-alpha salt
        from array import array as _arr

        from sglang.srt.mem_cache.base_prefix_cache import InsertParams

        inserted_slots = allocator.alloc(8).to(torch.int64)
        tree_cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=_arr("q", [0] * 8),
                    cache_salt=plan_t1.radix_cache_salt,
                ),
                value=inserted_slots,
            )
        )

        # Warm request with SAME tenant & plan: FULL HBM hit -> start_pos == 8, 0 remaining!
        req_warm = Req(
            rid="gqa-warm",
            origin_input_text="",
            origin_input_ids=[201, 202],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_t1,
            allow_mongrel_kv_radix_cache=True,
        )
        req_warm.init_next_round_input(tree_cache)
        assert req_warm.mongrel_kv_inject_start_pos == 8
        assert req_warm.prefix_len == 8

        # Different tenant: ZERO match despite identical placeholder token IDs!
        req_other = Req(
            rid="gqa-other-tenant",
            origin_input_text="",
            origin_input_ids=[201, 202],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_t2,
            allow_mongrel_kv_radix_cache=True,
        )
        req_other.init_next_round_input(tree_cache)
        assert req_other.mongrel_kv_inject_start_pos == 0

        # Partial overlap (6 of 8 tokens resident in RadixCache -> slices inside p2 at offset 2!)
        tree_cache.reset()
        partial_slots = allocator.alloc(6).to(torch.int64)
        tree_cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=_arr("q", [0] * 6),
                    cache_salt=plan_t1.radix_cache_salt,
                ),
                value=partial_slots,
            )
        )
        req_part = Req(
            rid="gqa-partial",
            origin_input_text="",
            origin_input_ids=[301, 302],
            sampling_params=SamplingParams(max_new_tokens=4),
            mongrel_kv_plan=plan_t1,
            allow_mongrel_kv_radix_cache=True,
        )
        req_part.init_next_round_input(tree_cache)
        assert req_part.mongrel_kv_inject_start_pos == 6
        assert req_part.prefix_len == 8

        # Verify slice_mongrel_kv_plan preserves original pos_offset=4 & captured_token_origin=1
        # so RoPE delta_pos = 4 - 1 = 3 (NEVER double-shifted to 6 - 1 = 5!).
        sliced_plan = slice_mongrel_kv_plan(plan_t1, start_token=6)
        assert sliced_plan.inject_start_pos == 6
        assert sliced_plan.effective_load_tokens == 2
        assert len(sliced_plan.pages) == 1
        sp = sliced_plan.pages[0]
        assert sp.pos_offset == 4
        assert sp.captured_token_origin == 1
        assert sp.source_token_start == 2
        assert sp.load_token_count == 2

        rope_map = {
            lid: RoPELayerParams(
                rope_dim=head_dim,
                rope_base=1_000_000.0,
                proportional=False,
                is_neox_style=True,
            )
            for lid in range(n_layers)
        }
        full_slots = torch.arange(1, 9, dtype=torch.int64)
        slice_slots = torch.arange(20, 22, dtype=torch.int64)
        pool_full = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.float32,
            head_num=n_kv_heads,
            head_dim=head_dim,
            layer_num=n_layers,
            device="cpu",
            enable_memory_saver=False,
        )
        apply_mongrel_kv_plan(
            plan_t1,
            token_to_kv_pool=pool_full,
            req_to_token_pool=req_pool,
            req_pool_idx=1,
            slot_indices=full_slots,
            policy=pol,
            rope_params_by_layer=rope_map,
        )
        # Pre-populate [0, 6) in row 2 with sentinel slots to confirm they are preserved.
        req_pool.req_to_token[2, :6] = torch.arange(10, 16, dtype=torch.int32)
        apply_mongrel_kv_plan(
            sliced_plan,
            token_to_kv_pool=pool_full,
            req_to_token_pool=req_pool,
            req_pool_idx=2,
            slot_indices=slice_slots,
            policy=pol,
            rope_params_by_layer=rope_map,
        )
        assert req_pool.req_to_token[2, :6].tolist() == [10, 11, 12, 13, 14, 15]
        assert req_pool.req_to_token[2, 6:8].tolist() == [20, 21]
        for lid in range(n_layers):
            torch.testing.assert_close(
                pool_full.k_buffer[lid][slice_slots],
                pool_full.k_buffer[lid][full_slots[6:8]],
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                pool_full.v_buffer[lid][slice_slots],
                pool_full.v_buffer[lid][full_slots[6:8]],
                atol=1e-6,
                rtol=1e-6,
            )

        # Verify alloc_for_extend allocates ONLY the 2 uninjected tail slots for partial overlap!
        req_part.extend_end = len(req_part.origin_input_ids)
        avail_before = allocator.available_size()
        fake_batch = SimpleNamespace(
            reqs=[req_part],
            tree_cache=tree_cache,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            prefix_lens=[req_part.prefix_len],
            extend_lens=[req_part.extend_end - req_part.prefix_len],
            extend_num_tokens=req_part.extend_end - req_part.prefix_len,
            seq_lens=torch.tensor([req_part.extend_end], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([req_part.extend_end], dtype=torch.int32),
            device="cpu",
            hisparse_coordinator=None,
            is_dllm=lambda: False,
            maybe_evict_swa=lambda: None,
        )
        out_loc, _, _ = alloc_for_extend(fake_batch)
        assert out_loc.numel() == 2  # live suffix [301, 302]
        assert req_part.mongrel_kv_prefix_slots is not None
        assert req_part.mongrel_kv_prefix_slots.numel() == 2  # ONLY [6, 8) allocated!
        assert (
            avail_before - allocator.available_size() == 4
        )  # 2 tail-inject + 2 extend

    def test_issue6_and_f5_zero_dequant_scheduler_metadata_cache_and_packed_tok_hist(
        self, tmp_path: Path, monkeypatch
    ):
        """Scheduler path MUST inspect MHSP/CHSP with zero CPU recurrent dequant,
        default immutable_page_cache=False, detect same-mtime TOCTOU overwrites,
        support opt-in immutable caching with invalidation, and pack tok_hist at
        exact 4 B/tok (F5)."""
        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.mongrelkv import (
            invalidate_immutable_page_cache,
            match_tok_hist_prefix_le32,
            pack_tok_hist_le32,
            parse_mongrelkv_page_metadata,
        )

        # Default immutable_page_cache MUST be False in both Policy and ServerArgs.
        default_pol = MongrelKvPolicy(allowed_dir=str(tmp_path))
        assert default_pol.immutable_page_cache is False
        from sglang.srt.arg_groups.fields.memory import Memory

        mem_defaults = Memory()
        assert mem_defaults.mongrel_kv_immutable_page_cache is False

        # Packed tok_hist exact 4 B/tok + overflow-safe matching (F5)
        toks = [11, 22, 33, 44]
        packed = pack_tok_hist_le32(toks)
        assert len(packed) == 4 * len(toks)
        assert match_tok_hist_prefix_le32(packed, [11, 22, 33, 44, 55]) is True
        assert match_tok_hist_prefix_le32(packed, [11, 22, 99, 44]) is False
        assert match_tok_hist_prefix_le32(packed, [11, 22, 33]) is False
        assert match_tok_hist_prefix_le32(packed, [-1, 22, 33, 44]) is False
        assert match_tok_hist_prefix_le32(packed, [1 << 40, 22, 33, 44]) is False

        # Build an int8_g32 MHSP page and verify scheduler resolution does ZERO CPU GDN dequant!
        sample_mhsp = _make_sample_mhsp(kv_type=MHSP_KV_TYPE_F16, head_dim=64, n_pos=4)
        toks = sample_mhsp.tok_hist.tolist()
        mhsp_blob = encode_mhsp_page(sample_mhsp, recurrent_quant="int8_g32")
        p_mhsp = tmp_path / "sched30.mhsp"
        p_mhsp.write_bytes(mhsp_blob)

        dequant_calls = 0
        orig_dq = mk_mod.decode_hybrid_recurrent_state

        def _spy_dq(*a, **kw):
            nonlocal dequant_calls
            dequant_calls += 1
            return orig_dq(*a, **kw)

        monkeypatch.setattr(mk_mod, "decode_hybrid_recurrent_state", _spy_dq)

        kind, meta = parse_mongrelkv_page_metadata(mhsp_blob)
        assert kind == "mhsp"
        assert meta.envelope.n_pos == 4
        assert getattr(meta, "tensors_decoded", True) is False
        assert dequant_calls == 0

        pol_default = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
            immutable_page_cache=False,
        )
        plan1 = resolve_request_pages(
            pol_default, mongrel_kv_page="sched30.mhsp", prefix_token_ids=toks
        )
        assert plan1 is not None
        assert dequant_calls == 0  # Zero 30L CPU GDN decode on scheduler path!

        # Wrong prefix_token_ids MUST still fail closed via packed tok_hist check!
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(
                pol_default,
                mongrel_kv_page="sched30.mhsp",
                prefix_token_ids=[99, 98, 97, 96],
            )

        # Default (mutable) mode catches same-mtime in-place overwrite (via ctime advance)!
        import time

        st_before = os.stat(p_mhsp)
        time.sleep(0.02)
        corrupted = bytearray(mhsp_blob)
        corrupted[-1] ^= 0xFF
        p_mhsp.write_bytes(bytes(corrupted))
        os.utime(p_mhsp, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
        plan_changed = resolve_request_pages(
            pol_default, mongrel_kv_page="sched30.mhsp", prefix_token_ids=toks
        )
        assert plan_changed is not None
        assert plan_changed.pages[0].sha256 != plan1.pages[0].sha256

        # Restore original and test opt-in immutable_page_cache=True + invalidation!
        p_mhsp.write_bytes(mhsp_blob)
        pol_imm = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
            immutable_page_cache=True,
        )
        read_calls = 0
        orig_read = mk_mod._open_confined_parent_dirfd

        def _spy_read(*a, **kw):
            nonlocal read_calls
            read_calls += 1
            return orig_read(*a, **kw)

        monkeypatch.setattr(mk_mod, "_open_confined_parent_dirfd", _spy_read)

        p_imm1 = resolve_request_pages(
            pol_imm, mongrel_kv_page="sched30.mhsp", prefix_token_ids=toks
        )
        assert p_imm1 is not None
        assert read_calls == 1

        # Second call hits immutable path cache: 0 disk reads, still enforces prefix_token_ids!
        p_imm2 = resolve_request_pages(
            pol_imm, mongrel_kv_page="sched30.mhsp", prefix_token_ids=toks
        )
        assert p_imm2 is not None
        assert read_calls == 1
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(
                pol_imm,
                mongrel_kv_page="sched30.mhsp",
                prefix_token_ids=[99, 98, 97, 96],
            )

        # Explicit invalidation forces a fresh disk read.
        invalidate_immutable_page_cache(pol_imm)
        p_imm3 = resolve_request_pages(
            pol_imm, mongrel_kv_page="sched30.mhsp", prefix_token_ids=toks
        )
        assert p_imm3 is not None
        assert read_calls == 2

    def test_issue7_f3_f4_f7_f9_f10_slab_pool_triton_kernels_tp_cache_and_one_sync(
        self, tmp_path: Path, monkeypatch
    ):
        """Verify StagingSlabPool reuse, AST-clean Triton kernels (F9), >65,535
        token scatter grid (F3), <=1 sync 30L recurrent staging (F7/F10),
        tenant-isolated worker GPU cache, and TP-compact shard accounting (F4)."""
        import ast
        import inspect
        import textwrap

        import sglang.srt.mem_cache.mongrelkv_kernels as mk_k
        from sglang.srt.mem_cache.mongrelkv import (
            MongrelKvWorkerCache,
            _stage_recurrent_layers_batched,
        )
        from sglang.srt.mem_cache.mongrelkv_kernels import (
            HAS_TRITON,
            StagingSlabPool,
            compute_tensors_storage_bytes,
            scatter_kv_layers_batched,
        )

        # F9: All 5 Triton @triton.jit kernels MUST be AST-clean (zero ast.Delete nodes)
        if HAS_TRITON:
            jit_fns = [
                mk_k._dequant_int8_g32_kv_kernel,
                mk_k._dequant_int4_g32_kv_kernel,
                mk_k._dequant_q8_0_kv_kernel,
                mk_k._scatter_kv_layers_batched_kernel,
                mk_k._prepare_swa_window_lens_kernel,
            ]
            for fn in jit_fns:
                assert fn is not None
                src = textwrap.dedent(inspect.getsource(fn.fn))
                tree = ast.parse(src)
                del_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Delete)]
                assert del_nodes == [], f"Found ast.Delete in {fn}: {del_nodes}"

        # StagingSlabPool reuses ring slabs without per-request allocation churn
        slab_pool = StagingSlabPool(max_slab_bytes=1024 * 1024, num_slabs=2)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        chunk_a = bytes(range(256)) * 16
        dev1, spans1 = slab_pool.copy_chunks_to_device([chunk_a], dev)
        assert spans1 == [(0, len(chunk_a))]
        dev2, _ = slab_pool.copy_chunks_to_device([chunk_a], dev)
        dev3, _ = slab_pool.copy_chunks_to_device([chunk_a], dev)
        assert slab_pool.alloc_count == 2
        assert slab_pool.reuse_hits >= 1
        assert dev3.data_ptr() == dev1.data_ptr()
        assert dev2.data_ptr() != dev1.data_ptr()

        # F3: >65,535-token batched scatter grid (tokens on grid-X, entries on grid-Y)
        if torch.cuda.is_available() and HAS_TRITON:
            n_big = 65_600
            dst_k = torch.zeros(
                (n_big + 16, 1, 32), dtype=torch.bfloat16, device="cuda"
            )
            dst_v = torch.zeros(
                (n_big + 16, 1, 32), dtype=torch.bfloat16, device="cuda"
            )
            src_k = (
                torch.ones((n_big, 1, 32), dtype=torch.bfloat16, device="cuda") * 2.0
            )
            src_v = (
                torch.ones((n_big, 1, 32), dtype=torch.bfloat16, device="cuda") * 3.0
            )
            slots = torch.arange(4, 4 + n_big, dtype=torch.int64, device="cuda")
            scatter_kv_layers_batched(
                [dst_k, dst_v], [src_k, src_v], slots, is_hnd=False, page_size=1
            )
            assert float(dst_k[4, 0, 0].item()) == 2.0
            assert float(dst_k[4 + n_big - 1, 0, 31].item()) == 2.0
            assert float(dst_v[4 + n_big - 1, 0, 31].item()) == 3.0

        # F7/F10: 30-layer recurrent INT8 staging uses <= 1 host sync
        from sglang.srt.mem_cache.mongrelkv import encode_hybrid_recurrent_state

        n_rec = 30
        conv_raw = encode_hybrid_recurrent_state(
            np.ones((16, 3), dtype=np.float32), "fp32"
        )
        ssm_raw = encode_hybrid_recurrent_state(
            np.ones((2, 8, 8), dtype=np.float32), "int8_g32"
        )
        layer_items = [(i, i, None, conv_raw, None, ssm_raw) for i in range(n_rec)]
        conv_pool_30 = torch.empty((n_rec, 2, 16, 3), dtype=torch.bfloat16, device=dev)
        temporal_pool_30 = torch.empty(
            (n_rec, 2, 2, 8, 8), dtype=torch.float32, device=dev
        )
        orig_any = torch.Tensor.any
        check_sync_items = 0
        orig_item = torch.Tensor.item

        def _counting_item(self_t):
            nonlocal check_sync_items
            if self_t.dtype == torch.bool:
                check_sync_items += 1
            return orig_item(self_t)

        monkeypatch.setattr(torch.Tensor, "item", _counting_item)
        staged_rec = _stage_recurrent_layers_batched(
            layer_items,
            conv_pool=conv_pool_30,
            temporal_pool=temporal_pool_30,
            recurrent_quant="int8_g32",
            kernel_minus_1=3,
            conv_dim=16,
            ssm_wire_shape=(2, 8, 8),
            conv_component_specs=((16, 16, False),),
            tp_rank=0,
            tp_size=1,
            staging_pool=slab_pool,
            label="test-gdn",
        )
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        _ = orig_any
        assert len(staged_rec) == n_rec
        assert check_sync_items <= 1  # <= 1 host sync across ALL 30 layers!
        assert staged_rec[0][1].shape == (16, 3)
        assert staged_rec[0][2].shape == (2, 8, 8)

        # F4: TP-compact worker cache storage + tenant isolation + TOCTOU check
        rng = np.random.default_rng(7007)
        n_tok, total_heads, hd = 4, 4, 64
        blob = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=total_heads,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.4, (n_tok, total_heads, hd)).astype(np.float32),
                    rng.normal(0.0, 0.4, (n_tok, total_heads, hd)).astype(np.float32),
                )
            },
        )
        p_tp = tmp_path / "tp.mkkv"
        p_tp.write_bytes(blob)
        pol_imm = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
            immutable_page_cache=True,
        )
        plan_a = resolve_request_pages(
            pol_imm, mongrel_kv_page={"path": "tp.mkkv", "tenant_id": "t-a"}
        )
        plan_b = resolve_request_pages(
            pol_imm, mongrel_kv_page={"path": "tp.mkkv", "tenant_id": "t-b"}
        )
        assert plan_a is not None and plan_b is not None

        # TP=2 rank 1 owns only 2 of the 4 heads!
        tp_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=hd,
            layer_num=1,
            device=str(dev),
            enable_memory_saver=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=16, device=str(dev), enable_memory_saver=False
        )
        wcache = MongrelKvWorkerCache(max_entries=8, max_bytes=16 * 1024 * 1024)
        slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=dev)

        apply_mongrel_kv_plan(
            plan_a,
            token_to_kv_pool=tp_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=1,
            slot_indices=slots,
            policy=pol_imm,
            tp_rank=1,
            tp_size=2,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert wcache.entry_count == 1
        # Exact TP-compact shard byte count: 2 tensors (K, V) * 4 tokens * 2 local heads * 64 hd * 2 B = 2048 B!
        expected_compact_bytes = 2 * n_tok * 2 * hd * 2
        assert wcache.total_bytes == expected_compact_bytes
        # Verify compute_tensors_storage_bytes deduplicates shared storages
        t_shared = torch.empty((4, 2, 64), dtype=torch.bfloat16)
        assert (
            compute_tensors_storage_bytes([t_shared[:2], t_shared[2:]])
            == t_shared.untyped_storage().nbytes()
        )

        # Second call for tenant A hits hydrated cache (dequant_ms == 0.0)
        res_hit = apply_mongrel_kv_plan(
            plan_a,
            token_to_kv_pool=tp_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=2,
            slot_indices=torch.tensor([5, 6, 7, 8], dtype=torch.int64, device=dev),
            policy=pol_imm,
            tp_rank=1,
            tp_size=2,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert res_hit[0].dequant_ms == 0.0
        torch.testing.assert_close(
            tp_pool.k_buffer[0][5:9], tp_pool.k_buffer[0][1:5], atol=0, rtol=0
        )

        # Tenant B gets isolated cache entry (never reuses Tenant A's key!)
        apply_mongrel_kv_plan(
            plan_b,
            token_to_kv_pool=tp_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=3,
            slot_indices=torch.tensor([9, 10, 11, 12], dtype=torch.int64, device=dev),
            policy=pol_imm,
            tp_rank=1,
            tp_size=2,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert wcache.entry_count == 2

    def test_issue8_and_issue11_kernel_and_prefix_prefill_warmup_with_pp_consensus(
        self,
    ):
        """Verify startup MongrelKV Triton warmup (non-destructive) and ROCm
        AITER / Triton prefix-prefill warmup shape coverage + TP/PP consensus."""
        from sglang.srt.mem_cache.mongrelkv_kernels import (
            HAS_TRITON,
            build_rocm_aiter_prefix_prefill_warmup_shapes,
            build_triton_prefix_prefill_warmup_shapes,
            resolve_prefix_prefill_warmup_consensus,
            warmup_mongrelkv_kernels,
            warmup_prefix_prefill_attention,
        )

        # CPU pool safely returns 0 without error.
        cpu_pool = MHATokenToKVPool(
            size=8,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        assert warmup_mongrelkv_kernels(cpu_pool) == 0

        # GPU pool compiles all kernels without mutating live pool values!
        if torch.cuda.is_available() and HAS_TRITON:
            gpu_pool = MHATokenToKVPool(
                size=8,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=64,
                layer_num=1,
                device="cuda",
                enable_memory_saver=False,
            )
            gpu_pool.k_buffer[0].fill_(3.25)
            launched = warmup_mongrelkv_kernels(gpu_pool, include_swa_prep=True)
            assert launched >= 7
            assert torch.all(gpu_pool.k_buffer[0] == 3.25)

        # ROCm AITER shapes cover both 2D (<=512) and 3D split-KV (>512) bands.
        aiter_shapes = build_rocm_aiter_prefix_prefill_warmup_shapes(
            page_size=16,
            max_num_batched_tokens=512,
            max_model_len=8192,
            max_num_reqs=4,
        )
        assert any(q + ctx <= 512 and ctx > 0 for q, ctx, _ in aiter_shapes)
        assert any(q + ctx > 512 and ctx >= 512 for q, ctx, _ in aiter_shapes)
        assert all(q <= 512 and reqs <= 4 for q, _, reqs in aiter_shapes)

        triton_shapes = build_triton_prefix_prefill_warmup_shapes(
            page_size=16,
            max_num_batched_tokens=256,
            max_model_len=4096,
            max_num_reqs=2,
        )
        assert len(triton_shapes) > 0
        assert all(ctx > 0 and q >= 2 for q, ctx, _ in triton_shapes)

        # 2-rank PP consensus: stage 0 has AITER, stage 1 has non-AITER -> both agree!
        class _FakeGroup:
            def __init__(self, peers_vecs):
                self.world_size = len(peers_vecs)
                self._peers = peers_vecs

            def cpu_all_reduce_(self, vec):
                total = sum(self._peers)
                vec.copy_(total)

        # Rank 0: target=1, ready=1, aiter=1; Rank 1: target=0, ready=1, aiter=0
        grp_both_ready = _FakeGroup(
            [
                torch.tensor([1, 1, 1], dtype=torch.int64),
                torch.tensor([0, 1, 0], dtype=torch.int64),
            ]
        )
        out_aiter: list[bool] = []
        assert (
            resolve_prefix_prefill_warmup_consensus(
                local_has_target_backend=False,
                local_ready=True,
                local_is_aiter=False,
                pp_group=grp_both_ready,
                out_use_aiter=out_aiter,
            )
            is True
        )
        assert out_aiter == [True]

        # If stage 1 is NOT ready -> consensus aborts cleanly on ALL ranks (no hang!)
        grp_not_ready = _FakeGroup(
            [
                torch.tensor([1, 1, 1], dtype=torch.int64),
                torch.tensor([1, 0, 1], dtype=torch.int64),
            ]
        )
        assert (
            resolve_prefix_prefill_warmup_consensus(
                local_has_target_backend=True,
                local_ready=True,
                local_is_aiter=True,
                pp_group=grp_not_ready,
            )
            is False
        )

        # warmup_prefix_prefill_attention dispatches shapes via run_dummy_extend on ROCm AITER
        ran: list[tuple[int, int, int]] = []

        class AiterAttnBackend:
            pass

        fake_mr = SimpleNamespace(
            is_draft_worker=False,
            device="cuda",
            attn_backend=AiterAttnBackend(),
            mongrel_kv_policy=None,
            model_config=SimpleNamespace(
                is_encoder_decoder=False, is_generation=True, context_len=4096
            ),
            page_size=16,
            req_to_token_pool=SimpleNamespace(size=4, row_width=4096),
            token_to_kv_pool=SimpleNamespace(size=4096),
            server_args=SimpleNamespace(
                chunked_prefill_size=512, max_prefill_tokens=512
            ),
            pp_group=SimpleNamespace(world_size=1),
            tp_group=SimpleNamespace(world_size=1),
        )
        executed = warmup_prefix_prefill_attention(
            fake_mr,
            run_dummy_extend=lambda t, c, r: ran.append((t, c, r)),
            is_rocm=True,
        )
        assert executed == len(ran) and executed > 0
        assert any(c >= 512 for _, c, _ in ran)

    def test_worker_hydrated_cache_2gib_default_and_lru_stats(self, tmp_path):
        """Verify default worker hydrated cache fits 16 x ~100 MiB hybrid pages (2 GiB)
        alongside raised 1 GiB blob / 4 GiB decoded / 1 GiB hybrid wire safety caps, and
        _BoundedLruCache / MongrelKvWorkerCache expose exact hit/miss/eviction/byte telemetry."""
        from sglang.srt.mem_cache.mongrelkv import (
            MAX_HYBRID_PAGE_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MAX_MONGREL_KV_DECODED_BYTES,
            MongrelKvPolicy,
            MongrelKvWorkerCache,
            _BoundedLruCache,
        )

        two_gib = 2 * 1024 * 1024 * 1024
        assert MAX_MONGREL_KV_BLOB_BYTES == 1024 * 1024 * 1024
        assert MAX_MONGREL_KV_DECODED_BYTES == 4 * 1024 * 1024 * 1024
        assert MAX_HYBRID_PAGE_BYTES == 1024 * 1024 * 1024

        pol = MongrelKvPolicy(allowed_dir=str(tmp_path))
        assert pol.worker_hydrated_cache_max_bytes == two_gib
        assert pol.worker_hydrated_cache_max_entries == 16

        fake_args = SimpleNamespace(
            enable_mongrel_kv_dir=str(tmp_path),
            model_path="",
            mongrel_kv_expected_model_fingerprint=None,
            mongrel_kv_expected_tokenizer_fingerprint=None,
            mongrel_kv_expected_adapter_fingerprint=None,
            mongrel_kv_expected_base_fingerprint=None,
            mongrel_kv_expected_system_prompt_sha256=None,
            mongrel_kv_strict_fingerprints=False,
            mongrel_kv_hmac_key_file=None,
            mongrel_kv_hmac_key_env=None,
        )
        pol_from_args = MongrelKvPolicy.from_server_args(fake_args)
        assert pol_from_args is not None
        assert pol_from_args.worker_hydrated_cache_max_bytes == two_gib
        assert pol_from_args.worker_hydrated_cache_max_entries == 16

        wcache = MongrelKvWorkerCache()
        assert wcache.stats() == {
            "entries": 0,
            "resident_bytes": 0,
            "max_entries": 16,
            "max_bytes": two_gib,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "generation": 0,
            "stat_fast_path_hits": 0,
            "stat_fast_path_misses": 0,
            "stat_stale_evictions": 0,
            "path_meta_entries": 0,
            "path_meta_max_entries": 1024,
            "path_meta_evictions": 0,
        }

        cache: _BoundedLruCache[str, str] = _BoundedLruCache(
            max_entries=2, max_bytes=100
        )
        assert cache.get("a") is None
        assert cache.put("a", "va", 60) is True
        assert cache.get("a") == "va"
        assert cache.put("b", "vb", 60) is True  # evicts "a" due to byte cap
        assert cache.get("a") is None
        assert cache.get("b") == "vb"
        assert cache.stats() == {
            "entries": 1,
            "resident_bytes": 60,
            "max_entries": 2,
            "max_bytes": 100,
            "hits": 2,
            "misses": 2,
            "evictions": 1,
        }

        disabled: _BoundedLruCache[str, str] = _BoundedLruCache(
            max_entries=0, max_bytes=0
        )
        assert disabled.get("x") is None
        assert disabled.put("x", "vx", 10) is False
        assert disabled.hits == 0
        assert disabled.misses == 1
        assert disabled.evictions == 0

    def test_stat_verified_hydrated_first_fast_path(self, tmp_path: Path, monkeypatch):
        """Verify TOCTOU-safe stat-verified hydrated-first fast path under default
        immutable_page_cache=False across BOTH scheduler and worker caches."""
        import time

        import msgspec

        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
        from sglang.srt.mem_cache.mongrelkv import (
            DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
            MongrelKvPolicy,
            MongrelKvSchedulerCache,
            MongrelKvSecurityError,
            MongrelKvWorkerCache,
            apply_mongrel_kv_plan,
            compute_crc32,
            compute_sha256_hex,
            resolve_request_pages,
        )
        from sglang.srt.mem_cache.mongrelkv_kernels import StagingSlabPool

        rng = np.random.default_rng(137)
        n_tok, n_heads, hd = 4, 2, 64
        blob1 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=n_heads,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.4, (n_tok, n_heads, hd)).astype(np.float32),
                    rng.normal(0.0, 0.4, (n_tok, n_heads, hd)).astype(np.float32),
                )
            },
        )
        blob2 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=n_heads,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.7, (n_tok, n_heads, hd)).astype(np.float32),
                    rng.normal(0.0, 0.7, (n_tok, n_heads, hd)).astype(np.float32),
                )
            },
        )
        assert len(blob1) == len(blob2)
        sha1 = compute_sha256_hex(blob1)
        crc1 = compute_crc32(blob1)
        sha2 = compute_sha256_hex(blob2)
        assert sha1 != sha2

        page_file = tmp_path / "doc1.mkkv"
        page_file.write_bytes(blob1)

        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        assert pol.immutable_page_cache is False
        assert pol.strict_disk_reverify is False
        assert pol.path_meta_cache_max_entries == DEFAULT_PATH_META_CACHE_MAX_ENTRIES

        scache = MongrelKvSchedulerCache()
        wcache = MongrelKvWorkerCache(max_entries=8, max_bytes=16 * 1024 * 1024)
        slab_pool = StagingSlabPool(max_slab_bytes=4 * 1024 * 1024, num_slabs=2)
        kv_pool = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=n_heads,
            head_dim=hd,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = ReqToTokenPool(
            size=8, row_width=32, device="cpu", enable_memory_saver=False
        )

        # Cold load populates scheduler path_meta_cache + worker hydrated & path_meta caches.
        plan_cold = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "doc1.mkkv",
                "tenant_id": "t1",
                "expected_sha256": sha1,
                "expected_crc32": crc1,
            },
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        assert plan_cold is not None
        assert scache.path_meta_entry_count == 1
        assert scache.stat_fast_path_hits == 0

        apply_mongrel_kv_plan(
            plan_cold,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=1,
            slot_indices=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            policy=pol,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert wcache.entry_count == 1
        assert wcache.path_meta_entry_count == 1
        assert wcache.stat_fast_path_hits == 0

        # 1. Warm hydrated hit under default immutable_page_cache=False performs
        #    ZERO blob read and ZERO SHA-256 re-hash on BOTH scheduler and worker!
        read_calls = 0
        hash_calls = 0
        orig_read = mk_mod._read_confined_leaf_with_id
        orig_sha = mk_mod.compute_sha256_hex

        def _spy_read(*a, **kw):
            nonlocal read_calls
            read_calls += 1
            return orig_read(*a, **kw)

        def _spy_sha(data):
            nonlocal hash_calls
            hash_calls += 1
            return orig_sha(data)

        monkeypatch.setattr(mk_mod, "_read_confined_leaf_with_id", _spy_read)
        monkeypatch.setattr(mk_mod, "compute_sha256_hex", _spy_sha)

        plan_warm = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "doc1.mkkv",
                "tenant_id": "t1",
                "expected_sha256": sha1,
                "expected_crc32": crc1,
            },
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        assert plan_warm is not None
        assert plan_warm.pages[0].sha256 == sha1
        assert scache.stat_fast_path_hits == 1
        assert read_calls == 0
        assert hash_calls == 0

        res_warm = apply_mongrel_kv_plan(
            plan_warm,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=2,
            slot_indices=torch.tensor([5, 6, 7, 8], dtype=torch.int64),
            policy=pol,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert res_warm[0].dequant_ms == 0.0
        assert wcache.stat_fast_path_hits == 1
        assert read_calls == 0
        assert hash_calls == 0
        torch.testing.assert_close(
            kv_pool.k_buffer[0][5:9], kv_pool.k_buffer[0][1:5], atol=0, rtol=0
        )
        torch.testing.assert_close(
            kv_pool.v_buffer[0][5:9], kv_pool.v_buffer[0][1:5], atol=0, rtol=0
        )

        # 2. Fail-closed digest-pin mismatch rejection on warm stat-verified hit!
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(
                pol,
                mongrel_kv_page={
                    "path": "doc1.mkkv",
                    "tenant_id": "t1",
                    "expected_sha256": "0" * 64,
                },
                scheduler_cache=scache,
                hydrated_cache=wcache,
            )
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(
                pol,
                mongrel_kv_page={
                    "path": "doc1.mkkv",
                    "tenant_id": "t1",
                    "expected_crc32": crc1 ^ 1,
                },
                scheduler_cache=scache,
                hydrated_cache=wcache,
            )
        # Worker-side digest pin mismatch also fails closed on warm stat-verified hit!
        bad_page = msgspec.structs.replace(plan_warm.pages[0], sha256="0" * 64)
        bad_plan = msgspec.structs.replace(plan_warm, pages=(bad_page,))
        with pytest.raises(MongrelKvSecurityError):
            apply_mongrel_kv_plan(
                bad_plan,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=3,
                slot_indices=torch.tensor([9, 10, 11, 12], dtype=torch.int64),
                policy=pol,
                staging_pool=slab_pool,
                hydrated_cache=wcache,
            )

        # 3. strict_disk_reverify=True (and env var) forces full re-read!
        pol_strict = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
            strict_disk_reverify=True,
        )
        read_calls = 0
        hash_calls = 0
        plan_strict = resolve_request_pages(
            pol_strict,
            mongrel_kv_page={"path": "doc1.mkkv", "tenant_id": "t1"},
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        assert plan_strict is not None
        assert read_calls >= 1
        assert hash_calls >= 1

        read_calls = 0
        hash_calls = 0
        apply_mongrel_kv_plan(
            plan_strict,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=3,
            slot_indices=torch.tensor([9, 10, 11, 12], dtype=torch.int64),
            policy=pol_strict,
            staging_pool=slab_pool,
            hydrated_cache=wcache,
        )
        assert read_calls == 1
        assert hash_calls >= 1

        # Env var SGLANG_MONGREL_KV_STRICT_DISK_REVERIFY=1 wires from_server_args!
        monkeypatch.setenv("SGLANG_MONGREL_KV_STRICT_DISK_REVERIFY", "1")
        fake_args = SimpleNamespace(
            enable_mongrel_kv_dir=str(tmp_path),
            model_path="",
            mongrel_kv_expected_model_fingerprint=None,
            mongrel_kv_expected_tokenizer_fingerprint=None,
            mongrel_kv_expected_adapter_fingerprint=None,
            mongrel_kv_expected_base_fingerprint=None,
            mongrel_kv_expected_system_prompt_sha256=None,
            mongrel_kv_strict_fingerprints=False,
            mongrel_kv_hmac_key_file=None,
            mongrel_kv_hmac_key_env=None,
        )
        pol_env = MongrelKvPolicy.from_server_args(fake_args)
        assert pol_env is not None and pol_env.strict_disk_reverify is True
        monkeypatch.delenv("SGLANG_MONGREL_KV_STRICT_DISK_REVERIFY")

        # 4. Symlink rejection (O_NOFOLLOW / follow_symlinks=False)!
        sym_path = tmp_path / "sym_doc.mkkv"
        os.symlink(page_file, sym_path)
        with pytest.raises(MongrelKvSecurityError):
            resolve_request_pages(
                pol,
                mongrel_kv_page={"path": "sym_doc.mkkv", "tenant_id": "t1"},
                scheduler_cache=scache,
                hydrated_cache=wcache,
            )

        # 5. Same-size in-place overwrite + mtime restore (os.utime) changing ctime
        #    MUST detect corrupted/mutated bytes fail-closed on BOTH scheduler & worker!
        st_orig = os.stat(page_file)
        time.sleep(0.02)
        corrupt_blob = bytearray(blob2)
        corrupt_blob[0:4] = b"XXXX"
        assert len(corrupt_blob) == len(blob1)
        wfd = os.open(str(page_file), os.O_WRONLY)
        try:
            os.write(wfd, bytes(corrupt_blob))
        finally:
            os.close(wfd)
        os.utime(page_file, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
        st_after = os.stat(page_file)
        assert st_after.st_ino == st_orig.st_ino
        assert st_after.st_size == st_orig.st_size
        assert st_after.st_mtime_ns == st_orig.st_mtime_ns
        assert st_after.st_ctime_ns != st_orig.st_ctime_ns

        # Worker detects ctime change, evicts stale path_meta, re-reads, and rejects fail-closed!
        w_ev_before = wcache.stat_stale_evictions
        with pytest.raises(MongrelKvSecurityError):
            apply_mongrel_kv_plan(
                plan_warm,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=4,
                slot_indices=torch.tensor([13, 14, 15, 16], dtype=torch.int64),
                policy=pol,
                staging_pool=slab_pool,
                hydrated_cache=wcache,
            )
        assert wcache.stat_stale_evictions == w_ev_before + 1
        assert wcache.path_meta_entry_count == 0

        # Scheduler detects ctime change, evicts stale path_meta, re-reads, and rejects corrupted magic!
        s_ev_before = scache.stat_stale_evictions
        with pytest.raises((MongrelKvSecurityError, MongrelKvCodecError)):
            resolve_request_pages(
                pol,
                mongrel_kv_page={"path": "doc1.mkkv", "tenant_id": "t1"},
                scheduler_cache=scache,
                hydrated_cache=wcache,
            )
        assert scache.stat_stale_evictions == s_ev_before + 1
        assert scache.path_meta_entry_count == 0

        # Tenant invalidation clears only the target tenant's path_meta & hydrated entries.
        page_file.write_bytes(blob1)
        p_t1 = resolve_request_pages(
            pol,
            mongrel_kv_page={"path": "doc1.mkkv", "tenant_id": "t1"},
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        p_t2 = resolve_request_pages(
            pol,
            mongrel_kv_page={"path": "doc1.mkkv", "tenant_id": "t2"},
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        assert p_t1 is not None and p_t2 is not None
        assert scache.path_meta_entry_count == 2
        scache.invalidate_tenant("t2")
        wcache.invalidate_tenant("t2")
        assert scache.path_meta_entry_count == 1
        read_calls = 0
        p_t1_warm = resolve_request_pages(
            pol,
            mongrel_kv_page={"path": "doc1.mkkv", "tenant_id": "t1"},
            scheduler_cache=scache,
            hydrated_cache=wcache,
        )
        assert p_t1_warm is not None and read_calls == 0

    def test_mkkv_byte_caps_gemma4_31b_and_configurable_overrides(
        self, tmp_path, monkeypatch
    ):
        """Verify 1 GiB blob / 4 GiB decoded defaults unblock Gemma-4-31B 4K+ pages
        out of the box, while kwargs and MONGRELKV_MAX_* / SGLANG_MONGRELKV_MAX_* env
        overrides enforce fail-closed bounds with actionable hints."""
        import struct

        from sglang.srt.mem_cache.mongrelkv import (
            HARD_MAX_MONGREL_KV_BLOB_BYTES,
            HARD_MAX_MONGREL_KV_DECODED_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MAX_MONGREL_KV_DECODED_BYTES,
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_QUANT_MIXED_V2,
            MONGREL_KV_SCOPE_GENERIC_GLOBAL,
            MONGREL_KV_V2_DESC_FMT,
            MONGREL_KV_VERSION_V2,
            V2_QUANT_TO_WIRE_ID,
            MongrelKvCodecError,
            MongrelKvPolicy,
            encode_mongrel_kv_v1,
            encode_mongrel_kv_v2,
            parse_mongrel_kv,
            parse_mongrelkv_page_metadata,
            resolve_max_blob_bytes,
            resolve_max_decoded_bytes,
            resolve_request_pages,
        )

        for var in (
            "MONGRELKV_MAX_BLOB_BYTES",
            "SGLANG_MONGRELKV_MAX_BLOB_BYTES",
            "MONGRELKV_MAX_DECODED_BYTES",
            "SGLANG_MONGRELKV_MAX_DECODED_BYTES",
        ):
            monkeypatch.delenv(var, raising=False)

        assert resolve_max_blob_bytes() == MAX_MONGREL_KV_BLOB_BYTES == 1024**3
        assert (
            resolve_max_decoded_bytes() == MAX_MONGREL_KV_DECODED_BYTES == 4 * 1024**3
        )

        # Build a realistic Gemma-4-31B 4,004-token mixed v2 page directly (~95.8 MiB wire,
        # ~625.3 MiB expanded FP32 -> well above old 256 MiB default!).
        n_tokens = 4_004
        n_kv_heads = 4
        head_dim = 512
        n_el = n_tokens * n_kv_heads * head_dim
        scales_len = (n_el // 32) * 2
        global_lids = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
        buf = bytearray(
            struct.pack(
                MONGREL_KV_HEADER_FMT,
                MONGREL_KV_MAGIC,
                MONGREL_KV_VERSION_V2,
                MONGREL_KV_SCOPE_GENERIC_GLOBAL,
                MONGREL_KV_QUANT_MIXED_V2,
                0,
                n_kv_heads,
                n_tokens,
                len(global_lids),
                0,
            )
        )
        zero_scales = bytes(scales_len)
        zero_i4 = bytes(n_el // 2)
        zero_i8 = bytes(n_el)
        for idx, lid in enumerate(global_lids):
            lq = "int8_g32" if idx + 1 == len(global_lids) else "int4_g32"
            dbytes = zero_i8 if lq == "int8_g32" else zero_i4
            buf.extend(
                struct.pack(
                    MONGREL_KV_V2_DESC_FMT,
                    lid,
                    head_dim,
                    V2_QUANT_TO_WIRE_ID[lq],
                    32,
                    0,
                    0,
                    len(dbytes),
                    len(dbytes),
                    scales_len,
                    scales_len,
                )
            )
            buf.extend(dbytes)
            buf.extend(dbytes)
            buf.extend(zero_scales)
            buf.extend(zero_scales)
        g4_blob = bytes(buf)
        assert 95 * 1024 * 1024 < len(g4_blob) < 105 * 1024 * 1024

        # Succeeds under default 1 GiB blob / 4 GiB decoded caps (parse + metadata + disk resolve)
        kind, meta = parse_mongrelkv_page_metadata(g4_blob)
        assert kind == "mkkv"
        assert meta.n_tokens == n_tokens
        assert len(meta.layers) == 10
        parsed = parse_mongrel_kv(g4_blob, validate_numeric=False)
        assert parsed.n_tokens == n_tokens

        page_file = tmp_path / "gemma4_31b_4k.mkkv"
        page_file.write_bytes(g4_blob)
        pol = MongrelKvPolicy(allowed_dir=str(tmp_path))
        resolved = resolve_request_pages(pol, mongrel_kv_page="gemma4_31b_4k.mkkv")
        assert resolved is not None and len(resolved.pages) == 1
        assert resolved.pages[0].n_tokens == n_tokens

        # Explicit tighter caps fail closed with exact full-page minimum (656,015,360 B,
        # NOT a mid-loop partial layer sum!) so retrying with the printed integer succeeds!
        import re

        expected_4k_fp32 = 10 * 4_004 * 4 * 512 * 2 * 4
        with pytest.raises(MongrelKvCodecError) as exc_dec:
            parse_mongrel_kv(
                g4_blob, validate_numeric=False, max_decoded_bytes=256 * 1024 * 1024
            )
        msg_dec = str(exc_dec.value)
        assert "328007680" not in msg_dec
        m_dec = re.search(
            r"set MONGRELKV_MAX_DECODED_BYTES to at least (\d+) or pass max_decoded_bytes=(\d+)",
            msg_dec,
        )
        assert m_dec is not None, msg_dec
        assert int(m_dec.group(1)) == expected_4k_fp32
        assert int(m_dec.group(2)) == expected_4k_fp32
        monkeypatch.setenv("MONGRELKV_MAX_DECODED_BYTES", m_dec.group(1))
        assert parse_mongrel_kv(g4_blob, validate_numeric=False).n_tokens == n_tokens
        monkeypatch.delenv("MONGRELKV_MAX_DECODED_BYTES", raising=False)

        with pytest.raises(MongrelKvCodecError) as exc_blob:
            parse_mongrel_kv(
                g4_blob, validate_numeric=False, max_blob_bytes=len(g4_blob) - 1
            )
        m_blob = re.search(
            r"set MONGRELKV_MAX_BLOB_BYTES to at least (\d+) or pass max_blob_bytes=(\d+)",
            str(exc_blob.value),
        )
        assert m_blob is not None, str(exc_blob.value)
        assert int(m_blob.group(1)) == len(g4_blob)
        assert int(m_blob.group(2)) == len(g4_blob)
        monkeypatch.setenv("MONGRELKV_MAX_BLOB_BYTES", m_blob.group(1))
        assert parse_mongrel_kv(g4_blob, validate_numeric=False).n_tokens == n_tokens
        monkeypatch.delenv("MONGRELKV_MAX_BLOB_BYTES", raising=False)

        # Env overrides work for both generic and SGLANG-prefixed vars
        monkeypatch.setenv("MONGRELKV_MAX_DECODED_BYTES", str(256 * 1024 * 1024))
        with pytest.raises(MongrelKvCodecError, match="MONGRELKV_MAX_DECODED_BYTES"):
            parse_mongrel_kv(g4_blob, validate_numeric=False)
        # Conflicting dual env vars fail closed
        monkeypatch.setenv("SGLANG_MONGRELKV_MAX_DECODED_BYTES", str(512 * 1024 * 1024))
        with pytest.raises(MongrelKvCodecError, match="Conflicting"):
            resolve_max_decoded_bytes()
        monkeypatch.delenv("SGLANG_MONGRELKV_MAX_DECODED_BYTES", raising=False)
        monkeypatch.delenv("MONGRELKV_MAX_DECODED_BYTES", raising=False)

        # Malformed / non-positive / bool / over-hard-max values fail closed
        for bad in ("", "0", "-1", "+1024", " 1024", "1024 ", "1GiB", "abc"):
            monkeypatch.setenv("MONGRELKV_MAX_BLOB_BYTES", bad)
            with pytest.raises(MongrelKvCodecError):
                resolve_max_blob_bytes()
        monkeypatch.setenv(
            "MONGRELKV_MAX_BLOB_BYTES", str(HARD_MAX_MONGREL_KV_BLOB_BYTES + 1)
        )
        with pytest.raises(MongrelKvCodecError):
            resolve_max_blob_bytes()
        monkeypatch.delenv("MONGRELKV_MAX_BLOB_BYTES", raising=False)

        with pytest.raises(MongrelKvCodecError):
            resolve_max_blob_bytes(True)  # type: ignore[arg-type]
        with pytest.raises(MongrelKvCodecError):
            resolve_max_decoded_bytes(0)
        with pytest.raises(MongrelKvCodecError):
            resolve_max_decoded_bytes(HARD_MAX_MONGREL_KV_DECODED_BYTES + 1)

        # Small v1/v2 encode override checks
        tiny_kv = {
            5: (
                np.zeros((2, 2, 32), dtype=np.float32),
                np.zeros((2, 2, 32), dtype=np.float32),
            )
        }
        v2_small = encode_mongrel_kv_v2(
            scope="generic_global",
            n_tokens=2,
            layers_kv=tiny_kv,
            layer_quants={5: "int4_g32"},
            n_kv_heads=2,
        )
        v1_small = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int4_g32",
            n_tokens=2,
            layers_kv=tiny_kv,
            n_kv_heads=2,
        )
        with pytest.raises(MongrelKvCodecError, match="MONGRELKV_MAX_BLOB_BYTES"):
            encode_mongrel_kv_v2(
                scope="generic_global",
                n_tokens=2,
                layers_kv=tiny_kv,
                layer_quants={5: "int4_g32"},
                n_kv_heads=2,
                max_blob_bytes=len(v2_small) - 1,
            )
        with pytest.raises(MongrelKvCodecError, match="MONGRELKV_MAX_BLOB_BYTES"):
            encode_mongrel_kv_v1(
                scope="generic_global",
                quant="int4_g32",
                n_tokens=2,
                layers_kv=tiny_kv,
                n_kv_heads=2,
                max_blob_bytes=len(v1_small) - 1,
            )

    def test_model_runner_apply_mongrel_kv_uses_get_parallel_without_runner_attrs(
        self, tmp_path: Path
    ):
        """Regression (Fix 1): ModelRunner._apply_mongrel_kv_injections MUST read
        get_parallel().tp_rank / tp_size (never stale self.tp_rank / self.tp_size)
        and forward TP sharding accurately."""
        rng = np.random.default_rng(771)
        n_tok, n_heads_full, hd = 3, 2, 64
        k_full = rng.normal(0.0, 0.5, (n_tok, n_heads_full, hd)).astype(np.float32)
        v_full = rng.normal(0.0, 0.5, (n_tok, n_heads_full, hd)).astype(np.float32)
        blob = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=n_heads_full,
            layers_kv={0: (k_full, v_full)},
        )
        page_path = tmp_path / "tp2_runner.mkkv"
        page_path.write_bytes(blob)
        parsed = parse_mongrel_kv(blob)
        k_ref, v_ref = dequantize_mkkv_layer(parsed.layers[0], n_tok, n_heads_full)

        policy = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=False,
            require_checksum=False,
        )
        plan = resolve_request_pages(policy, mongrel_kv_page="tp2_runner.mkkv")
        assert plan is not None

        kv_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=hd,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        slots = torch.tensor([2, 3, 4], dtype=torch.int64)
        fake_runner = object.__new__(ModelRunner)
        fake_runner.is_draft_worker = False
        fake_runner.mongrel_kv_policy = policy
        fake_runner._mongrel_kv_rope_params = {}
        fake_runner.model = torch.nn.Module()
        fake_runner.req_to_token_pool = req_pool
        fake_runner.token_to_kv_pool = kv_pool
        fake_runner.runner_ids = None
        fake_runner.device = "cpu"
        assert not hasattr(fake_runner, "tp_rank")
        assert not hasattr(fake_runner, "tp_size")

        fb = SimpleNamespace(
            mongrel_kv_injections=(
                MongrelKvPendingInjection(
                    req_pool_idx=1,
                    slot_indices=slots,
                    mamba_slot_idx=None,
                    plan=plan,
                ),
            )
        )
        with get_parallel().override(
            tp_rank=1,
            tp_size=2,
            attn_tp_rank=1,
            attn_tp_size=2,
            moe_tp_size=2,
        ):
            ModelRunner._apply_mongrel_kv_injections(fake_runner, fb)

        assert fb.mongrel_kv_injections == ()
        np.testing.assert_allclose(
            kv_pool.k_buffer[0][slots].numpy(), k_ref[:, 1:2, :], atol=1e-6
        )
        np.testing.assert_allclose(
            kv_pool.v_buffer[0][slots].numpy(), v_ref[:, 1:2, :], atol=1e-6
        )

        # Even if stale/wrong tp_rank/tp_size attributes exist on a stub, get_parallel()
        # MUST still take sole authority (prevents getattr(self, "tp_rank", ...) fallback).
        stale_runner = SimpleNamespace(
            is_draft_worker=False,
            mongrel_kv_policy=policy,
            _mongrel_kv_rope_params={},
            model=torch.nn.Module(),
            req_to_token_pool=req_pool,
            token_to_kv_pool=kv_pool,
            runner_ids=None,
            device="cpu",
            tp_rank=0,
            tp_size=1,
        )
        slots_stale = torch.tensor([6, 7, 8], dtype=torch.int64)
        fb_stale = SimpleNamespace(
            mongrel_kv_injections=(
                MongrelKvPendingInjection(
                    req_pool_idx=2,
                    slot_indices=slots_stale,
                    mamba_slot_idx=None,
                    plan=plan,
                ),
            )
        )
        with get_parallel().override(
            tp_rank=1,
            tp_size=2,
            attn_tp_rank=1,
            attn_tp_size=2,
            moe_tp_size=2,
        ):
            ModelRunner._apply_mongrel_kv_injections(stale_runner, fb_stale)
        np.testing.assert_allclose(
            kv_pool.k_buffer[0][slots_stale].numpy(), k_ref[:, 1:2, :], atol=1e-6
        )
        np.testing.assert_allclose(
            kv_pool.v_buffer[0][slots_stale].numpy(), v_ref[:, 1:2, :], atol=1e-6
        )

    def test_multiprocess_scheduler_stat_fast_path_hydrated_cache_none_and_invalidation(
        self, tmp_path: Path, monkeypatch
    ):
        """Regression (Fix 2): separate-process TokenizerManager calls
        resolve_request_pages(..., hydrated_cache=None) and MUST hit the
        stat-verified fast path (zero .mkkv blob re-read/re-hash) while failing
        closed on .mkkv / manifest mutation and still re-verifying on cold workers."""
        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.mongrelkv import (
            MongrelKvSchedulerCache,
            MongrelKvWorkerCache,
        )

        rng = np.random.default_rng(882)
        n_tok, n_heads, hd = 4, 2, 64
        blob1 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=n_heads,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.4, (n_tok, n_heads, hd)).astype(np.float32),
                    rng.normal(0.0, 0.4, (n_tok, n_heads, hd)).astype(np.float32),
                )
            },
        )
        blob2 = encode_mongrel_kv_v1(
            scope="generic_global",
            quant="int8_g32",
            n_tokens=n_tok,
            n_kv_heads=n_heads,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.8, (n_tok, n_heads, hd)).astype(np.float32),
                    rng.normal(0.0, 0.8, (n_tok, n_heads, hd)).astype(np.float32),
                )
            },
        )
        sha1 = compute_sha256_hex(blob1)
        crc1 = compute_crc32(blob1)
        page_file = tmp_path / "mp_doc.mkkv"
        page_file.write_bytes(blob1)
        man_file = tmp_path / "mp_doc.manifest.json"
        man_file.write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256
                )
            ),
            encoding="utf-8",
        )

        pol = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=True,
            require_checksum=False,
        )
        scache = MongrelKvSchedulerCache()

        # 1. Cold load with hydrated_cache=None populates path_meta_cache.
        plan_cold = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "mp_doc.mkkv",
                "tenant_id": "t_mp",
                "expected_sha256": sha1,
                "expected_crc32": crc1,
            },
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_cold is not None
        assert scache.path_meta_entry_count == 1
        assert scache.stat_fast_path_hits == 0

        # 2. Warm load with hydrated_cache=None hits stat fast path with ZERO .mkkv
        #    blob read and ZERO full-blob SHA-256 / CRC32 re-hash!
        mkkv_read_calls = 0
        sha_calls = 0
        crc_calls = 0
        orig_read = mk_mod._read_confined_leaf_with_id
        orig_sha = mk_mod.compute_sha256_hex
        orig_crc = mk_mod.compute_crc32

        def _spy_read(parent_fd, leaf_name, *a, **kw):
            nonlocal mkkv_read_calls
            if str(leaf_name).endswith(".mkkv"):
                mkkv_read_calls += 1
            return orig_read(parent_fd, leaf_name, *a, **kw)

        def _spy_sha(data):
            nonlocal sha_calls
            sha_calls += 1
            return orig_sha(data)

        def _spy_crc(data):
            nonlocal crc_calls
            crc_calls += 1
            return orig_crc(data)

        monkeypatch.setattr(mk_mod, "_read_confined_leaf_with_id", _spy_read)
        monkeypatch.setattr(mk_mod, "compute_sha256_hex", _spy_sha)
        monkeypatch.setattr(mk_mod, "compute_crc32", _spy_crc)

        plan_warm = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "mp_doc.mkkv",
                "tenant_id": "t_mp",
                "expected_sha256": sha1,
                "expected_crc32": crc1,
            },
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_warm is not None
        assert plan_warm.pages[0].sha256 == sha1
        assert scache.stat_fast_path_hits == 1
        assert mkkv_read_calls == 0
        assert sha_calls == 0
        assert crc_calls == 0

        # 2b. strict_disk_reverify=True with hydrated_cache=None MUST bypass the
        #     stat fast path completely and force full .mkkv read + hash!
        pol_strict = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=True,
            require_checksum=False,
            strict_disk_reverify=True,
        )
        scache_strict = MongrelKvSchedulerCache()
        plan_strict = resolve_request_pages(
            pol_strict,
            mongrel_kv_page={"path": "mp_doc.mkkv", "tenant_id": "t_mp"},
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache_strict,
            hydrated_cache=None,
        )
        assert plan_strict is not None
        assert scache_strict.stat_fast_path_hits == 0
        assert mkkv_read_calls == 1
        assert sha_calls == 1
        assert crc_calls == 1
        mkkv_read_calls = 0
        sha_calls = 0
        crc_calls = 0

        # 3. Cold worker process independently reloads & verifies SHA-256 + CRC32 from disk!
        kv_pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=n_heads,
            head_dim=hd,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        cold_wcache = MongrelKvWorkerCache(max_entries=4, max_bytes=8 * 1024 * 1024)
        apply_mongrel_kv_plan(
            plan_warm,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=req_pool,
            req_pool_idx=1,
            slot_indices=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            policy=pol,
            hydrated_cache=cold_wcache,
        )
        assert mkkv_read_calls == 1
        assert sha_calls == 1
        assert crc_calls == 1

        # 4. Manifest change fails closed and evicts stale path_meta.
        non_empty_sys = compute_chat_system_prompt_sha256(
            [{"role": "system", "content": "Different system prompt"}]
        )
        man_tmp = tmp_path / "mp_doc.manifest.json.tmp"
        man_tmp.write_text(
            json.dumps(_make_canonical_manifest(system_prompt_sha256=non_empty_sys)),
            encoding="utf-8",
        )
        os.replace(man_tmp, man_file)
        ev_before = scache.stat_stale_evictions
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                pol,
                mongrel_kv_page={"path": "mp_doc.mkkv", "tenant_id": "t_mp"},
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache,
                hydrated_cache=None,
            )
        assert scache.stat_stale_evictions == ev_before + 1
        assert scache.path_meta_entry_count == 0

        # Restore manifest, re-warm, then mutate .mkkv blob -> fails closed on BOTH
        # scheduler (hydrated_cache=None) and cold worker reload!
        man_tmp.write_text(
            json.dumps(
                _make_canonical_manifest(
                    system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256
                )
            ),
            encoding="utf-8",
        )
        os.replace(man_tmp, man_file)
        plan_re = resolve_request_pages(
            pol,
            mongrel_kv_page={"path": "mp_doc.mkkv", "tenant_id": "t_mp"},
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_re is not None
        assert scache.path_meta_entry_count == 1

        corrupt_blob = bytearray(blob2)
        corrupt_blob[0:4] = b"BAD!"
        page_tmp = tmp_path / "mp_doc.mkkv.tmp"
        page_tmp.write_bytes(bytes(corrupt_blob))
        os.replace(page_tmp, page_file)
        ev_before = scache.stat_stale_evictions
        with pytest.raises((MongrelKvSecurityError, MongrelKvCodecError)):
            resolve_request_pages(
                pol,
                mongrel_kv_page={"path": "mp_doc.mkkv", "tenant_id": "t_mp"},
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache,
                hydrated_cache=None,
            )
        assert scache.stat_stale_evictions == ev_before + 1
        assert scache.path_meta_entry_count == 0

        # Worker with empty hydrated cache also fails closed against stale plan_re!
        with pytest.raises(MongrelKvSecurityError, match="TOCTOU"):
            apply_mongrel_kv_plan(
                plan_re,
                token_to_kv_pool=kv_pool,
                req_to_token_pool=req_pool,
                req_pool_idx=2,
                slot_indices=torch.tensor([5, 6, 7, 8], dtype=torch.int64),
                policy=pol,
                hydrated_cache=None,
            )

    def test_rejected_summary_not_cached_and_same_stat_manifest_overwrite_no_false_pass_or_fail(
        self, tmp_path: Path, monkeypatch
    ):
        """Regression (Fix 3): a rejected request MUST NOT populate path_meta_cache
        or immutable_cache, and a coarse-tick same-inode/same-size/same-mtime/same-ctime
        in-place manifest overwrite MUST NEVER cause false pass or false fail."""
        import sglang.srt.mem_cache.mongrelkv as mk_mod
        from sglang.srt.mem_cache.mongrelkv import (
            MongrelKvSchedulerCache,
            _FileStatIdentity,
        )

        # Freeze (mtime_ns, ctime_ns) per (dev, ino) to deterministically reproduce
        # Linux coarse-tick (<4 ms) in-place same-length overwrites on any kernel.
        frozen_ts: dict[tuple[int, int], tuple[int, int]] = {}

        def _coarse_stat_id(st: os.stat_result) -> _FileStatIdentity:
            key = (int(st.st_dev), int(st.st_ino))
            mtime_ns, ctime_ns = frozen_ts.setdefault(
                key, (int(st.st_mtime_ns), int(st.st_ctime_ns))
            )
            return _FileStatIdentity(
                dev=int(st.st_dev),
                ino=int(st.st_ino),
                size=int(st.st_size),
                mtime_ns=mtime_ns,
                ctime_ns=ctime_ns,
            )

        monkeypatch.setattr(mk_mod, "_stat_identity_from_stat_result", _coarse_stat_id)

        page_file = tmp_path / "coarse_sys.mkkv"
        blob = encode_mongrel_kv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_make_bolt_fa4_layers(n_tokens=2, head_dim=512, seed=91),
            layer_quants=BOLT_E4B_L23Q8_RESTQ4_QUANTS,
            strict_bolt_geometry=True,
        )
        page_file.write_bytes(blob)

        non_empty_sys = compute_chat_system_prompt_sha256(
            [{"role": "system", "content": "Strict system prompt"}]
        )
        man_non_empty = json.dumps(
            _make_canonical_manifest(system_prompt_sha256=non_empty_sys)
        )
        man_empty = json.dumps(
            _make_canonical_manifest(system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256)
        )
        assert len(man_non_empty.encode("utf-8")) == len(man_empty.encode("utf-8"))

        man_file = tmp_path / "coarse_sys.manifest.json"
        man_file.write_text(man_non_empty, encoding="utf-8")
        st_init = _coarse_stat_id(os.stat(man_file))

        pol = MongrelKvPolicy(allowed_dir=str(tmp_path))
        scache = MongrelKvSchedulerCache()

        # 1. Rejected cold load MUST NOT populate path_meta_cache (nor immutable_cache).
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                pol,
                mongrel_kv_page="coarse_sys.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache,
                hydrated_cache=None,
            )
        assert scache.path_meta_entry_count == 0

        pol_imm = MongrelKvPolicy(allowed_dir=str(tmp_path), immutable_page_cache=True)
        scache_imm = MongrelKvSchedulerCache()
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                pol_imm,
                mongrel_kv_page="coarse_sys.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache_imm,
                hydrated_cache=None,
            )
        assert scache_imm.stats()["immutable_cache"]["entries"] == 0
        assert scache_imm.path_meta_entry_count == 0

        # 2. Same-stat in-place overwrite after rejection -> succeeds cleanly (no false fail).
        man_file.write_text(man_empty, encoding="utf-8")
        assert _coarse_stat_id(os.stat(man_file)) == st_init
        plan_empty = resolve_request_pages(
            pol,
            mongrel_kv_page="coarse_sys.mkkv",
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_empty is not None
        assert plan_empty.system_prompt_sha256 == EMPTY_SYSTEM_PROMPT_SHA256
        assert scache.path_meta_entry_count == 1

        # 3. Warm hit with unchanged manifest uses stat fast path with ZERO .mkkv reads!
        mkkv_reads = 0
        orig_read = mk_mod._read_confined_leaf_with_id

        def _spy_mkkv_read(parent_fd, leaf_name, *a, **kw):
            nonlocal mkkv_reads
            if str(leaf_name).endswith(".mkkv"):
                mkkv_reads += 1
            return orig_read(parent_fd, leaf_name, *a, **kw)

        monkeypatch.setattr(mk_mod, "_read_confined_leaf_with_id", _spy_mkkv_read)
        plan_warm = resolve_request_pages(
            pol,
            mongrel_kv_page="coarse_sys.mkkv",
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_warm is not None
        assert scache.stat_fast_path_hits == 1
        assert mkkv_reads == 0

        # 4. Accepted entry followed by SAME-STAT in-place manifest overwrite to
        #    non_empty_sys MUST fail closed (ZERO false pass) and evict stale entry!
        man_file.write_text(man_non_empty, encoding="utf-8")
        assert _coarse_stat_id(os.stat(man_file)) == st_init
        ev_before = scache.stat_stale_evictions
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                pol,
                mongrel_kv_page="coarse_sys.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache,
                hydrated_cache=None,
            )
        assert scache.stat_stale_evictions == ev_before + 1
        assert scache.path_meta_entry_count == 0

        # 5. Accepted entry for non_empty_sys followed by SAME-STAT in-place overwrite
        #    to EMPTY_SYSTEM_PROMPT_SHA256 MUST evict & accept (ZERO false fail)!
        plan_non_empty = resolve_request_pages(
            pol,
            mongrel_kv_page="coarse_sys.mkkv",
            observed_system_prompt_sha256=non_empty_sys,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_non_empty is not None
        assert plan_non_empty.system_prompt_sha256 == non_empty_sys
        assert scache.path_meta_entry_count == 1

        man_file.write_text(man_empty, encoding="utf-8")
        assert _coarse_stat_id(os.stat(man_file)) == st_init
        ev_before = scache.stat_stale_evictions
        plan_updated = resolve_request_pages(
            pol,
            mongrel_kv_page="coarse_sys.mkkv",
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_updated is not None
        assert plan_updated.system_prompt_sha256 == EMPTY_SYSTEM_PROMPT_SHA256
        assert scache.stat_stale_evictions == ev_before + 1
        assert scache.path_meta_entry_count == 1

        # 6. Explicit manifest_path variant hits stat fast path with ZERO .mkkv reads
        #    and catches same-stat in-place overwrite fail-closed!
        alt_man = tmp_path / "explicit_alt.manifest.json"
        alt_man.write_text(man_empty, encoding="utf-8")
        st_alt = _coarse_stat_id(os.stat(alt_man))
        plan_alt1 = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "coarse_sys.mkkv",
                "manifest_path": "explicit_alt.manifest.json",
            },
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_alt1 is not None
        mkkv_reads = 0
        hits_before = scache.stat_fast_path_hits
        plan_alt2 = resolve_request_pages(
            pol,
            mongrel_kv_page={
                "path": "coarse_sys.mkkv",
                "manifest_path": "explicit_alt.manifest.json",
            },
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache,
            hydrated_cache=None,
        )
        assert plan_alt2 is not None
        assert scache.stat_fast_path_hits == hits_before + 1
        assert mkkv_reads == 0

        alt_man.write_text(man_non_empty, encoding="utf-8")
        assert _coarse_stat_id(os.stat(alt_man)) == st_alt
        ev_before = scache.stat_stale_evictions
        with pytest.raises(MongrelKvSecurityError, match="system prompt"):
            resolve_request_pages(
                pol,
                mongrel_kv_page={
                    "path": "coarse_sys.mkkv",
                    "manifest_path": "explicit_alt.manifest.json",
                },
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache,
                hydrated_cache=None,
            )
        assert scache.stat_stale_evictions == ev_before + 1

        # 7. Same-stat in-place .raw sidecar overwrite under require_checksum MUST
        #    evict stale path_meta and fail closed (ZERO false pass)!
        raw_good = b"[mem:7] Original verified raw document payload!\n"
        raw_bad = b"[mem:7] Tampered same-len raw document payload!\n"
        assert len(raw_good) == len(raw_bad)
        raw_page = tmp_path / "raw_bound.mkkv"
        raw_page.write_bytes(blob)
        raw_sidecar = tmp_path / "raw_bound.raw"
        raw_sidecar.write_bytes(raw_good)
        st_raw = _coarse_stat_id(os.stat(raw_sidecar))
        raw_man = tmp_path / "raw_bound.manifest.json"
        raw_man.write_text(
            json.dumps(
                _make_canonical_manifest(
                    content_hash=compute_sha256_hex(raw_good),
                    checksum=compute_combined_page_checksum(raw_good, blob),
                    system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                )
            ),
            encoding="utf-8",
        )
        pol_ck = MongrelKvPolicy(
            allowed_dir=str(tmp_path),
            require_manifest=True,
            require_checksum=True,
        )
        scache_ck = MongrelKvSchedulerCache()
        plan_ck1 = resolve_request_pages(
            pol_ck,
            mongrel_kv_page="raw_bound.mkkv",
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache_ck,
            hydrated_cache=None,
        )
        assert plan_ck1 is not None
        mkkv_reads = 0
        plan_ck2 = resolve_request_pages(
            pol_ck,
            mongrel_kv_page="raw_bound.mkkv",
            observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
            scheduler_cache=scache_ck,
            hydrated_cache=None,
        )
        assert plan_ck2 is not None
        assert scache_ck.stat_fast_path_hits == 1
        assert mkkv_reads == 0

        raw_sidecar.write_bytes(raw_bad)
        assert _coarse_stat_id(os.stat(raw_sidecar)) == st_raw
        ev_before = scache_ck.stat_stale_evictions
        with pytest.raises(MongrelKvSecurityError, match="content_hash|checksum"):
            resolve_request_pages(
                pol_ck,
                mongrel_kv_page="raw_bound.mkkv",
                observed_system_prompt_sha256=EMPTY_SYSTEM_PROMPT_SHA256,
                scheduler_cache=scache_ck,
                hydrated_cache=None,
            )
        assert scache_ck.stat_stale_evictions == ev_before + 1
        assert scache_ck.path_meta_entry_count == 0
