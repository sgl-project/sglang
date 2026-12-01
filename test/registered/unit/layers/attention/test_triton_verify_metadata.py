import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
    WindowRail,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _BonusTokenVerifyInput(SpecInput):
    def __init__(self):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        self.draft_token_num = 6
        self.num_tokens_per_req = 7


class _RunnerIds:
    is_translating = False

    def pack_read_stream(
        self,
        plan,
        *,
        req_pool_indices,
        seq_lens,
        indptr,
        out,
        kv_start_idx=None,
        kind=IdSpaceKind.FULL,
        num_token_blocks=1,
    ):
        out.zero_()
        return False


class _RecordingTritonBackend(TritonAttnBackend):
    def build_unified_kv_indices(
        self,
        _prefix_kv_indptr,
        _prefix_kv_indices,
        extend_start_loc,
        extend_seq_lens,
        _extend_kv_indices,
        batch_size,
    ):
        self.recorded_extend_start_loc = extend_start_loc.clone()
        self.recorded_extend_seq_lens = extend_seq_lens.clone()
        return (
            torch.zeros(batch_size + 1, dtype=torch.int32),
            torch.zeros(batch_size * 7, dtype=torch.int64),
            torch.zeros(batch_size, dtype=torch.int32),
        )

    def extend_attention_fwd_unified(self, *_args, **_kwargs):
        self.recorded_window_start_pos = _kwargs["window_start_pos"].clone()
        return None


def _make_backend(batch_size, capture_width=7):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.device = torch.device("cpu")
    backend.num_draft_tokens = 9
    backend.target_verify_num_tokens_per_req = capture_width
    backend.max_kv_len = 128
    backend.qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.window_lengths = {}
    backend.window_write_sub_pools = ()
    backend.window_kv_indptr = {}
    backend.mask_indptr = torch.zeros(batch_size + 1, dtype=torch.int64)
    backend.cuda_graph_kv_indices = torch.zeros(256, dtype=torch.int64)
    backend.runner_ids = _RunnerIds()
    backend.sliding_window_size = None
    backend.verify_reads_window_kv_only = False
    backend.use_sliding_window_kv_pool = False
    backend._verify_mask = None
    return backend


def _make_forward_batch(batch_size, spec_info):
    seq_lens = torch.arange(32, 32 + batch_size, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=batch_size,
        input_ids=torch.zeros(batch_size * 7, dtype=torch.int64),
        req_pool_indices=torch.arange(batch_size, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        encoder_lens=None,
        spec_info=spec_info,
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        # A static pool's reads never touch the plan.
        iteration_ids=None,
    )


def _assert_verify_width(backend, batch_size):
    assert torch.equal(
        backend.forward_metadata.qo_indptr,
        torch.arange(0, (batch_size + 1) * 7, 7, dtype=torch.int32),
    )
    assert backend.forward_metadata.max_extend_len == 7


def test_eager_target_verify_uses_bonus_token_width():
    batch_size = 2
    backend = _make_backend(batch_size, capture_width=9)
    spec_info = _BonusTokenVerifyInput()

    backend.init_forward_metadata(_make_forward_batch(batch_size, spec_info))

    assert spec_info.draft_token_num == 6
    assert spec_info.num_tokens_per_req == 7
    _assert_verify_width(backend, batch_size)
    assert torch.equal(
        backend.forward_metadata.mask_indptr,
        torch.tensor([0, 273, 553], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("batch_size", "raw_batch_size"),
    ((2, 2), (4, 3)),
)
@pytest.mark.parametrize("unset_width", (None, -1, 0))
def test_graph_capture_and_padded_replay_use_bonus_token_width(
    batch_size, raw_batch_size, unset_width
):
    backend = _make_backend(batch_size)
    capture_spec = None
    if unset_width is not None:
        capture_spec = SpecInput(SpecInputType.EAGLE_VERIFY)
        capture_spec.num_tokens_per_req = unset_width
    capture_batch = _make_forward_batch(batch_size, capture_spec)

    backend.init_forward_metadata_out_graph(
        capture_batch,
        in_capture=True,
    )
    _assert_verify_width(backend, batch_size)

    spec_info = _BonusTokenVerifyInput()
    replay_batch = _make_forward_batch(batch_size, spec_info)
    replay_batch.seq_lens[raw_batch_size:] = 1

    backend.init_forward_metadata_out_graph(
        replay_batch,
        in_capture=False,
    )

    _assert_verify_width(backend, batch_size)


def _make_extend_backend(
    batch_size,
    *,
    deterministic,
    backend_cls=TritonAttnBackend,
    k_buffer=None,
    v_buffer=None,
):
    backend = backend_cls.__new__(backend_cls)
    backend.device = torch.device("cpu")
    backend.dcp_size = 1
    backend.enable_deterministic = deterministic
    backend.use_dense_fp8_chunked_prefill = False
    backend.allow_bidirectional_attention_in_extend = False
    backend.page_size = 1
    backend.use_mla = False
    backend.use_sliding_window_kv_pool = False
    backend.window_write_sub_pools = ()
    kb = torch.zeros((1, 1, 4)) if k_buffer is None else k_buffer
    vb = torch.zeros((1, 1, 4)) if v_buffer is None else v_buffer
    layer_kv = SimpleNamespace(kv=lambda: (kb, vb), key=lambda: kb, value=lambda: vb)
    # The window layer's KV lives in the full sub-pool; its one rail reads it.
    backend.token_to_kv_pool = SimpleNamespace(
        dtype=kb.dtype,
        layer_router=SimpleNamespace(
            read=lambda _layer_id: layer_kv,
            route=lambda _layer_id: SimpleNamespace(sub_pool="full"),
        ),
    )
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=7,
        num_kv_splits=None,
        kv_indptr=torch.zeros(batch_size + 1, dtype=torch.int32),
        kv_indices=torch.zeros(1, dtype=torch.int64),
        qo_indptr=torch.arange(batch_size + 1, dtype=torch.int32) * 7,
        custom_mask=None,
        mask_indptr=None,
        windows={
            "full": WindowRail(
                kv_indptr=torch.zeros(batch_size + 1, dtype=torch.int32),
                kv_indices=torch.zeros(batch_size * 10, dtype=torch.int64),
            )
        },
    )
    backend.dllm_attention = None
    backend.draft_bf16_dot = False
    backend.use_verify_gfx115 = False
    backend.verify_mla_draft_fwd = None
    backend.use_verify_shared_kv = False
    backend.use_verify_splitkv = False
    backend.full_cg_extend_buffers = None
    backend.is_hip_dspark_draft = False
    return backend


def _make_layer(sliding_window_size):
    return SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=1,
        k_scale=None,
        v_scale=None,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=sliding_window_size,
        window_anchor_at_start=False,
        scaling=0.5,
        xai_temperature_len=None,
    )


@pytest.mark.parametrize("with_spec_info", (False, True))
def test_unified_target_verify_uses_resolved_metadata(with_spec_info):
    batch_size = 2
    backend = _make_extend_backend(
        batch_size, deterministic=True, backend_cls=_RecordingTritonBackend
    )
    backend.forward_metadata.windows["full"].kv_indptr = torch.tensor(
        [0, 8, 20], dtype=torch.int32
    )
    layer = _make_layer(sliding_window_size=16)
    forward_batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.TARGET_VERIFY,
        mha_one_shot=False,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        extend_seq_lens=None,
        extend_start_loc=None,
        extend_prefix_lens=None,
        seq_lens=torch.tensor([32, 64], dtype=torch.int64),
        spec_info=_BonusTokenVerifyInput() if with_spec_info else None,
    )
    q = torch.zeros((batch_size * 7, 4))

    output = backend.forward_extend(
        q,
        q,
        q,
        layer,
        forward_batch,
        save_kv_cache=False,
    )

    assert output.shape == q.shape
    assert torch.equal(
        backend.recorded_extend_seq_lens,
        torch.tensor([7, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_extend_start_loc,
        torch.tensor([0, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_window_start_pos,
        torch.tensor([24, 52], dtype=torch.int64),
    )


def _run_shared_kv_extend(
    k_buffer,
    v_buffer,
    cache_loc,
    q_dtype,
    scales=(None, None),
    layer=None,
    prefix_len=0,
):
    extend_len = cache_loc.numel()
    k_scale, v_scale = scales
    recorded = {}

    def record_extend(*args, **_kwargs):
        recorded.update(
            k_extend=args[1],
            v_extend=args[2],
            k_buffer=args[4],
            v_buffer=args[5],
            k_descale=args[13],
            v_descale=args[14],
        )

    backend = _make_extend_backend(
        1, deterministic=False, k_buffer=k_buffer, v_buffer=v_buffer
    )
    backend.forward_metadata.max_extend_len = extend_len
    backend.forward_metadata.qo_indptr = torch.tensor(
        [0, extend_len], dtype=torch.int32
    )
    if prefix_len > 0:
        backend.forward_metadata.kv_indptr = torch.tensor(
            [0, prefix_len], dtype=torch.int32
        )
        backend.forward_metadata.kv_indices = torch.arange(
            prefix_len, dtype=torch.int64
        )
    backend.extend_attention_fwd = record_extend

    if layer is None:
        layer = _make_layer(sliding_window_size=-1)
        if k_scale is not None:
            layer.k_scale = torch.tensor(k_scale, dtype=torch.float32)
            layer.v_scale = torch.tensor(v_scale, dtype=torch.float32)
            layer.k_scale_float, layer.v_scale_float = k_scale, v_scale

    forward_batch = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        out_cache_loc=cache_loc,
        extend_seq_lens_cpu=[extend_len],
    )
    q = torch.zeros(
        (extend_len, layer.tp_q_head_num * layer.qk_head_dim), dtype=q_dtype
    )
    backend.forward_extend(q, None, None, layer, forward_batch, save_kv_cache=False)
    return recorded


@pytest.mark.parametrize(
    ("kv_dtype", "q_dtype"),
    ((torch.float8_e4m3fn, torch.bfloat16), (torch.float8_e5m2, torch.float16)),
)
@pytest.mark.parametrize("scales", ((None, None), (1.0, 1.0), (2.5, 0.5)))
def test_shared_kv_fp8_extend_dequantizes_and_restores_scales(
    kv_dtype, q_dtype, scales
):
    """Shared-KV extend on an FP8 cache must pass K/V in q.dtype with scales restored,
    and must leave the shared KV pool unmodified."""
    k_scale, v_scale = scales
    base = torch.arange(32, dtype=torch.float32).reshape(8, 1, 4)
    k_buf = (base * 0.25).to(kv_dtype)
    v_buf = (base * -0.125).to(kv_dtype)
    k_orig, v_orig = k_buf.clone(), v_buf.clone()
    cache_loc = torch.tensor([5, 1, 7, 2], dtype=torch.int64)

    rec = _run_shared_kv_extend(k_buf, v_buf, cache_loc, q_dtype, scales)

    exp_k = k_orig[cache_loc].to(q_dtype) * (1.0 if k_scale is None else k_scale)
    exp_v = v_orig[cache_loc].to(q_dtype) * (1.0 if v_scale is None else v_scale)
    assert rec["k_extend"].dtype == q_dtype and rec["v_extend"].dtype == q_dtype
    torch.testing.assert_close(rec["k_extend"], exp_k)
    torch.testing.assert_close(rec["v_extend"], exp_v)
    assert rec["k_buffer"] is k_buf and rec["v_buffer"] is v_buf
    assert rec["k_descale"] == (1.0 if k_scale is None else k_scale)
    assert rec["v_descale"] == (1.0 if v_scale is None else v_scale)
    assert torch.equal(k_buf.view(torch.uint8), k_orig.view(torch.uint8))
    assert torch.equal(v_buf.view(torch.uint8), v_orig.view(torch.uint8))


def test_shared_kv_matching_dtype_skips_scale_reapplication():
    """A KV cache in q's dtype holds unscaled K/V, so neither the shared-KV read-back
    nor the cached-prefix descales may apply checkpoint scales."""
    base = torch.arange(32, dtype=torch.bfloat16).reshape(8, 1, 4)
    k_buf, v_buf = base * 0.25, base * -0.5
    cache_loc = torch.tensor([3, 0, 6, 1], dtype=torch.int64)

    rec = _run_shared_kv_extend(
        k_buf, v_buf, cache_loc, torch.bfloat16, (2.5, 0.5), prefix_len=2
    )

    assert rec["k_extend"].dtype == torch.bfloat16
    assert rec["v_extend"].dtype == torch.bfloat16
    assert rec["k_descale"] == 1.0 and rec["v_descale"] == 1.0
    torch.testing.assert_close(rec["k_extend"], k_buf[cache_loc])
    torch.testing.assert_close(rec["v_extend"], v_buf[cache_loc])


def test_block16_fp4_shared_extend_uses_dequantized_rows_once():
    """Block-16 FP4 returns BF16 rows with block scales restored. A shared layer
    with FP16 queries must use them directly for both prefix and current tokens."""
    from unittest.mock import Mock

    # One prefix and one new token. At q=0 both receive weight 1/2.
    k = torch.ones((2, 1, 4), dtype=torch.bfloat16)
    v = torch.tensor([2, 6], dtype=torch.bfloat16).view(2, 1, 1).expand_as(k)
    layer_kv = SimpleNamespace(
        kv=Mock(return_value=(k, v)),
        key=Mock(return_value=k),
        value=Mock(return_value=v),
    )
    backend = _make_extend_backend(1, deterministic=False)
    backend.token_to_kv_pool.dtype = torch.float4_e2m1fn_x2
    backend.token_to_kv_pool.layer_router.read = lambda _: layer_kv
    backend.forward_metadata.max_extend_len = 1
    backend.forward_metadata.qo_indptr = torch.tensor([0, 1], dtype=torch.int32)
    backend.forward_metadata.kv_indptr = torch.tensor([0, 1], dtype=torch.int32)
    backend.forward_metadata.kv_indices = torch.tensor([0], dtype=torch.int64)

    def one_token_attention(
        q, k_extend, v_extend, out, k_cache, v_cache, *args, **kwargs
    ):
        k_descale, v_descale = args[7:9]
        assert k_descale == 1.0
        torch.testing.assert_close(k_extend, k[1:].to(q.dtype))
        assert v_extend.dtype == q.dtype
        out.copy_((v_cache[:1].to(q.dtype) * v_descale + v_extend) / 2)

    backend.extend_attention_fwd = one_token_attention
    layer = _make_layer(sliding_window_size=-1)
    layer.k_scale = torch.tensor(2.5)
    layer.v_scale = torch.tensor(0.5)
    layer.k_scale_float, layer.v_scale_float = 2.5, 0.5
    q = torch.zeros((1, 4), dtype=torch.float16)
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        out_cache_loc=torch.tensor([1], dtype=torch.int64),
        extend_seq_lens_cpu=[1],
    )
    output = backend.forward_extend(q, None, None, layer, batch, save_kv_cache=False)

    torch.testing.assert_close(output, torch.full_like(q, 4))
    layer_kv.kv.assert_called_once_with()
    layer_kv.key.assert_called_once_with()
    layer_kv.value.assert_called_once_with()


@pytest.mark.parametrize("owner_first", (True, False))
def test_gemma_shared_kv_binds_donor_scales_for_one_token_extend(owner_first):
    """A KV-shared Gemma layer must read its donor's cache with the donor's KV scales,
    whichever layer is processed first."""
    import socket
    from unittest.mock import patch

    from transformers import Gemma3nTextConfig, Gemma4TextConfig

    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.models.gemma3n_causal import Gemma3nTextModel
    from sglang.srt.models.gemma4_causal import Gemma4TextModel
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    if torch.distributed.is_initialized():
        pytest.skip("requires an isolated distributed test process")

    class _KVQuantCfg(QuantizationConfig):
        def get_name(self):
            return "fp8"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 0

        @classmethod
        def get_config_filenames(cls):
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            if isinstance(layer, RadixAttention):
                return BaseKVCacheMethod(self)
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None

        def get_scaled_act_names(self):
            return []

    reset_context()
    server = ServerArgs(model_path="dummy", device="cpu", tp_size=1)
    publish(server, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="gloo",
    )
    initialize_model_parallel()
    initialize_dp_attention(server)
    try:
        common = dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_kv_shared_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            vocab_size_per_layer_input=32,
            hidden_size_per_layer_input=4,
            max_position_embeddings=32,
            sliding_window=16,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        with patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            m4 = Gemma4TextModel(
                Gemma4TextConfig(global_head_dim=8, **common),
                quant_config=_KVQuantCfg(),
            )
            m3 = Gemma3nTextModel(
                Gemma3nTextConfig(**common),
                quant_config=_KVQuantCfg(),
            )

        order = (0, 1, 2, 3) if owner_first else (3, 2, 1, 0)
        for model, stale_reader_v_scale in ((m4, None), (m3, 4.0)):
            model.layers[0].self_attn.attn.k_scale.fill_(1.0)
            model.layers[0].self_attn.attn.v_scale.fill_(0.5)
            model.layers[1].self_attn.attn.k_scale.fill_(2.0)
            model.layers[1].self_attn.attn.v_scale.fill_(0.25)
            if stale_reader_v_scale is not None:
                model.layers[2].self_attn.attn.v_scale.fill_(stale_reader_v_scale)
            for idx in order:
                attn = model.layers[idx].self_attn.attn
                attn.quant_method.process_weights_after_loading(attn)

            for donor_idx, reader_idx, exp_k, exp_v in (
                (0, 2, 1.0, 0.5),
                (1, 3, 2.0, 0.25),
            ):
                donor = model.layers[donor_idx].self_attn.attn
                reader = model.layers[reader_idx].self_attn.attn
                assert reader.k_scale_float == exp_k and reader.v_scale_float == exp_v
                assert reader.k_scale.item() == exp_k and reader.v_scale.item() == exp_v
                # Binding must not register submodules or cycles on either module.
                assert dict(donor.named_modules()) == {"": donor}
                assert dict(reader.named_modules()) == {"": reader}

        # 1-token prefill on shared Gemma 4 layer reading donor 0's FP8 KV pool
        # (donor wrote v / 0.5 into v_buf, so missing donor scale would return 2x V).
        reader = m4.layers[2].self_attn.attn
        k_true = torch.tensor([[[1.0, 2.0, -1.0, 0.5, 1.5, -2.0, 0.25, 3.0]]])
        v_true = torch.tensor([[[0.5, -1.0, 1.5, 2.0, -0.5, 1.0, -1.5, 0.25]]])
        k_buf = (k_true / 1.0).to(torch.float8_e4m3fn)
        v_buf = (v_true / 0.5).to(torch.float8_e4m3fn)
        rec = _run_shared_kv_extend(
            k_buf,
            v_buf,
            torch.tensor([0], dtype=torch.int64),
            torch.bfloat16,
            layer=reader,
        )
        assert rec["k_descale"] == 1.0 and rec["v_descale"] == 0.5
        torch.testing.assert_close(rec["k_extend"], k_true.to(torch.bfloat16))
        torch.testing.assert_close(rec["v_extend"], v_true.to(torch.bfloat16))

        # On a BF16 KV pool the donor stores K/V unchanged, so a cached-prefix
        # hit on the shared reader must use unit descales (not donor v_scale=0.5).
        bf16_k = torch.cat((k_true, k_true), dim=0).to(torch.bfloat16)
        bf16_v = torch.cat((v_true, v_true), dim=0).to(torch.bfloat16)
        bf16_rec = _run_shared_kv_extend(
            bf16_k,
            bf16_v,
            torch.tensor([1], dtype=torch.int64),
            torch.bfloat16,
            layer=reader,
            prefix_len=1,
        )
        assert bf16_rec["k_descale"] == 1.0 and bf16_rec["v_descale"] == 1.0
        torch.testing.assert_close(bf16_rec["k_extend"], k_true.to(torch.bfloat16))
        torch.testing.assert_close(bf16_rec["v_extend"], v_true.to(torch.bfloat16))
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


def test_mxfp8_kv_cache_rejects_triton_backend(tmp_path):
    """Startup must reject MXFP8 KV cache wherever Triton reads an MXFP8 pool,
    including draft pools and late attention-backend overrides."""
    import json
    from unittest.mock import patch

    from sglang.srt.arg_groups.kv_cache_hook import handle_mxfp8_kv_cache_compatibility
    from sglang.srt.runtime_context import override_platform
    from sglang.srt.server_args import ServerArgs

    blackwell = dict(
        is_cuda=True,
        is_hip=False,
        is_blackwell=True,
        is_sm100=True,
        is_sm100_or_sm110=True,
        is_sm120=False,
    )
    with override_platform(**blackwell):
        for kwargs in (
            dict(kv_cache_dtype="mxfp8", attention_backend="triton", page_size=128),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                prefill_attention_backend="triton",
            ),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                decode_attention_backend="triton",
            ),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_algorithm="EAGLE",
                speculative_draft_attention_backend="triton",
            ),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_algorithm="EAGLE",
                speculative_draft_attention_backend="triton",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            # Python Engine with BF16 target + explicit MXFP8 draft on Triton
            # (explicit draft backend or inherited from Triton target).
            dict(
                kv_cache_dtype="bf16",
                attention_backend="fa4",
                speculative_algorithm="EAGLE",
                speculative_draft_attention_backend="triton",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            dict(
                kv_cache_dtype="bf16",
                attention_backend="triton",
                speculative_algorithm="EAGLE",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            # Both the frozen runner (top-k 1) and tree backend read target KV.
            *(
                dict(
                    kv_cache_dtype="mxfp8",
                    attention_backend="fa4",
                    speculative_algorithm="FROZEN_KV_MTP",
                    speculative_eagle_topk=topk,
                    speculative_draft_attention_backend="triton",
                    speculative_draft_kv_cache_dtype="bf16",
                )
                for topk in (1, 2)
            ),
            # Without a draft backend, these drafts run on the target's
            # prefill/decode pair, so Triton decode reads the MXFP8 draft pool.
            *(
                dict(
                    kv_cache_dtype="bf16",
                    prefill_attention_backend="fa4",
                    decode_attention_backend="triton",
                    speculative_algorithm=algo,
                    speculative_draft_kv_cache_dtype="mxfp8",
                )
                for algo in ("EAGLE", "STANDALONE")
            ),
        ):
            args = ServerArgs(model_path="dummy", **kwargs)
            flag = (
                "--speculative-draft-kv-cache-dtype mxfp8"
                if kwargs.get("speculative_draft_kv_cache_dtype") == "mxfp8"
                else "--kv-cache-dtype mxfp8"
            )
            with pytest.raises(ValueError, match=f"^{flag}.*Triton"):
                handle_mxfp8_kv_cache_compatibility(args)

        for kwargs in (
            dict(kv_cache_dtype="mxfp8", attention_backend="fa4"),
            # Unused draft settings when no draft worker runs must not block startup.
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_draft_attention_backend="triton",
            ),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_algorithm="NGRAM",
                speculative_draft_attention_backend="triton",
            ),
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_algorithm="EAGLE",
                speculative_draft_attention_backend="triton",
                speculative_draft_kv_cache_dtype="bf16",
            ),
            dict(
                kv_cache_dtype="bf16",
                attention_backend="triton",
                speculative_algorithm="EAGLE",
                speculative_draft_attention_backend="fa4",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            # A frozen draft reads the BF16 target even with an MXFP8 override.
            dict(
                kv_cache_dtype="bf16",
                prefill_attention_backend="fa4",
                decode_attention_backend="triton",
                speculative_algorithm="FROZEN_KV_MTP",
                speculative_eagle_topk=2,
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            # A frozen draft without an override uses the FA4 target backend.
            dict(
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
                speculative_algorithm="FROZEN_KV_MTP",
                speculative_eagle_topk=1,
            ),
            # DFLASH inherits prefill FA4 (not decode Triton) and stores BF16.
            dict(
                kv_cache_dtype="bf16",
                prefill_attention_backend="fa4",
                decode_attention_backend="triton",
                speculative_algorithm="DFLASH",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
        ):
            handle_mxfp8_kv_cache_compatibility(
                ServerArgs(model_path="dummy", **kwargs)
            )

        # Late backend override: HRM-Text prefix_lm passes the early MXFP8 gate
        # as FA4 and then switches to Triton in handle_model_capability_adjustments.
        hrm_dir = tmp_path / "hrm_text"
        hrm_dir.mkdir()
        (hrm_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["HrmTextForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                    "prefix_lm": True,
                }
            )
        )
        with patch(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            return_value=183000,
        ):
            hrm_args = ServerArgs(
                model_path=str(hrm_dir),
                device="cuda",
                kv_cache_dtype="mxfp8",
                attention_backend="fa4",
            )
            with pytest.raises(ValueError, match="Triton"):
                hrm_args.resolve_once()

    with override_platform(
        is_cuda=True,
        is_hip=False,
        is_sm90=True,
        is_blackwell=False,
        is_sm100=False,
        is_sm120=False,
    ):
        with pytest.raises(
            ValueError, match="^--speculative-draft-kv-cache-dtype mxfp8.*Blackwell"
        ):
            handle_mxfp8_kv_cache_compatibility(
                ServerArgs(
                    model_path="dummy",
                    kv_cache_dtype="bf16",
                    attention_backend="fa4",
                    speculative_algorithm="EAGLE",
                    speculative_draft_attention_backend="fa4",
                    speculative_draft_kv_cache_dtype="mxfp8",
                )
            )
        # DFLASH + FA4 draft overrides quantized KV back to BF16 at runtime, so
        # Hopper must not reject it for requesting mxfp8 on the draft.
        for kwargs in (
            dict(
                kv_cache_dtype="bf16",
                attention_backend="fa3",
                speculative_algorithm="DFLASH",
                speculative_draft_attention_backend="fa4",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
            dict(
                kv_cache_dtype="bf16",
                prefill_attention_backend="fa4",
                decode_attention_backend="triton",
                speculative_algorithm="DFLASH",
                speculative_draft_kv_cache_dtype="mxfp8",
            ),
        ):
            handle_mxfp8_kv_cache_compatibility(
                ServerArgs(model_path="dummy", **kwargs)
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_replicated_draft_metadata_and_writes_share_physical_ids():
    """Replicated draft metadata must read the relocated rows written by attention."""
    from sglang.srt.configs.attention_execution import attention_dcp_size
    from sglang.srt.mem_cache.kv.alloc.id_space import ReplicatedTokenIds, UnitIds
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    owner = UnitIds(
        num_virtual_ids=4,
        num_physical_units=4,
        unit_tokens=4,
        shards_under_dcp=True,
        device="cpu",
    )
    owner.reset()
    owner.bind(torch.tensor([1]), torch.tensor([3]))
    replicated = ReplicatedTokenIds(owner, factor=2)
    virtual = torch.arange(8, 16)
    runner_ids = RunnerIds.__new__(RunnerIds)
    runner_ids.req_to_token = virtual.view(1, -1)
    runner_ids.page_size = 4
    runner_ids.device = "cpu"
    runner_ids._spaces = {IdSpaceKind.FULL: replicated.space(IdSpaceKind.FULL)}
    runner_ids._role_sub_pools = {}
    runner_ids.is_translating = True
    runner_ids.defer_read_translate = False
    plan = runner_ids.plan(
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        seq_lens_cpu=torch.tensor([8]),
        write_virtual=virtual,
    )
    batch = SimpleNamespace(positions=torch.arange(8))
    plan.bind(batch, runner_ids)
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.runner_ids = runner_ids
    backend.kv_indptr = torch.zeros(2, dtype=torch.int32)
    backend.dcp_size = attention_dcp_size(
        backend="triton",
        model_config=None,
        dcp_size=2,
        is_draft_worker=True,
        is_dspark=True,
        is_hip=True,
    )
    backend.dcp_rank = 0
    stored = torch.full((40,), -1, dtype=torch.int64)

    def store(layer, loc, k, v, **kwargs):
        assert loc.physical
        assert not kwargs
        stored[loc.loc] = k

    from sglang.srt.mem_cache.kv.router import PlainPoolRouter

    pool = SimpleNamespace(start_layer=0, set_kv_buffer=store)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    backend.token_to_kv_pool = pool
    values = torch.arange(100, 108)
    backend._set_kv_buffer(
        batch,
        SimpleNamespace(layer_id=0),
        KVWriteLoc(batch.out_cache_loc, physical=True),
        values,
        values,
    )
    torch.testing.assert_close(batch.out_cache_loc, torch.arange(24, 32))
    # The same entry point fills eager and address-stable graph index buffers.
    indices = torch.empty(8, dtype=torch.int64)
    address = indices.data_ptr()
    for physical_page in (3, 2):
        owner.bind(torch.tensor([1]), torch.tensor([physical_page]))
        plan = runner_ids.plan(
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([8]),
            seq_lens_cpu=torch.tensor([8]),
            write_virtual=virtual,
        )
        plan.bind(batch, runner_ids)
        backend._set_kv_buffer(
            batch,
            SimpleNamespace(layer_id=0),
            KVWriteLoc(batch.out_cache_loc, physical=True),
            values,
            values,
        )
        backend._fill_kv_indptr_and_indices(
            plan, 1, torch.tensor([8]), torch.tensor([0]), indices
        )
        assert indices.data_ptr() == address
        torch.testing.assert_close(indices, batch.out_cache_loc)
        torch.testing.assert_close(stored[indices], values)
