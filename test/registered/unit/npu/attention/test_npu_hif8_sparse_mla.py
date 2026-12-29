"""CPU contracts for the GLM HiF8 sparse attention path."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.attention.hif8_sparse_mla import HiF8SparseMLA
from sglang.srt.hardware_backend.npu.kv_capability import resolve_kv_capability
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_qk_hif8_per_tensor import (
    ModelSlimQKHiF8PerTensorScheme,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _layer(index, q_scale=0.5, k_scale=0.25):
    layer = torch.nn.Module()
    layer.layer_id = index
    layer.scaling = 0.125
    scheme = ModelSlimQKHiF8PerTensorScheme(f"model.layers.{index}.self_attn", "hif8")
    scheme.create_weights(layer, kv_lora_rank=512, qk_rope_head_dim=0)
    layer.scheme = scheme
    if q_scale is not None:
        layer.fa_q_scale.weight_loader(layer.fa_q_scale, torch.tensor(q_scale))
    layer.fa_k_scale.weight_loader(layer.fa_k_scale, torch.full((8, 1), k_scale))
    scheme.process_weights_after_loading(layer)
    return layer


@pytest.mark.parametrize(
    "scale", [0.0, -1.0, float("inf"), float("nan"), None, [1.0, 2.0], []]
)
def test_invalid_static_scales(scale):
    with pytest.raises(ValueError, match="scale"):
        _layer(0, q_scale=scale)


@pytest.mark.parametrize("draft", [False, True])
def test_glm_hif8_scale_loading_is_npu_only(monkeypatch, draft):
    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
    from sglang.srt.models import glm5_next
    from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN

    layer = _layer(0)
    prefix = "model.decoder" if draft else "model.layers.0"
    source = f"model.language_model.layers.{2 if draft else 0}.self_attn"
    quant = ModelSlimConfig({f"{source}.quant_type": "QK_HIF8_PER_TENSOR"})
    quant.configure_kv_cache_quantization("hif8")
    assert isinstance(
        quant.get_modelslim_kv_scheme(source), ModelSlimQKHiF8PerTensorScheme
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            n_routed_experts=0, num_hidden_layers=2, num_nextn_predict_layers=1
        ),
        model=SimpleNamespace(decoder=SimpleNamespace(self_attn=layer)),
        num_fused_shared_experts=0,
        quant_config=quant,
        named_parameters=lambda: (
            (f"{prefix}.self_attn.attn_mqa.{name}", param)
            for name, param in layer.named_parameters()
        ),
    )
    monkeypatch.setattr(
        glm5_next.DeepseekV2WeightLoaderMixin,
        "post_load_weights",
        lambda *a, **kw: None,
    )
    load = (
        Glm5NextForConditionalGenerationNextN.load_weights
        if draft
        else glm5_next.Glm5NextForConditionalGeneration.load_weights
    )
    weights = [
        (f"{source}.fa_q.scale", torch.tensor(2.0)),
        (f"{source}.fa_k.scale", torch.tensor(3.0)),
    ]
    monkeypatch.setattr(glm5_next, "is_npu", lambda: True)
    load(model, weights)
    assert (layer.fa_q_scale.item(), layer.fa_k_scale.item()) == (2.0, 3.0)

    # Reusing the class mapper must not leak HiF8 rules into other loads.
    monkeypatch.setattr(glm5_next, "is_npu", lambda: False)
    load(model, [(f"{source}.fa_q.scale", torch.tensor(4.0))])
    assert layer.fa_q_scale.item() == 2.0


def test_hif8_dtype_is_limited_to_npu_kpool(monkeypatch):
    from sglang.srt.mem_cache import kv_cache_dtype

    hf = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        index_topk=2048,
        index_kpool=4,
        index_kpool_compress=True,
    )
    model = SimpleNamespace(
        hf_config=hf, kv_lora_rank=512, qk_rope_head_dim=0, quantization="modelslim"
    )

    def resolve(draft=False):
        return kv_cache_dtype.configure_kv_cache_dtype(
            server_args_kv_cache_dtype="hif8",
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_draft_worker=draft,
            is_dflash=False,
            speculative_draft_attention_backend="ascend",
            model_config=model,
        )

    monkeypatch.setattr(kv_cache_dtype.current_platform, "is_npu", lambda: False)
    with pytest.raises(ValueError, match="Ascend 950"):
        resolve()
    monkeypatch.setattr(kv_cache_dtype.current_platform, "is_npu", lambda: True)
    assert resolve() == resolve(draft=True) == ("hif8", torch.uint8)
    hf.index_kpool_compress = False
    with pytest.raises(ValueError, match="compressed KPool"):
        resolve()


def test_dsa_storage():
    from sglang.srt.mem_cache.kv_cache_dtype import (
        QUANT_MODE_TOKEN_FP8,
        resolve_indexer_quant_mode,
    )

    # A byte storage dtype alone must not select the HiF8 indexer recipe.
    raw = resolve_kv_capability(
        kv_cache_dtype=torch.uint8, is_arch35=True, soc_name="950"
    )
    assert not raw.is_hif8 and not raw.indexer_quant
    assert resolve_indexer_quant_mode(None, torch.uint8, kpool_compressed=True) is None
    assert (
        resolve_indexer_quant_mode(
            None, torch.uint8, main_kv_cache_dtype_str="hif8", kpool_compressed=True
        )
        == QUANT_MODE_TOKEN_FP8
    )
    cap = resolve_kv_capability(
        kv_cache_dtype=torch.uint8,
        kv_cache_dtype_str="hif8",
        is_arch35=True,
        soc_name="950",
    )
    assert cap.is_hif8
    assert cap.supported and not cap.main_kv_packed
    assert cap.main_kv_scale_dtype is None
    assert cap.indexer_quant and cap.indexer_kv_dtype == torch.float8_e4m3fn
    assert cap.indexer_scale_dtype == torch.float32
    assert not resolve_kv_capability(
        kv_cache_dtype=torch.uint8,
        kv_cache_dtype_str="hif8",
        is_arch35=False,
        soc_name="A3",
    ).supported
    fp8 = resolve_kv_capability(
        kv_cache_dtype=torch.float8_e4m3fn, is_arch35=True, soc_name="950"
    )
    assert fp8.main_kv_packed and fp8.main_kv_scale_dtype == torch.float32


class _ReferenceOps:
    """CPU operator double for exactly representable nonnegative integer codes.

    This checks scale direction, page lookup and sparse softmax, not HiF8 rounding.
    """

    def __init__(self):
        self.plans = []

    @staticmethod
    def get_quant_sparse_flash_mla_metadata_size(device):
        return 1024

    def quant_sparse_flash_mla_metadata(self, **kw):
        self.plans.append(
            (
                kw["cu_seqlens_q"].clone(),
                kw["ori_topk_length"].clone(),
                kw["seqused_q"].clone(),
            )
        )
        assert kw["ori_mask_mode"] == 0 and kw["layout_kv"] == "PA_BBND"
        return torch.full((1024,), len(self.plans), dtype=torch.int32)

    def quant_sparse_flash_mla(self, q, **kw):
        assert kw["metadata"][0] == len(self.plans)
        cu, lengths, used = self.plans[-1]
        assert cu[-1] == q.shape[0]
        assert torch.equal(used, kw["seqused_q"])
        assert torch.equal(cu, kw["cu_seqlens_q"])
        assert torch.equal(lengths, kw["ori_topk_length"])
        cache = kw["ori_kv"].float() * kw["ori_kv_descale"]
        self.indices = kw["ori_sparse_indices"]
        out = torch.full_like(q, float("nan"), dtype=torch.bfloat16)
        for b, (start, end) in enumerate(zip(cu[:-1], cu[1:])):
            pages = cache[kw["ori_block_table"][b].long()].flatten(0, 1)[:, 0]
            assert used[b] <= end - start
            for row in range(start, start + used[b]):
                ids = kw["ori_sparse_indices"][row, 0, : lengths[row, 0]]
                assert torch.all((ids >= 0) & (ids < kw["seqused_ori_kv"][b]))
                if self.indices.shape[-1] != HiF8SparseMLA.FUSED_TOPK_WIDTH:
                    assert torch.equal(ids, ids.sort().values)
                kv = pages[ids.long()]
                score = (q[row].float() * kw["q_descale"]) @ kv.T * kw["softmax_scale"]
                probs = torch.cat([score, kw["sinks"][:, None]], dim=1).softmax(-1)
                out[row] = probs[:, :-1] @ kv
        return out, None


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("fused", [False, True])
def test_decode_and_mtp_plan_lifetime(monkeypatch, width, fused):
    def encode(x, reciprocal, offset, dtype, axis, div_mode):
        assert x.dtype == reciprocal.dtype == torch.bfloat16
        assert offset is None and dtype == "hif8" and axis == -1 and not div_mode
        return (x * reciprocal).to(torch.uint8)

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_quantize=encode, hifloat8="hif8")
    )
    ops = _ReferenceOps()
    rows = 2 * width
    state = HiF8SparseMLA(ops, "cpu", 2, 2, rows)
    addresses = [
        x.data_ptr() for x in (state.plan, state.cu_q, state.lengths, state.sinks)
    ]
    table = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    ends = torch.tensor([width, rows])
    prepared = []

    def prepare(ids, query_ends, cu_q, used_q, lengths, empty_rows):
        prepared.append(ids.clone())
        cu_q.copy_(torch.tensor([0, width, rows]))
        used_q.copy_(torch.diff(query_ends, prepend=query_ends.new_zeros(1)))
        lengths.copy_((ids >= 0).sum(-1))
        lengths[query_ends[-1] :] = 0
        empty_rows.copy_(lengths.unsqueeze(-1) == 0)

    monkeypatch.setitem(
        sys.modules,
        "sgl_kernel_npu.operators.attention.prepare_hif8_qsmla",
        SimpleNamespace(prepare_hif8_qsmla=prepare),
    )
    lens = torch.tensor([4, 4], dtype=torch.int32)
    q = torch.zeros(rows, 2, 512, dtype=torch.bfloat16)
    q[:, :, 0] = 2
    latent = torch.zeros(2, 2, 1, 512, dtype=torch.bfloat16)
    latent[:, :, 0, 0] = torch.tensor([[3, 4], [1, 2]])
    if fused:
        indices = torch.full(
            (rows, HiF8SparseMLA.FUSED_TOPK_WIDTH), -1, dtype=torch.int32
        )
        indices[:, :2] = torch.tensor([2, 0])
    else:
        indices = torch.tensor([[2, -1, 0, -1]] * rows, dtype=torch.int32)
    original = indices.clone()

    def run(layer, ids):
        cache, _, _ = layer.scheme.quantize_cache(latent, None)
        assert cache.dtype == torch.uint8 and cache.shape[-1] == 512
        return state.forward(
            layer, q, cache, ids, table, ends, lens, width, fixed_width=True
        )

    result = run(_layer(2), indices)
    values = torch.tensor([1.0, 3.0])
    expected = torch.softmax(values * 0.25, 0) @ values
    torch.testing.assert_close(result[:, :, 0], expected.bfloat16().expand(rows, 2))
    assert torch.equal(indices, original)
    if fused:
        assert torch.equal(prepared[0], original[:, None, :])
        assert torch.equal(ops.indices, original[:, None, :])
    # A later DSA layer has different selections and static scales but the same counts.
    other = run(_layer(6, 0.25, 0.5), indices + (indices >= 0).int())
    torch.testing.assert_close(
        other[:, :, 0], (expected + 1).bfloat16().expand(rows, 2)
    )
    assert len(ops.plans) == 1
    assert len(prepared) == int(fused)
    # Same capture bucket, new batch. Mask stale indices in graph padding.
    ends[1] = width
    indices.fill_(-1)
    indices[:, 0] = 0
    result = run(_layer(2), indices)
    assert len(ops.plans) == 2
    assert ops.plans[-1][0].tolist() == [0, width, rows]
    assert ops.plans[-1][2].tolist() == [width, 0]
    assert torch.all(result[:width, :, 0] == 1)
    assert ops.plans[-1][1].flatten().tolist() == [1] * width + [0] * width
    assert addresses == [
        x.data_ptr() for x in (state.plan, state.cu_q, state.lengths, state.sinks)
    ]
    # Draft has a separate plan, even for identical geometry.
    state = HiF8SparseMLA(ops, "cpu", 2, 2, rows)
    run(_layer(0), indices)
    assert len(ops.plans) == 3


def test_variable_prefill_and_combined_storage(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_quantize=lambda x, scale, *_: (x * scale).to(torch.uint8),
            hifloat8="hif8",
        ),
    )
    ops = _ReferenceOps()
    state = HiF8SparseMLA(ops, "cpu", 2, 1, 4)
    layer = _layer(3)
    latent = torch.ones(2, 2, 1, 512, dtype=torch.bfloat16)
    latent[1] *= 2
    k, rope, _ = layer.scheme.quantize_cache(latent, latent[..., :0])
    cache = torch.cat([k, rope], dim=-1)
    assert cache.dtype == torch.uint8
    q = torch.zeros(4, 1, 512, dtype=torch.bfloat16)
    output = state.forward(
        layer,
        q,
        cache,
        torch.tensor([[0, -1], [1, 0], [0, -1], [1, 0]]),
        torch.tensor([[1], [0]], dtype=torch.int32),
        torch.tensor([2, 3]),
        torch.tensor([2, 1], dtype=torch.int32),
        4,
    )
    assert ops.plans[0][0].tolist() == [0, 2, 4]
    assert ops.plans[0][2].tolist() == [2, 1]
    assert ops.plans[0][1].flatten().tolist() == [1, 2, 1, 0]
    assert output[:3, 0, 0].tolist() == [2, 2, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
