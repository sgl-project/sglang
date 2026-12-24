# PD Codec (heterogeneous prefill/decode KV + state transfer)

The codec converts a prefill rank's native KV/state into a frozen wire
representation (PDW2 envelopes) and imports it on the decode side. It is
driven by the input PD contract YAML.

## Layers

| Layer | Module | Responsibility |
|---|---|---|
| Config | `config.py`, `contract.py` | Parse YAML: prefill/decode parallelism, per-component KV/state precision, transfer mode, operator selection. |
| Model adapters | `adapters/` | Per-model declaration of the handoff components and layer sets; byte sizes derive from the YAML precision. |
| Operators | `operators/` | Vendor conversion kernels (CUDA, Ascend, ...) behind a small SPI and registry. The framework selects operators by capability. |
| Send | `session.py`, `worker.py`, `service.py` | Plan per component/layer-group/TP shard, pack envelopes, drive the export worker and transport sink. |
| Receive | `receiver.py` | Validate envelopes (header/CRC/contract hash), import per envelope or per layer, track completion. |
| Wire/SPI | `pack.py`, `spi.py` | PDW2 64B header and backend/operator types. |

## YAML additions

```yaml
transfer:
  layers_per_group: 4
  mode: layerwise          # auto | after_prefill | chunk | layerwise

service:
  parallel: {dp: 1, tp: 2, ep: 1, cp: 2}  # cp>1: prefill CP (PCP) token-page shards

decode:                    # optional decode deployment description
  parallel: {dp: 2, tp: 1, ep: 1}
  page_size: 1536
  kv_cache_dtype: bf16
  components:              # per-component wire/decode precision
    c_KV:      {dtype: bf16}
    kda_state: {dtype: fp32}

conversion:
  vendor: cuda             # operator vendor family
  operator: xor_op         # optional global operator name
  components:
    c_KV:
      dtype: bf16
      operator: cuda_mla_kv_fp8e4m3_to_bf16  # optional per-component override
```

`transfer.mode: layerwise` forces one layer per envelope (`layers_per_group=1`)
so the decode receiver can import layers incrementally and out of order.

Prefill context parallelism (`service.parallel.cp > 1`) partitions a chunk's
token pages contiguously across CP ranks (matching the native
`filter_kv_indices_for_cp_rank` partition); each CP rank exports its shard
with absolute wire page numbering, while rolling state snapshots are emitted
by CP rank 0. Decode data-parallel replicas are selected per request through
`MooncakeSink.register_request_session` / `session_ids_by_request`.

## Registering vendor operators

Implement `ConversionOperator` (`operators/base.py`) and register either
directly or through the `sglang.pd_codec_operators` entry-point group:

```python
from sglang.srt.disaggregation.codec.operators import (
    ConversionOperator, OperatorCaps, register_operator,
)

class AscendMlaKV(ConversionOperator):
    def describe(self):
        return OperatorCaps(
            name="ascend_mla_kv_fp8_to_bf16",
            vendor="ascend",
            component=ComponentId.MLA_KV,
            directions=[Direction.EXPORT, Direction.IMPORT],
            devices=[ExecutionDevice.NPU],
            src=ScalarType.FP8_E4M3, dst=ScalarType.BF16,
            quant_src="blockwise_e4m3_128x128",
        )
    # plan_export / export_async / import_async / selfcheck ...
```

The framework selects the operator from YAML `conversion.vendor` /
`conversion.operator` / per-component `operator`, checks all required
capabilities up front, and fails closed if no unique operator matches.

## Send and receive

```python
# prefill (export)
session = load_session_from_contract(yaml_path, text_config)
session.plan_chunk(...); session.pack_chunk(...)  # or CodecService

# decode (import)
session = CodecImportSession.from_yaml(
    yaml_path, adapter, text_config, target, device=ExecutionDevice.CUDA
)
session.accept_envelope(raw_envelope)  # validates + imports + tracks layers
```
