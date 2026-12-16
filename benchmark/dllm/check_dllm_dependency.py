"""CPU-only probes for the local dLLM patch. These are not speed measurements.

From the patched checkout, use PYTHONPATH=python:test/registered/unit/dllm python benchmark/dllm/check_dllm_dependency.py
The model, native FlashInfer kernels, and physical KV allocator are replaced.
"""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch
from test_fdfo_overlap import TestFdfoOverlap
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.dllm.overlap import resolve_dllm_inputs
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterPrefill,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context


class WatchScalar(TorchDispatchMode):
    def __init__(self):
        self.ops = []
        super().__init__()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def inspect_plan():
    # Two live requests and one padded row. Stop before native wrapper planning.
    lens = torch.tensor([96, 160, 32], dtype=torch.int32)
    bs = len(lens)
    fb = NS(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=bs,
        req_pool_indices=torch.arange(bs),
        seq_lens=lens,
        seq_lens_cpu=lens.clone(),
        seq_lens_sum=int(lens.sum()),
        encoder_lens=None,
        spec_info=None,
        ragged_verify_layout=None,
        iteration_ids=None,
    )
    upd = FlashInferIndicesUpdaterPrefill.__new__(FlashInferIndicesUpdaterPrefill)
    upd.prefill_wrappers_ragged = [None]
    upd.kv_indptr = upd.qo_indptr = [None]
    upd.update = upd.update_single_wrapper
    backend = NS(
        dllm_graph_indices_updater_prefill=upd,
        dllm_config=NS(block_size=32),
        prefill_cuda_graph_metadata={bs: [None]},
        use_sliding_window_kv_pool=False,
    )
    for use_paged in [False, True]:
        backend.use_paged = use_paged
        upd.call_begin_forward = Mock()
        with WatchScalar() as w:
            FlashInferAttnBackend.init_forward_metadata_out_graph(backend, fb)
        kv_sum = upd.call_begin_forward.call_args.args[4]
        assert kv_sum == int(lens.sum()) - (0 if use_paged else bs * 32)
        print(
            f"FlashInfer dLLM graph metadata, use_paged={use_paged}: KV sum {kv_sum}, scalar reads {w.ops}"
        )


def replay(overlap, case):
    t = TestFdfoOverlap()
    t.setUp()
    torch.set_num_threads(1)
    t.use_joint(vectorized_decoding=True)
    # Simulate immediate release from the scheduler queue when generation ends.
    t.scheduler.request_retirer.release.side_effect = lambda req, **_: (
        req.owner_list._leave([req])
    )
    if case == "mixed":
        reqs = [t.req([1, 2, 3], limit=5), t.req([1], limit=3)]
    else:
        reqs = [t.req([1], limit=3)]
    labels = dict(zip(reqs, "AB"))
    launches = []
    seen = {r: 0 for r in reqs}
    pending = last = None
    with get_context().override_server_args(
        disable_overlap_schedule=not overlap, pp_size=1
    ):
        for tick in range(40):
            for r in t.manager.staged_reqs(last):
                t.scheduler.finish_dllm_forward(r)
                if not r.dllm_incomplete_ids:
                    r.prefix_len = r.extend_end
                r.init_next_round_input()
            ready = []

            def admit(r):
                ready.append(r)
                return AddReqResult.CONTINUE

            # No pressure from other arrivals, KV capacity or admission limits.
            t.scheduler.process_dllm_staging_reqs(
                NS(add_dllm_staging_req=admit), t.manager.get_decode_requests()
            )
            current = last = None
            if ready:
                launches.append("".join(labels[r] for r in ready))
                logits = []
                for r in ready:
                    r.extend_end = r.prefix_len + 4
                    score = torch.zeros(4, 16)
                    if case == "edit":
                        score[:, (7, 8, 9, 10, 10)[seen[r]]] = 20
                    else:
                        # Low confidence forces one transfer per step. A has one
                        # mutable position and B has three. After two steps use
                        # high confidence so A fills its second block in one step.
                        score[:, 7] = 1 if seen[r] < 2 else 20
                    logits.append(score)
                    seen[r] += 1
                batch = ScheduleBatch(
                    reqs=ready,
                    device="cpu",
                    dllm_config=t.config,
                    forward_mode=ForwardMode.DLLM_EXTEND,
                    prefill_input_ids_cpu=torch.tensor(
                        [x for r in ready for x in r.get_extend_ids()]
                    ),
                )
                batch.add_inflight_step()
                resolve_dllm_inputs(batch)
                fb = NS(
                    input_ids=batch.input_ids,
                    batch_size=len(ready),
                    dllm_prompt_mask=None,
                )
                t.worker.model_runner.forward.return_value = NS(
                    logits_output=LogitsProcessorOutput(
                        next_token_logits=None, full_logits=torch.cat(logits)
                    ),
                    can_run_graph=False,
                )
                result = TpModelWorker._forward_batch_generation_dllm(
                    t.worker, fb, batch
                )
                assert (result.dllm_blocks is not None) == overlap
                if overlap:
                    result.copy_done = Mock()
                    result.copy_to_cpu(False, False)
                last = batch.copy()
                current = (last, result)
            else:
                launches.append("-")
            if pending:
                t.consume(pending)
            if not overlap and current:
                t.scheduler.process_batch_result_dllm(*current)
                current[0].drop_inflight_step()
                current = None
            pending = current
            if not pending and all(r.finished() for r in reqs):
                break
        else:
            raise RuntimeError("stalled")
    t.doCleanups()
    output = [list(r.output_ids) for r in reqs]
    print(
        case,
        "overlap" if overlap else "baseline",
        "ticks:",
        " ".join(launches),
        "batch sizes:",
        [len(b) for b in launches if b != "-"],
        "forwards:",
        len(launches) - launches.count("-"),
        "rows:",
        sum(seen.values()),
        "output:",
        output,
    )
    return output, list(seen.values())


if __name__ == "__main__":
    inspect_plan()
    for case in ("mixed", "edit"):
        baseline = replay(False, case)
        trial = replay(True, case)
        assert baseline == trial
