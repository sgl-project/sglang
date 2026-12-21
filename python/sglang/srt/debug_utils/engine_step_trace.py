"""Record completed generation steps using only scheduler-side CPU data."""

import logging
import os

import msgspec

logger = logging.getLogger(__name__)


class StepTrace:
    def __init__(self, path):
        self.file = open(
            path, "xb", buffering=0, opener=lambda p, flags: os.open(p, flags, 0o600)
        )

    def close(self):
        self.file.close()

    def _write(self, record):
        if self.file.closed:
            return
        try:
            line = msgspec.json.encode(record) + b"\n"
            if self.file.write(line) != len(line):
                raise OSError("Incomplete trace write")
        except (OSError, TypeError):
            logger.exception("Stopping engine step tracing")
            self.close()

    def request(self, req):
        if req.input_ids is not None and req.mm_inputs is None:
            self._write(
                {
                    "rid": req.rid,
                    "input_ids": list(req.input_ids),
                    "sampling_params": msgspec.structs.asdict(req.sampling_params),
                    "return_logprob": req.return_logprob,
                }
            )

    @staticmethod
    def graph_size(batch, runner):
        if batch.forward_mode.is_decode():
            return runner.decode_cuda_graph_runner.bs
        graph = runner.prefill_cuda_graph_runner
        return graph._pad_to_bucket(graph.raw_num_tokens, graph.capture_num_tokens)

    def step(self, batch, graph_size):
        # Overlap may run an extra forward for a finished request. Only record
        # the token committed at this position, never the previous step's token.
        lengths = batch.seq_lens_cpu[: len(batch.reqs)].tolist()
        tokens = []
        for req, length in zip(batch.reqs, lengths):
            i = length - len(req.origin_input_ids)
            tokens.append(req.output_ids[i] if 0 <= i < len(req.output_ids) else None)
        record = {
            "step": batch.forward_iter,
            "mode": batch.forward_mode.name,
            "rids": [req.rid for req in batch.reqs],
            "seq_lens": lengths,
            "tokens": tokens,
            "graph_size": graph_size,
        }
        if batch.forward_mode.name == "EXTEND":
            record["prefix_lens"] = batch.prefix_lens
        self._write(record)
