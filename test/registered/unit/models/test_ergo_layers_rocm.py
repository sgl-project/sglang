"""Ergo attention and decoder layers on ROCm against the naive reference.

Each layer runs on the Triton attention backend over a hybrid pool laid out as
Ergo's (global layers in the full pool, the others in a window sub-pool of
`local_attention_window - 1`): two requests longer than the window are
prefilled in chunks and then decoded token by token, and every step's outputs
are compared with `ergo_naive_reference` run on the whole sequences.

* attention of a sliding-window RoPE layer (0) and a global no-PE layer (3);
* whole decoder layers: 0 (local attention, dense ReLU2), 1 (local attention,
  MoE) and 3 (global attention, MoE);

on random weights (a small config) and, with SGLANG_ERGO_PARTIAL_CKPT, on the
checkpoint's layers 0-3.
"""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test import ergo_layer_harness as harness
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

# The kit enters a process-wide single-rank parallel override when imported;
# keep it out of this module's tests.
from sglang.test.kits.attention_unittest.attention_methods import (  # noqa: E402
    dense_attention as _kit,
)

_kit._parallel_override.__exit__(None, None, None)

_DECODE_STEPS = 6


_initialized = False


def _init_process():
    """Once per process: the published server args the unified pool reads,
    then the single-rank groups (a later context reset would drop them)."""
    global _initialized
    if _initialized:
        return
    from sglang.test.layer_ut_utils import init_single_process_dist
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    init_single_process_dist(master_port=29652)
    _initialized = True


def _report(tag, err):
    print(
        f"[ergo-layers] {tag}: max_abs={err.max_abs:.3e} max_rel={err.max_rel:.3e} "
        f"cos={err.cos:.6f}",
        flush=True,
    )


def _lengths(config):
    """Two requests past the window (one by more than a window), so the
    local layers drop keys in prefill chunks and in decode."""
    window = config["local_attention_window"]
    return {1: 2 * window + 37 + _DECODE_STEPS, 2: window + 9 + _DECODE_STEPS}


def _chunks(config):
    window = config["local_attention_window"]
    return (window // 2 + 3, window + 5, 4 * window)


class _ErgoLayerCase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        _init_process()

    def _rig(self, config):
        lengths = _lengths(config)
        rig = harness.HybridAttentionRig(config, max_context=max(lengths.values()) + 8)
        for row, length in lengths.items():
            rig.add_request(row, length)
        return rig, lengths

    def _inputs(self, config, lengths, seed, *, scale=1.0):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return {
            row: (torch.randn(n, config["hidden_size"], generator=gen) * scale).cuda()
            for row, n in lengths.items()
        }

    def _run_steps(
        self, config, rig, lengths, run_step, reference, tag, *, cos_min, rel_max,
        alt_reference=None, ref_ids=None,
    ):
        """`run_step(batch, rows, prefix_lens, input_lens)` returns the step's
        output rows; each step is compared with the same rows of `reference`
        ([L, ...] per request), prefill and decode reported apart."""
        worst = {}
        for rows, prefix_lens, input_lens, decode in harness.schedule(
            lengths, _chunks(config), _DECODE_STEPS
        ):
            batch = rig.batch(rows, prefix_lens, input_lens, decode=decode)
            with rig.forward():
                actual = run_step(batch, rows, prefix_lens, input_lens)
            expected = harness.gather_rows(reference, rows, prefix_lens, input_lens)
            err = harness.errors(actual, expected)
            kind = "decode" if decode else "prefill"
            if alt_reference is not None and err.cos <= cos_min:
                alt = harness.errors(
                    actual,
                    harness.gather_rows(alt_reference, rows, prefix_lens, input_lens),
                )
                _report(f"{tag} {kind} at {prefix_lens}, one key shorter window", alt)
            prev = worst.get(kind)
            if prev is None or err.max_rel > prev.max_rel or err.cos < prev.cos:
                worst[kind] = err
            msg = (
                f"{tag} {kind} step at {prefix_lens}: max_abs={err.max_abs:.3e} "
                f"max_rel={err.max_rel:.3e} cos={err.cos:.6f}"
            )
            if ref_ids is None:
                self.assertGreater(err.cos, cos_min, msg)
                self.assertLess(err.max_rel, rel_max, msg)
            else:
                # MoE: a row whose ffn input sits within rounding of another
                # top-k may route differently than the reference; elsewhere
                # every row must be close.
                self._check_routed_rows(
                    err, harness.gather_rows(ref_ids, rows, prefix_lens, input_lens),
                    msg, rel_max=rel_max,
                )
        for kind, err in worst.items():
            _report(f"{tag} worst {kind} step", err)

    def _check_routed_rows(self, err, ref_ids, msg, *, rel_max):
        """MoE layers: a row whose feed-forward input sits within rounding of
        another top-k may pick other experts than the reference; every row
        that picks the reference's experts must be close."""
        got_ids = self.captured_ids.pop()
        flipped = (got_ids != ref_ids).any(dim=-1)
        outliers = err.row_rel > rel_max
        self.stats["rows"] += outliers.numel()
        self.stats["flipped"] += int(flipped.sum())
        self.stats["outliers"] += int(outliers.sum())
        self.stats["outliers_not_flipped"] += int((outliers & ~flipped).sum())
        self.stats["median_row_rel"] = max(
            self.stats["median_row_rel"], err.median_row_rel
        )
        if (~flipped).any():
            self.stats["max_row_rel_same_route"] = max(
                self.stats["max_row_rel_same_route"],
                err.row_rel[~flipped].max().item(),
            )
        self.assertLess(err.median_row_rel, rel_max / 4, msg)
        self.assertFalse((outliers & ~flipped).any(), msg)

    # ------------------------------------------------------------------ #

    def check_attention(self, config, weights_of, tag, *, cos_min, rel_max):
        from sglang.srt.models.ergo import ErgoAttention

        rig, lengths = self._rig(config)
        nconfig = harness.naive_config(config)
        for layer_id in (0, 3):
            weights = weights_of(layer_id)
            with harness.ergo_context():
                attention = ErgoAttention(
                    harness.ergo_config(config),
                    layer_id=layer_id,
                    prefix=f"model.layers.{layer_id}.attention",
                )
                harness.load_into(attention, weights, prefix="attention.")
            state = harness.naive_layer_state(layer_id, weights)
            x = {
                row: h.bfloat16()
                for row, h in self._inputs(config, lengths, seed=10 + layer_id).items()
            }
            short = harness.naive_config(
                {**config, "local_attention_window": config["local_attention_window"] - 1}
            )
            with torch.no_grad():
                reference = {
                    row: harness.naive_attention(nconfig, state, layer_id, h)
                    for row, h in x.items()
                }
                alt_reference = {
                    row: harness.naive_attention(short, state, layer_id, h)
                    for row, h in x.items()
                }

            def run_step(batch, rows, prefix_lens, input_lens):
                with harness.ergo_context():
                    return attention(
                        harness.gather_rows(x, rows, prefix_lens, input_lens),
                        positions=batch.positions,
                        forward_batch=batch,
                    )

            kind = "local" if layer_id != 3 else "global"
            self._run_steps(
                config, rig, lengths, run_step, reference,
                f"{tag} attention layer {layer_id} ({kind})",
                cos_min=cos_min, rel_max=rel_max, alt_reference=alt_reference,
            )

    def check_blocks(self, config, weights_of, tag, *, cos_min, rel_max):
        from sglang.srt.models.ergo import ErgoBlock, ErgoRMSNorm

        rig, lengths = self._rig(config)
        nconfig = harness.naive_config(config)
        for layer_id in (0, 1, 3):
            weights = weights_of(layer_id)
            with harness.ergo_context():
                block = ErgoBlock(
                    harness.ergo_config(config),
                    layer_id=layer_id,
                    quant_config=harness.mxfp4_config(),
                    prefix=f"model.layers.{layer_id}",
                )
                harness.load_into(block, weights)
                next_norm = ErgoRMSNorm(config["hidden_size"], config["rms_norm_eps"])
            state = harness.naive_layer_state(layer_id, weights)
            # An fp32 residual stream of the scale the embedding gives.
            residual = self._inputs(config, lengths, seed=20 + layer_id)
            ref_ids = None
            with torch.no_grad():
                outs = {
                    row: harness.naive_block(
                        nconfig, state, layer_id, h, with_ffn_input=True
                    )
                    for row, h in residual.items()
                }
                reference = {row: out for row, (out, _) in outs.items()}
                if nconfig.is_moe_layer(layer_id):
                    ref_ids = {
                        row: harness.routing_ids(nconfig, state, layer_id, x)
                        for row, (_, x) in outs.items()
                    }
                    self.captured_ids = []
                    block.feed_forward.topk_router.register_forward_hook(
                        lambda _m, _i, out: self.captured_ids.append(
                            out.topk_ids.long().sort(dim=-1).values
                        )
                    )
            self.stats = dict(
                rows=0, flipped=0, outliers=0, outliers_not_flipped=0,
                median_row_rel=0.0, max_row_rel_same_route=0.0,
            )

            def run_step(batch, rows, prefix_lens, input_lens):
                stream = harness.gather_rows(residual, rows, prefix_lens, input_lens)
                with harness.ergo_context():
                    attention_input = block.attention_norm(stream).bfloat16()
                    new_stream, _ = block(
                        stream,
                        attention_input,
                        next_norm=next_norm,
                        positions=batch.positions,
                        forward_batch=batch,
                    )
                return new_stream

            kind = {0: "local+dense", 1: "local+MoE", 3: "global+MoE"}[layer_id]
            self._run_steps(
                config, rig, lengths, run_step, reference,
                f"{tag} block {layer_id} ({kind})",
                cos_min=cos_min, rel_max=rel_max, ref_ids=ref_ids,
            )
            if ref_ids is not None:
                s = self.stats
                print(
                    f"[ergo-layers] {tag} block {layer_id} ({kind}) rows: "
                    f"{s['flipped']}/{s['rows']} route to other experts than the "
                    f"reference; {s['outliers']} above row rel err {rel_max:g}, "
                    f"{s['outliers_not_flipped']} of them on the reference's experts; "
                    f"same-route rows: max row rel err {s['max_row_rel_same_route']:.3e}, "
                    f"worst median {s['median_row_rel']:.3e}",
                    flush=True,
                )
                self.assertLess(s["flipped"], 0.15 * s["rows"])


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestErgoLayersRandom(_ErgoLayerCase):
    def _weights(self, layer_id):
        return harness.random_layer_weights(harness.SMALL_CONFIG, layer_id, seed=layer_id)

    def test_attention(self):
        self.check_attention(
            harness.SMALL_CONFIG, self._weights, "random", cos_min=0.9995, rel_max=3e-2
        )

    def test_decoder_layers(self):
        self.check_blocks(
            harness.SMALL_CONFIG, self._weights, "random", cos_min=0.9995, rel_max=3e-2
        )


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestErgoLayersCheckpoint(_ErgoLayerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ckpt = harness.partial_checkpoint()
        # The real model's window; the RoPE tables sized for the test's context.
        cls.config = {**cls.ckpt.config, "max_position_embeddings": 4096}

    def _weights(self, layer_id):
        return self.ckpt.layer_weights(layer_id)

    def _inputs(self, config, lengths, seed, *, scale=1.0):
        """The embeddings of random token ids: the residual stream layer 0
        reads, and of the checkpoint's own scale."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return {
            row: self.ckpt.embedding_rows(
                torch.randint(3, config["vocab_size"], (n,), generator=gen)
            ).cuda()
            * scale
            for row, n in lengths.items()
        }

    def test_attention(self):
        self.check_attention(
            self.config, self._weights, "checkpoint", cos_min=0.999, rel_max=5e-2
        )

    def test_decoder_layers(self):
        self.check_blocks(
            self.config, self._weights, "checkpoint", cos_min=0.999, rel_max=5e-2
        )


if __name__ == "__main__":
    unittest.main()
