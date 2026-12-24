# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

from types import SimpleNamespace

import torch

from sglang.srt.speculative.dspine_components import (
    DSpineCodeBridge,
    score_dspine_transitions,
)


def capture_device_graph(device, fn):
    """Warm up ``fn`` (Triton compilation, BLAS), then capture it in a CUDA or XPU graph."""
    for _ in range(3):
        fn()
    device_module = torch.get_device_module(device)
    device_module.synchronize()
    graph = torch.cuda.CUDAGraph() if device == "cuda" else torch.xpu.XPUGraph()
    with device_module.graph(graph):
        output = fn()
    return graph, output


def check_refinement_with_nearly_cancelled_residual(test_case, device):
    for hidden_size, rank in ((8, 1), (130, 3), (512, 128)):
        with test_case.subTest(device=device, hidden_size=hidden_size, rank=rank):
            candidates = torch.tensor([0, 1], device=device).expand(2, 3, 2)
            # Keep a stride between steps, as in the production anchor crop.
            raw = torch.full((2, 4, hidden_size), 10.0, device=device)[:, 1:]
            rms = torch.full((2, 4), 10.0, device=device)[:, 1:]
            write = torch.zeros(hidden_size, rank, device=device)
            write[:, 0] = -0.9999
            prev = torch.zeros(rank, 1, device=device)
            prev[0, 0] = 2.0
            head = torch.stack(
                (
                    torch.ones(hidden_size, device=device),
                    -torch.ones(hidden_size, device=device),
                )
            )
            kwargs = dict(
                # The anchor and token 0 need repair; token 1 has no update.
                codebook=torch.tensor([[1.0], [0.0]], device=device),
                pred_gate=torch.zeros(rank, 1, device=device),
                prev=prev,
                gate_bias=torch.zeros(rank, device=device),
                write=write,
                norm=torch.ones(hidden_size, device=device),
                lm_head_weight=head,
                norm_eps=1e-6,
            )
            query = torch.zeros(2, 3, rank, device=device)
            anchors = torch.zeros(2, dtype=torch.long, device=device)

            def score():
                return score_dspine_transitions(
                    candidates, raw, rms, query, anchors, **kwargs
                )

            def reference():
                sender_ids = torch.cat(
                    (anchors[:, None, None].expand(-1, 1, 2), candidates[:, :-1]),
                    dim=1,
                )
                delta = kwargs["codebook"][sender_ids] * write[:, 0]
                refined = raw[:, :, None, :] + rms[:, :, None, None] * delta
                normalized = refined * torch.rsqrt(
                    refined.square().mean(-1, keepdim=True) + 1e-6
                )
                return normalized @ head.T

            torch.testing.assert_close(score(), reference(), atol=2e-5, rtol=2e-5)
            if device != "cpu":
                graph, captured = capture_device_graph(device, score)
                # Change the same buffers to a well-conditioned state and
                # replay both directions to exercise the device-side branch.
                for value in (1.0, 10.0):
                    raw.fill_(value)
                    graph.replay()
                    torch.testing.assert_close(
                        captured, reference(), atol=2e-5, rtol=2e-5
                    )


def check_fused_bridge_against_eager(test_case, device):
    torch.manual_seed(42)
    config = SimpleNamespace(
        hidden_size=512,
        vocab_size=64,
        num_hidden_layers=2,
        block_size=4,
        dflash_config={
            "selected_prefix_terminal": False,
            "draft_block_causal": True,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {
                "code_size": 128,
                "rank": 128,
                "eps": 1e-6,
            },
        },
    )
    bridge = DSpineCodeBridge(config, params_dtype=torch.bfloat16).to(device)
    for name, tensor in (
        dict(bridge.named_parameters()) | dict(bridge.named_buffers())
    ).items():
        value = (
            torch.ones_like(tensor)
            if name.endswith("version")
            else torch.randn_like(tensor) * 0.05
        )
        if name == "out.weight":
            value.zero_()
        bridge.load_weight(name, value)
    bridge.prepare()
    hidden = torch.randn(8, 512, dtype=torch.bfloat16, device=device)
    residual = torch.randn_like(hidden)
    ids = torch.randint(0, 64, (8,), device=device)
    norm = SimpleNamespace(
        variance_epsilon=1e-6,
        weight=torch.ones(512, dtype=torch.bfloat16, device=device),
    )
    for layer in (0, 1):
        with test_case.subTest(layer=layer):
            actual = bridge(hidden, residual, ids, layer, norm)
            reference = bridge._forward_eager(hidden, residual, ids, layer, norm)
            for a, b in zip(actual, reference):
                torch.testing.assert_close(a.float(), b.float(), atol=0.025, rtol=0.025)

    # Compare R-space scoring to vLLM's explicit FP32 refined states.
    candidates = torch.randint(0, 64, (2, 3, 4), device=device)
    head = torch.randn(64, 512, dtype=torch.bfloat16, device=device) * 0.05
    sender_weight = torch.cat(
        (bridge.predecessor_gate.weight, bridge.prev.weight)
    ).float()
    kwargs = dict(
        codebook=bridge.codebook,
        pred_gate=bridge.predecessor_gate.weight.float(),
        prev=bridge.prev.weight.float(),
        gate_bias=bridge.gate.bias.float(),
        write=bridge.feature_write_weights[-1].float(),
        norm=norm.weight.float(),
        lm_head_weight=head,
        norm_eps=norm.variance_epsilon,
        sender_weight=sender_weight,
        normed_write=norm.weight.float()[:, None]
        * bridge.feature_write_weights[-1].float(),
    )

    def scores():
        _, _, raw, rms, packed = bridge(hidden, residual, ids, 1, norm)
        return score_dspine_transitions(
            candidates,
            raw.view(2, 4, 512)[:, 1:],
            rms.view(2, 4)[:, 1:],
            packed[:, :128].view(2, 4, 128)[:, 1:],
            ids.view(2, 4)[:, 0],
            **kwargs,
        )

    _, _, raw, rms, packed = bridge(hidden, residual, ids, 1, norm)
    senders = torch.cat(
        (ids.view(2, 4)[:, :1, None].expand(2, 1, 4), candidates[:, :-1]), dim=1
    )
    features = bridge.codebook[senders].float() * (128**0.5)
    query = packed[:, :128].view(2, 4, 128)[:, 1:].float()
    message = torch.sigmoid(
        query[:, :, None] + features @ kwargs["pred_gate"].T + kwargs["gate_bias"]
    ) * (features @ kwargs["prev"].T)
    refined = raw.view(2, 4, 512)[:, 1:, None].float() + (
        rms.view(2, 4)[:, 1:, None, None] * (message @ kwargs["write"].T)
    )
    normalized = (
        refined
        * torch.rsqrt(refined.square().mean(-1, keepdim=True) + norm.variance_epsilon)
        * norm.weight.float()
    )
    reference = torch.einsum("bsjh,bsch->bsjc", normalized, head[candidates].float())
    torch.testing.assert_close(scores(), reference, atol=5e-3, rtol=5e-3)
    score_graph, captured_scores = capture_device_graph(device, scores)
    hidden.add_(0.125)
    score_graph.replay()
    torch.testing.assert_close(captured_scores, scores(), atol=5e-3, rtol=5e-3)

    graph, captured = capture_device_graph(
        device, lambda: bridge(hidden, residual, ids, 1, norm)
    )
    for _ in range(2):
        hidden.add_(0.125)
        graph.replay()
        reference = bridge._forward_eager(hidden, residual, ids, 1, norm)
        for a, b in zip(captured, reference):
            torch.testing.assert_close(a.float(), b.float(), atol=0.025, rtol=0.025)
