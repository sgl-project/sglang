"""P0 NPU tests: tensor weight refit with TP=2 (per-rank NPU IPC).

One payload is sent per TP rank and compared (text + token logprobs) against a
server that loaded the same generated checkpoint at startup. Each model case
becomes its own test class, so new models only add a ``WeightUpdateModelCase``.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ascend import test_npu_rl_weights as weights
from sglang.test.ascend.test_npu_rl_utils import (
    assert_logprob_signature_equal,
    checkpoint_manifest,
    checkpoint_tensor_index,
    end_weight_update,
    load_checkpoint_tensor,
    logprob_signature,
    npu_rl_env,
    npu_server,
    update_full_checkpoint_per_rank,
    update_weights_from_tensor_per_rank,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=800, suite="extra-b-test-2-npu-a3")
register_npu_ci(est_time=800, suite="nightly-test-2-npu-a3", nightly=True)

TP_SIZE = 2
UPDATE_ROUNDS = 2
# TP collectives need their own socket range on shared hosts.
HCCL_PORT_RANGE = os.environ.setdefault(
    "HCCL_NPU_SOCKET_PORT_RANGE",
    f"{30000 + (os.getpid() * 7) % 20000}-{30000 + (os.getpid() * 7) % 20000 + 99}",
)
BASE_ARGS = (
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disable-overlap-schedule",
    "--disable-radix-cache",
    "--context-length",
    "4096",
    "--max-running-requests",
    "4",
    # Leave room for the trainer's full payload on the same NPU.
    "--mem-fraction-static",
    "0.35",
)


def _server_args(case, *, dummy):
    args = (*BASE_ARGS, "--tp-size", str(TP_SIZE), *case.extra_server_args)
    return args + (("--load-format", "dummy") if dummy else ())


def _pick_tensor(manifest, suffixes, *, exclude=()):
    for suffix in suffixes:
        for name, _, _ in manifest:
            if name.endswith(suffix) and name not in exclude:
                return name
    raise AssertionError(f"no tensor ending with {suffixes}")


def _ids(signature):
    return [item[0] for item in signature]


class TestNpuNzWeightCopy(CustomTestCase):
    def setUp(self):
        super().setUp()
        import torch_npu

        config = torch_npu.npu.config
        enabled = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
        self.addCleanup(setattr, config, "allow_internal_format", enabled)
        config.allow_internal_format = True

        self.layer = SimpleNamespace(
            moe_runner_config=SimpleNamespace(is_gated=True),
            quant_method=None,
            use_padded_loading=False,
            use_presharded_weights=True,
        )

    def test_nz_copy_preserves_adjacent_weights(self):
        import torch
        import torch_npu

        from sglang.srt.hardware_backend.npu.utils import NPUACLFormat
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        weight = torch.arange(256 * 512).reshape(256, 512).remainder(127).bfloat16()
        bucket = FlattenedTensorBucket(named_tensors=[("proj", weight.npu())])
        _, bucket_src = bucket.reconstruct_tensors()[0]
        # Same-dtype views keep a 1D storage descriptor, at both offsets.
        flat = torch.cat((weight.flatten(), weight.flatten() + 128)).npu()
        first, second = flat.view(2, 256, 512).unbind()
        nz = NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
        for source, src, reference in (
            ("bucket", bucket_src, weight),
            ("bf16_full", weight.flatten().npu().view_as(weight).detach(), weight),
            ("bf16_first", first, weight),
            ("bf16_second", second, weight + 128),
        ):
            for half, shard in enumerate(("w1", "w3")):
                with self.subTest(source=source, shard=shard):
                    expected = torch.full((2, 512, 512), -1, dtype=weight.dtype)
                    dst = torch_npu.npu_format_cast(expected.npu(), nz.value)
                    self.assertEqual(torch.ops.npu.get_npu_format(dst), nz)
                    FusedMoE._load_w13(self.layer, dst[1], 0, shard, src)
                    expected[1].chunk(2)[half].copy_(reference)
                    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    def test_nz_stacked_experts(self):
        import torch
        import torch_npu

        from sglang.srt.hardware_backend.npu import utils
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        # Force a two-expert chunk and a tail, with and without TP slicing.
        weight = (
            torch.arange(3 * 512 * 512).reshape(3, 512, 512).remainder(127).bfloat16()
        )
        bucket = FlattenedTensorBucket(named_tensors=[("proj", weight.npu())])
        _, src = bucket.reconstruct_tensors()[0]
        nz = utils.NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
        self.layer.use_presharded_weights = False
        for tp in (1, 2):
            with self.subTest(tp=tp):
                self.layer.moe_tp_size = tp
                self.layer.moe_tp_rank = tp - 1
                local = weight.chunk(tp, dim=1)[-1]
                expected = torch.cat((torch.full_like(local, -1), local), dim=1)
                dst = torch_npu.npu_format_cast(
                    torch.full_like(expected, -1).npu(), nz.value
                )
                self.assertEqual(torch.ops.npu.get_npu_format(dst), nz)
                with patch.object(utils, "_NZ_CLONE_LIMIT_BYTES", 2 * local[0].nbytes):
                    FusedMoE._load_w13(self.layer, dst, 1, "w3", src)
                torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


class _TensorSuite:
    CASE = None

    @classmethod
    def setUpClass(cls):
        case = cls.CASE
        cls.checkpoint = weights.ensure_checkpoint(case)
        cls.manifest = checkpoint_manifest(cls.checkpoint)
        cls.tensor_index = checkpoint_tensor_index(cls.checkpoint)
        cls.target = _pick_tensor(
            cls.manifest, [".self_attn.o_proj.weight", ".linear_attn.out_proj.weight"]
        )
        cls.subset = _pick_tensor(
            cls.manifest,
            [".self_attn.o_proj.weight", ".linear_attn.out_proj.weight"],
            exclude={cls.target},
        )
        cls.expert_tensors = [
            name
            for name, _, _ in cls.manifest
            if ".mlp.experts." in name and "down_proj" in name
        ]
        env = {**npu_rl_env(), "HCCL_NPU_SOCKET_PORT_RANGE": HCCL_PORT_RANGE}
        with npu_server(
            cls.checkpoint, extra_args=_server_args(case, dummy=False), env=env
        ) as base_url:
            cls.reference = logprob_signature(base_url, weights.SIGNATURE_PROMPTS)
        cls._lane = npu_server(
            cls.checkpoint, extra_args=_server_args(case, dummy=True), env=env
        )
        cls.lane_url = cls._lane.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._lane.__exit__(None, None, None)

    def tearDown(self):
        try:
            end_weight_update(self.lane_url)
        except Exception:
            pass

    def _assert_reference(self, message):
        assert_logprob_signature_equal(
            logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS),
            self.reference,
            message,
        )

    def test_01_per_tensor_refit(self):
        for round_idx in range(UPDATE_ROUNDS):
            update_full_checkpoint_per_rank(
                self.lane_url, self.checkpoint, TP_SIZE, flattened_bucket=False
            )
            self._assert_reference(
                f"per-tensor refit round {round_idx + 1} did not reproduce "
                "startup loading"
            )

    def test_02_flattened_bucket_matches_per_tensor_update(self):
        original = load_checkpoint_tensor(self.tensor_index, self.target)
        updated = original.new_full(original.shape, 0.0)

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.target, updated)], TP_SIZE, flattened_bucket=True
        )
        flattened = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertNotEqual(
            _ids(flattened),
            _ids(self.reference),
            "flattened_bucket update had no effect",
        )

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.target, original)], TP_SIZE
        )
        self._assert_reference("per-tensor restore did not restore the output")

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.target, updated)], TP_SIZE
        )
        per_tensor = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertEqual(
            _ids(flattened),
            _ids(per_tensor),
            "flattened_bucket and per-tensor updates produced different outputs",
        )

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.target, original)], TP_SIZE
        )
        self._assert_reference("second restore did not restore the output")

    def test_03_update_moe_experts(self):
        originals = [
            load_checkpoint_tensor(self.tensor_index, name)
            for name in self.expert_tensors
        ]
        update_weights_from_tensor_per_rank(
            self.lane_url,
            [
                (name, original.new_full(original.shape, 0.0))
                for name, original in zip(self.expert_tensors, originals)
            ],
            TP_SIZE,
        )
        changed = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertNotEqual(
            _ids(changed), _ids(self.reference), "routed-expert update had no effect"
        )

        update_weights_from_tensor_per_rank(
            self.lane_url,
            [
                (name, original)
                for name, original in zip(self.expert_tensors, originals)
            ],
            TP_SIZE,
        )
        self._assert_reference(
            "restoring the routed experts did not restore the output"
        )

    def test_04_update_subset_changes_output(self):
        original = load_checkpoint_tensor(self.tensor_index, self.subset)
        updated = original.new_full(original.shape, 0.0)

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.subset, updated)], TP_SIZE
        )
        changed = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertNotEqual(
            _ids(changed), _ids(self.reference), "subset update had no effect"
        )

        update_weights_from_tensor_per_rank(
            self.lane_url, [(self.subset, original)], TP_SIZE
        )
        self._assert_reference("restoring the subset did not restore the output")

    def test_05_single_expert_flattened_bucket(self):
        # Initialize the dummy server independently of test order.
        update_full_checkpoint_per_rank(
            self.lane_url, self.checkpoint, TP_SIZE, flattened_bucket=False
        )
        self._assert_reference("per-tensor baseline did not reproduce startup loading")

        name = _pick_tensor(self.manifest, [".mlp.experts.0.gate_proj.weight"])
        original = load_checkpoint_tensor(self.tensor_index, name)
        update_weights_from_tensor_per_rank(
            self.lane_url, [(name, original)], TP_SIZE, flattened_bucket=True
        )
        self._assert_reference("single-expert bucket refit changed the output")

        # A no-op refit alone would also pass if the bucket were silently skipped.
        update_weights_from_tensor_per_rank(
            self.lane_url,
            [(name, original.new_zeros(original.shape))],
            TP_SIZE,
            flattened_bucket=False,
        )
        changed = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertNotEqual(
            _ids(changed), _ids(self.reference), f"zeroing {name} had no effect"
        )
        update_weights_from_tensor_per_rank(
            self.lane_url, [(name, original)], TP_SIZE, flattened_bucket=True
        )
        self._assert_reference(
            "single-expert bucket restore did not restore the output"
        )


def _make_suite(case):
    name = "TestNpuUpdateWeightsFromTensor_" + case.id.replace("-", "_").replace(
        ".", "_"
    )
    suite = type(
        name, (_TensorSuite, CustomTestCase), {"CASE": case, "__module__": __name__}
    )
    return unittest.skipUnless(
        weights.case_available(case),
        f"model not found: {case.local_path or case.model}",
    )(suite)


for _case in weights.MODEL_CASES:
    _name = "TestNpuUpdateWeightsFromTensor_" + _case.id.replace("-", "_").replace(
        ".", "_"
    )
    globals()[_name] = _make_suite(_case)


if __name__ == "__main__":
    unittest.main()
