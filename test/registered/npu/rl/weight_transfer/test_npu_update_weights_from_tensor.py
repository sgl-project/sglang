"""P0 NPU tests: tensor weight refit with TP=2 (per-rank NPU IPC).

One payload is sent per TP rank and compared (text + token logprobs) against a
server that loaded the same generated checkpoint at startup. Each model case
becomes its own test class, so new models only add a ``WeightUpdateModelCase``.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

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


class _CopyTrace(TorchDispatchMode):
    """Inspect the actual clone and NZ conversion sizes during loading."""

    def __init__(self):
        super().__init__()
        self.clones = []
        self.copies = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.clone.default:
            self.clones.append(args[0].nbytes)
        elif func is torch.ops.aten.copy_.default:
            self.copies.append((len(args[0]), torch.ops.npu.get_storage_size(args[0])))
        return func(*args, **(kwargs or {}))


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

    def _nz(self, expected):
        import torch_npu

        from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

        nz = NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
        dst = torch_npu.npu_format_cast(expected.npu(), nz.value)
        self.assertEqual(torch.ops.npu.get_npu_format(dst), nz)
        return dst

    def test_nz_copy_preserves_adjacent_weights(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        weight = torch.arange(256 * 512).reshape(256, 512).remainder(127).bfloat16()
        bucket = FlattenedTensorBucket(named_tensors=[("proj", weight.npu())])
        _, bucket_src = bucket.reconstruct_tensors()[0]
        flat = torch.cat((weight, weight + 128)).flatten().npu()
        first, second = flat.view(2, 256, 512).unbind()
        for kind, src, ref in (
            ("bucket", bucket_src, weight),
            ("full", weight.flatten().npu().view_as(weight).detach(), weight),
            ("first", first, weight),
            ("second", second, weight + 128),
        ):
            for half, shard in enumerate(("w1", "w3")):
                with self.subTest(source=kind, shard=shard):
                    expected = torch.full((2, 512, 512), -1, dtype=weight.dtype)
                    dst = self._nz(expected)
                    FusedMoE._load_w13(self.layer, dst[1], 0, shard, src)
                    expected[1].chunk(2)[half].copy_(ref)
                    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    def _check_stack(
        self, *, tp, rows, budget, blocks, pad=0, windowed=False, flat_src=False
    ):
        from sglang.srt.hardware_backend.npu import utils
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        # Leave a sentinel expert on each side to catch out-of-window writes.
        expected = torch.full(
            (5 if windowed else 3, 2 * (rows + pad), 512), -1, dtype=torch.bfloat16
        )
        dst = self._nz(expected)
        window = slice(1, 4) if windowed else slice(None)
        self.layer.use_presharded_weights = False
        self.layer.moe_tp_size, self.layer.moe_tp_rank = tp, tp - 1
        weight = torch.arange(3 * rows * tp * 512).remainder(127).bfloat16()
        for half, shard in enumerate(("w1", "w3")):
            with self.subTest(tp=tp, budget=budget, shard=shard):
                ref = (weight + half * 128).view(3, rows * tp, 512)
                if flat_src:
                    src = ref.flatten().npu().view_as(ref)
                else:
                    bucket = FlattenedTensorBucket(named_tensors=[("proj", ref.npu())])
                    _, src = bucket.reconstruct_tensors()[0]
                local = ref[:, -rows:]
                size = local[0].nbytes
                with (
                    patch.object(utils, "_NZ_CLONE_LIMIT_BYTES", budget * size),
                    _CopyTrace() as trace,
                ):
                    FusedMoE._load_w13(self.layer, dst[window], 1, shard, src)
                projection = expected[window].chunk(2, 1)[half]
                projection[:, :rows].copy_(local)
                projection[:, rows:].zero_()
                torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
                self.assertEqual(trace.clones, [n * size for n in blocks])
                self.assertEqual(trace.copies, [(n, n * 512 * 512) for n in blocks])

    def test_nz_stacked_experts(self):
        for tp in (1, 2):
            self._check_stack(tp=tp, rows=256, budget=2, blocks=[2, 1])

    def test_nz_logical_padding(self):
        # Each projection must zero its own tail and leave the other half intact.
        self._check_stack(
            tp=1, rows=240, pad=16, budget=2, blocks=[2, 1], windowed=True
        )

    def test_nz_padded_expert_window(self):
        # NZ pads the two 255-row projections to 512 physical rows.
        for budget, blocks in ((2, [2, 1]), (3, [3]), (4, [3])):
            self._check_stack(
                tp=1,
                rows=255,
                budget=budget,
                blocks=blocks,
                windowed=True,
                flat_src=True,
            )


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
        update_full_checkpoint_per_rank(self.lane_url, self.checkpoint, TP_SIZE)
        self._assert_reference("per-tensor baseline differs from startup")
        name = _pick_tensor(self.manifest, [".mlp.experts.0.gate_proj.weight"])
        original = load_checkpoint_tensor(self.tensor_index, name)

        def update(tensor, *, bucket):
            update_weights_from_tensor_per_rank(
                self.lane_url, [(name, tensor)], TP_SIZE, flattened_bucket=bucket
            )

        update(original, bucket=True)
        self._assert_reference("single-expert refit changed the output")
        update(torch.zeros_like(original), bucket=False)
        changed = logprob_signature(self.lane_url, weights.SIGNATURE_PROMPTS)
        self.assertNotEqual(
            _ids(changed), _ids(self.reference), f"zeroing {name} had no effect"
        )
        update(original, bucket=True)
        self._assert_reference("single-expert bucket failed to restore the output")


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
