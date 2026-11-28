"""GDN speculative target-verify extension and variable verify width - CPU only.

* ``create_linear_attn_verify_extension(state)`` lets a speculative algorithm
  replace the GDN target-verify conv1d and recurrence of tree verifies
  (``LinearAttnVerifyExtension``); it sees the state layout and each forward's
  tree layout as small typed values. Builtins return None and keep the kernels.
* ``target_verify_takes_projection_views`` says whether a verify takes views
  of the layer's input projection: the extension answers for the tree verifies
  it handles (builtins take split copies), so the layer and the backend skip
  their split kernels.
* The linear-attention CUDA-graph metadata follows the forward's verify width,
  so graphs narrower than the captured width (a runner may capture several
  verify widths) get query starts and tree links of their own width.

Backends are built with ``__new__`` and only the attributes each method reads.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid_mod
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear import gdn_backend as gdn_mod
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.verify_extension import (
    LinearAttnStateLayout,
    LinearAttnVerifyExtension,
    LinearAttnVerifyLayout,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _Recorder(LinearAttnVerifyExtension):
    def __init__(self, handle=True, strided=False):
        self.handle = handle
        self.strided = strided
        self.calls = []
        self.attn_out = torch.full((1, 4, 1, 8), 7.0)

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self.calls.append(("init_cuda_graph_state", max_bs, max_num_tokens))

    def begin_forward(self, layout, *, in_graph):
        self.calls.append(("begin_forward", layout, in_graph))

    def reads_strided_inputs(self):
        return self.strided

    def conv_update(self, layer, mixed_qkv, **kwargs):
        self.calls.append(("conv_update", tuple(mixed_qkv.shape), sorted(kwargs)))
        return mixed_qkv if self.handle else None

    def recurrent_update(self, layer, **kwargs):
        self.calls.append(("recurrent_update", kwargs))
        return self.attn_out if self.handle else None


def _runtime(extra_buffer=False, pp_size=1):
    """The runtime-context reads of _create_verify_extension."""
    return (
        mock.patch.object(
            gdn_mod,
            "get_exec",
            return_value=SimpleNamespace(
                mamba=SimpleNamespace(enable_mamba_extra_buffer=extra_buffer)
            ),
        ),
        mock.patch.object(
            gdn_mod, "get_parallel", return_value=SimpleNamespace(pp_size=pp_size)
        ),
    )


class TestDefaults(CustomTestCase):
    def test_builtin_and_plugin_return_no_extension(self):
        self.assertIsNone(
            SpeculativeAlgorithm.EAGLE.create_linear_attn_verify_extension(None)
        )
        plugin = CustomSpecAlgo(name="PLUGIN", factory=lambda server_args: None)
        self.assertIsNone(plugin.create_linear_attn_verify_extension(None))

    def test_base_extension_handles_nothing(self):
        extension = LinearAttnVerifyExtension()
        self.assertFalse(extension.reads_strided_inputs())
        self.assertIsNone(
            extension.conv_update(
                None,
                None,
                conv_states=None,
                cache_indices=None,
                intermediate_conv_window=None,
                intermediate_state_indices=None,
            )
        )

    def _ask(self, mamba_cache, **runtime):
        asked = []
        extension = _Recorder()

        def create(state):
            asked.append(state)
            return extension

        backend = GDNAttnBackend.__new__(GDNAttnBackend)
        backend.state_pool = SimpleNamespace(mamba_cache=mamba_cache)
        backend.conv_states_shape = (8, 3)
        backend.device = "cpu"
        model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(create_linear_attn_verify_extension=create)
        )
        get_exec, get_parallel = _runtime(**runtime)
        with get_exec, get_parallel:
            created = backend._create_verify_extension(model_runner)
        return created, extension, asked

    def _speculative_state(self):
        return MambaPool.SpeculativeState(
            conv=[torch.zeros(4, 8, 3, dtype=torch.bfloat16)],
            temporal=torch.zeros(2, 4, 6, 8, 8),
            intermediate_ssm=torch.zeros(2, 5, 4, 6, 8, 8),
            intermediate_conv_window=[torch.zeros(1)],
        )

    def test_backend_asks_the_algorithm(self):
        created, extension, asked = self._ask(self._speculative_state())
        self.assertIs(created, extension)
        self.assertEqual(
            asked,
            [
                LinearAttnStateLayout(
                    conv_state_len=3,
                    conv_dtype=torch.bfloat16,
                    ssm_dtype=torch.float32,
                    num_v_heads=6,
                    has_state_snapshots=True,
                    device=torch.device("cpu"),
                    snapshot_shape=(2, 5, 4, 6, 8, 8),
                    can_commit_state=True,
                )
            ],
        )

    def test_extension_commits_only_where_nothing_else_reads_the_snapshots(self):
        """Prefix-cache state tracking and a PP stage's delayed commit read
        the per-step snapshots themselves."""
        for runtime in (dict(extra_buffer=True), dict(pp_size=2)):
            with self.subTest(runtime=runtime):
                _, _, asked = self._ask(self._speculative_state(), **runtime)
                self.assertFalse(asked[0].can_commit_state)

    def test_pool_without_speculative_state_gets_no_extension(self):
        # A server without speculation holds a plain State (no snapshots).
        created, _, asked = self._ask(
            MambaPool.State(
                conv=[torch.zeros(4, 8, 3, dtype=torch.bfloat16)],
                temporal=torch.zeros(2, 4, 6, 8, 8),
            )
        )
        self.assertIsNone(created)
        self.assertEqual(asked, [])


class TestLifecycle(CustomTestCase):
    def setUp(self):
        self.backend = GDNAttnBackend.__new__(GDNAttnBackend)
        self.extension = _Recorder()
        self.backend.verify_extension = self.extension

    def test_cuda_graph_state(self):
        with mock.patch.object(MambaAttnBackendBase, "init_cuda_graph_state") as base:
            self.backend.init_cuda_graph_state(4, 32)
        base.assert_called_once_with(4, 32)
        self.assertEqual(self.extension.calls, [("init_cuda_graph_state", 4, 32)])

    def _tree_verify(self, state_pool, in_graph=True):
        links = torch.zeros(1, 4, dtype=torch.int32)
        self.backend.forward_metadata = SimpleNamespace(
            retrieve_next_token=links,
            retrieve_next_sibling=links + 1,
            retrieve_parent_token=links + 2,
            mamba_cache_indices=torch.zeros(1, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        )
        self.backend.state_pool = state_pool
        self.backend._begin_verify_extension(
            SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(draft_token_num=2),
            ),
            in_graph=in_graph,
        )

    def _snapshot_pool(self, **flags):
        return SimpleNamespace(
            mamba_cache=SimpleNamespace(
                intermediate_ssm=flags.pop("intermediate_ssm", 1)
            ),
            replayssm_spec_fold=flags.pop("replayssm_spec_fold", False),
            replayssm_cache_base=flags.pop("replayssm_cache_base", None),
        )

    def test_tree_verify_gets_its_layout(self):
        self._tree_verify(self._snapshot_pool())
        ((name, layout, in_graph),) = self.extension.calls
        metadata = self.backend.forward_metadata
        self.assertEqual((name, in_graph), ("begin_forward", True))
        self.assertIsInstance(layout, LinearAttnVerifyLayout)
        self.assertIs(layout.next_token, metadata.retrieve_next_token)
        self.assertIs(layout.next_sibling, metadata.retrieve_next_sibling)
        self.assertIs(layout.parent_token, metadata.retrieve_parent_token)
        self.assertIs(layout.cache_indices, metadata.mamba_cache_indices)
        self.assertIs(layout.query_start_loc, metadata.query_start_loc)
        # The forward's own verify width, not the width of the link buffers.
        self.assertEqual(layout.width, 2)
        self.assertIs(self.backend._verify_extension_layout, layout)

    def test_tree_verify_off_the_snapshot_path_raises(self):
        for state_pool in (
            self._snapshot_pool(intermediate_ssm=None),
            self._snapshot_pool(replayssm_spec_fold=True),
            self._snapshot_pool(replayssm_cache_base=object()),
        ):
            with self.assertRaises(RuntimeError):
                self._tree_verify(state_pool)

    def test_other_forwards_get_no_layout(self):
        """A decode, an extend and a verify without tree links (a chain) keep
        the backend's kernels: the extension hears of the forward only."""
        chain = SimpleNamespace(retrieve_parent_token=None)
        tree = SimpleNamespace(retrieve_parent_token=torch.zeros(1, 4))
        for mode, metadata in (
            (ForwardMode.DECODE, tree),
            (ForwardMode.EXTEND, tree),
            (ForwardMode.TARGET_VERIFY, chain),
        ):
            with self.subTest(mode=mode):
                self.extension.calls.clear()
                self.backend.forward_metadata = metadata
                self.backend._verify_extension_layout = object()
                self.backend._begin_verify_extension(
                    SimpleNamespace(forward_mode=mode), in_graph=False
                )
                self.assertEqual(self.extension.calls, [("begin_forward", None, False)])
                self.assertIsNone(self.backend._verify_extension_layout)

    def test_in_graph_metadata_reaches_the_extension(self):
        self.backend.forward_metadata = SimpleNamespace(retrieve_parent_token=None)
        with mock.patch.object(
            MambaAttnBackendBase, "init_forward_metadata_in_graph"
        ) as base:
            fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            self.backend.init_forward_metadata_in_graph(fb)
        base.assert_called_once_with(fb)
        self.assertEqual(self.extension.calls, [("begin_forward", None, True)])

    def test_backend_without_an_extension_skips_the_hooks(self):
        backend = GDNAttnBackend.__new__(GDNAttnBackend)
        self.assertIsNone(backend.verify_extension)
        with (
            mock.patch.object(MambaAttnBackendBase, "init_cuda_graph_state"),
            mock.patch.object(MambaAttnBackendBase, "init_forward_metadata_in_graph"),
        ):
            backend.init_cuda_graph_state(4, 32)
            backend.init_forward_metadata_in_graph(
                SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
            )
        self.assertFalse(
            backend.target_verify_takes_projection_views(
                SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
            )
        )


def _verify_backend(extension, bs=1, width=4, tree=True):
    backend = GDNAttnBackend.__new__(GDNAttnBackend)
    backend.verify_extension = extension
    # What begin_forward recorded for this forward (a tree verify or not).
    backend._verify_extension_layout = object() if tree else None
    backend._use_strided_target_verify_qkv = False
    backend.mis_metadata = None
    backend.prefill_graph_metadata = None
    backend.requires_contiguous_prefill_state = False
    backend.forward_metadata = SimpleNamespace(
        query_start_loc=torch.arange(bs + 1, dtype=torch.int32) * width,
        mamba_cache_indices=torch.zeros(bs, dtype=torch.int32),
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
    )
    layer_cache = MambaPool.SpeculativeState(
        conv=[torch.zeros(2, 16, 3)],
        temporal=torch.zeros(2, 1, 4, 8),
        intermediate_ssm=torch.zeros(2, width, 1, 4, 8),
        intermediate_conv_window=[torch.zeros(2, width, 16, 3)],
    )
    backend.state_layer_cache = lambda layer_id: layer_cache
    backend.state_pool = SimpleNamespace(
        replayssm_spec_fold=False, replayssm_cache_base=None, replayssm_is_kda=False
    )
    backend.req_to_token_pool = SimpleNamespace(size=4)
    backend.verify_intermediate_state_indices = torch.arange(4, dtype=torch.int32)
    backend.kernel_dispatcher = mock.MagicMock()
    backend.kernel_dispatcher.verify_conv_update.side_effect = lambda x, *a, **k: x
    layer = SimpleNamespace(
        layer_id=0,
        q_dim=4,
        k_dim=4,
        v_dim=8,
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=1,
        head_q_dim=4,
        head_k_dim=4,
        head_v_dim=8,
        conv_weights=None,
        bias=None,
        activation="silu",
        A_log=None,
        dt_bias=None,
    )
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(draft_token_num=width),
        req_pool_indices=torch.zeros(bs, dtype=torch.int64),
    )
    mixed_qkv = torch.randn(bs * width, 16)
    return backend, layer, forward_batch, mixed_qkv, layer_cache


def _forward(backend, layer, fb, mixed_qkv):
    return backend.forward_extend(
        layer, fb, mixed_qkv, a=torch.zeros(4, 1), b=torch.zeros(4, 1)
    )


class TestTargetVerifyExtension(CustomTestCase):
    def setUp(self):
        # The inputs are CPU tensors: split q/k/v with torch on every host, as
        # on a CPU-only one, instead of the Triton kernel GPU hosts pick.
        for name in ("is_cuda", "is_hip", "is_xpu"):
            patcher = mock.patch.object(gdn_mod, name, return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(gdn_mod, "_is_hip", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_extension_replaces_conv_and_recurrence(self):
        extension = _Recorder(handle=True)
        backend, layer, fb, mixed_qkv, layer_cache = _verify_backend(extension)
        out = _forward(backend, layer, fb, mixed_qkv)
        backend.kernel_dispatcher.verify_conv_update.assert_not_called()
        backend.kernel_dispatcher.target_verify.assert_not_called()
        self.assertIs(out, extension.attn_out)
        names = [call[0] for call in extension.calls]
        self.assertEqual(names, ["conv_update", "recurrent_update"])
        # Conv input is (batch, dim, width).
        self.assertEqual(extension.calls[0][1], (1, 16, 4))
        self.assertEqual(
            extension.calls[0][2],
            [
                "cache_indices",
                "conv_states",
                "intermediate_conv_window",
                "intermediate_state_indices",
            ],
        )
        recurrent = extension.calls[1][1]
        self.assertEqual(
            sorted(recurrent),
            [
                "a",
                "b",
                "cache_indices",
                "intermediate_state_indices",
                "intermediate_states",
                "key",
                "query",
                "query_start_loc",
                "ssm_states",
                "value",
            ],
        )
        # The backend's per-step snapshot pool and state pool, as its own
        # kernel would get them.
        self.assertIs(recurrent["intermediate_states"], layer_cache.intermediate_ssm)
        self.assertIs(recurrent["ssm_states"], layer_cache.temporal)
        self.assertEqual(tuple(recurrent["query"].shape), (1, 4, 1, 4))
        self.assertEqual(tuple(recurrent["value"].shape), (1, 4, 1, 8))

    def test_declining_extension_keeps_the_backend_kernels(self):
        extension = _Recorder(handle=False)
        backend, layer, fb, mixed_qkv, _ = _verify_backend(extension)
        sentinel = torch.zeros(1)
        backend.kernel_dispatcher.target_verify.return_value = sentinel
        out = _forward(backend, layer, fb, mixed_qkv)
        backend.kernel_dispatcher.verify_conv_update.assert_called_once()
        backend.kernel_dispatcher.target_verify.assert_called_once()
        self.assertIs(out, sentinel)
        # It was asked first, for both updates.
        self.assertEqual(
            [call[0] for call in extension.calls], ["conv_update", "recurrent_update"]
        )

    def test_forward_without_a_tree_layout_skips_the_extension(self):
        extension = _Recorder(handle=True)
        backend, layer, fb, mixed_qkv, _ = _verify_backend(extension, tree=False)
        backend.kernel_dispatcher.target_verify.return_value = torch.zeros(1)
        _forward(backend, layer, fb, mixed_qkv)
        self.assertEqual(extension.calls, [])
        backend.kernel_dispatcher.verify_conv_update.assert_called_once()
        backend.kernel_dispatcher.target_verify.assert_called_once()


class TestStridedInputs(CustomTestCase):
    def test_predicate_follows_the_extension_of_a_tree_verify(self):
        verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        for strided, tree, fb, expected in (
            (True, True, verify, True),
            (False, True, verify, False),
            (True, False, verify, False),
            (True, True, decode, False),
        ):
            with self.subTest(strided=strided, tree=tree, mode=fb.forward_mode):
                backend, *_ = _verify_backend(_Recorder(strided=strided), tree=tree)
                self.assertIs(
                    backend.target_verify_takes_projection_views(fb), expected
                )

    def test_strided_extension_gets_views_instead_of_the_split_kernel(self):
        for strided in (True, False):
            with self.subTest(strided=strided):
                extension = _Recorder(strided=strided)
                backend, layer, fb, mixed_qkv, _ = _verify_backend(extension)
                # The backend's own routing never applies to a forward it hands out.
                backend._use_strided_target_verify_qkv = not strided
                split = mock.MagicMock(
                    return_value=(
                        torch.zeros(1, 4, 1, 4),
                        torch.zeros(1, 4, 1, 4),
                        torch.zeros(1, 4, 1, 8),
                    )
                )
                with (
                    mock.patch.object(gdn_mod, "is_cuda", return_value=True),
                    mock.patch.object(gdn_mod, "_is_hip", False),
                    mock.patch.object(gdn_mod, "fused_qkv_split_gdn_prefill", split),
                ):
                    _forward(backend, layer, fb, mixed_qkv)
                self.assertEqual(split.called, not strided)


def _hybrid_backend(max_bs=2, captured_width=4, topk=4):
    backend = MambaAttnBackendBase.__new__(MambaAttnBackendBase)
    backend.device = "cpu"
    backend.pad_slot_id = -1
    backend.topk = topk
    backend.state_indices_list = []
    backend.query_start_loc_list = []
    backend.retrieve_next_token_list = []
    backend.retrieve_next_sibling_list = []
    backend.retrieve_parent_token_list = []
    backend.state_pool = SimpleNamespace(
        enable_linear_replayssm=False, replayssm_request_ring=False
    )
    backend.req_to_token_pool = SimpleNamespace(
        get_mamba_indices=lambda idx: idx.to(torch.int32)
    )
    backend._translate_mamba_indices = lambda indices: indices
    backend._fused_state_indices_ok = False
    backend.init_cuda_graph_state(max_bs, max_bs * captured_width)
    return backend


def _tree_input(bs, width):
    return SimpleNamespace(
        draft_token_num=width,
        ragged_verify_layout=None,
        retrieve_next_token=torch.arange(bs * width, dtype=torch.int32).view(bs, width)
        + 1,
        retrieve_next_sibling=torch.arange(bs * width, dtype=torch.int32).view(
            bs, width
        )
        + 100,
    )


class TestVariableVerifyWidth(CustomTestCase):
    def _replay(self, backend, bs, spec_info, num_padding=0):
        with mock.patch.object(
            hybrid_mod, "_validate_mamba_replay_state_indices", False
        ):
            return backend._replay_metadata(
                bs,
                torch.zeros(bs, dtype=torch.int64),
                ForwardMode.TARGET_VERIFY,
                spec_info,
                seq_lens_cpu=None,
                num_padding=num_padding,
            )

    def test_narrow_replay_strides_query_starts_and_links_by_its_width(self):
        backend = _hybrid_backend()
        spec_info = _tree_input(bs=2, width=2)
        metadata = self._replay(backend, 2, spec_info)
        self.assertEqual(metadata.query_start_loc.tolist(), [0, 2, 4])
        links = backend.retrieve_next_token_list[1]
        self.assertIs(metadata.retrieve_next_token, links)
        self.assertEqual(links[:, :2].tolist(), spec_info.retrieve_next_token.tolist())
        self.assertEqual(links[:, 2:].tolist(), [[0, 0], [0, 0]])
        siblings = backend.retrieve_next_sibling_list[1]
        self.assertEqual(
            siblings[:, :2].tolist(), spec_info.retrieve_next_sibling.tolist()
        )

    def test_captured_width_replay_is_unchanged(self):
        backend = _hybrid_backend()
        spec_info = _tree_input(bs=2, width=4)
        metadata = self._replay(backend, 2, spec_info)
        self.assertEqual(metadata.query_start_loc.tolist(), [0, 4, 8])
        self.assertEqual(
            backend.retrieve_next_token_list[1].tolist(),
            spec_info.retrieve_next_token.tolist(),
        )

    def test_narrow_replay_pads_rows_at_its_width(self):
        backend = _hybrid_backend()
        spec_info = _tree_input(bs=1, width=2)
        metadata = self._replay(backend, 2, spec_info, num_padding=1)
        # One real request of two tokens, then an empty padded row.
        self.assertEqual(metadata.query_start_loc.tolist(), [0, 2, 2])
        self.assertEqual(
            backend.retrieve_next_token_list[1][:1, :2].tolist(),
            spec_info.retrieve_next_token.tolist(),
        )

    def test_narrow_verify_gets_its_own_query_starts(self):
        backend = _hybrid_backend()
        narrow = backend._verify_query_start_loc(_tree_input(bs=2, width=2))
        self.assertEqual(narrow.tolist(), [0, 2, 4])
        # Built once per width.
        self.assertIs(
            backend._verify_query_start_loc(_tree_input(bs=1, width=2)), narrow
        )

    def test_captured_width_is_unchanged(self):
        backend = _hybrid_backend()
        for spec_info in (_tree_input(bs=2, width=4), None, SimpleNamespace()):
            self.assertIs(
                backend._verify_query_start_loc(spec_info),
                backend.cached_cuda_graph_verify_query_start_loc,
            )
        self.assertEqual(
            backend.cached_cuda_graph_verify_query_start_loc.tolist(), [0, 4, 8]
        )

    def test_plan_stream_refill_takes_narrow_links(self):
        backend = _hybrid_backend()
        spec_info = _tree_input(bs=1, width=2)
        with mock.patch.object(hybrid_mod, "EagleVerifyInput", SimpleNamespace):
            backend.update_verify_buffers_to_fill_after_draft(spec_info, 1)
        self.assertEqual(
            backend.retrieve_next_token_list[0][:, :2].tolist(),
            spec_info.retrieve_next_token.tolist(),
        )
        self.assertEqual(
            backend.retrieve_next_sibling_list[0][:, :2].tolist(),
            spec_info.retrieve_next_sibling.tolist(),
        )
        # The columns past the verify's width are not this forward's.
        self.assertEqual(backend.retrieve_next_token_list[0][:, 2:].tolist(), [[0, 0]])


if __name__ == "__main__":
    unittest.main()
