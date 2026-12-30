"""An engine that changes role and keeps what it needs for the other role (SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE=1),
without a GPU: the prefix tree a decode engine keeps for a later prefill stint, and the launch checks."""

import itertools
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.disaggregation import role_shape
from sglang.srt.environ import envs
from sglang.srt.mem_cache import registry
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_worker_v2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Tree(UnifiedRadixCache):
    """The tree as far as its role goes: off by configuration or not."""

    def __init__(self, configured_off=False):
        self._disable = configured_off
        self.follow_role()


class KeptTree(unittest.TestCase):
    """A decode engine that keeps what it needs for the prefill role builds its prefix tree and leaves it out of
    use while it plays decode."""

    def setUp(self):
        rc.reset_context()
        self.addCleanup(rc.reset_context)
        # Rust-server mode does not serve /pd_role_switch (see test_pd_role_switch.py).
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def launch(self, **more):
        base = dict(
            disaggregation_transfer_backend="mori",
            disaggregation_mode="decode",
            disaggregation_decode_host_receive_threshold=1.0,
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
        )
        sa = ServerArgs(model_path="dummy", **{**base, **more})
        handle_pd_disaggregation(sa)
        return resolved_view(sa)

    def test_the_tree_is_built_only_with_the_switch_and_role_switching(self):
        self.assertTrue(self.launch().disable_radix_cache)
        with envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True):
            self.assertFalse(self.launch().disable_radix_cache)
            self.assertTrue(
                self.launch(enable_pd_role_switch=False).disable_radix_cache
            )
            # --disable-radix-cache stays in force
            self.assertTrue(self.launch(disable_radix_cache=True).disable_radix_cache)

    def test_what_the_launch_check_lifts(self):
        spec, moe = (
            dict(speculative_algorithm="EAGLE"),
            dict(ep_size=8, moe_a2a_backend="mori"),
        )
        for more in (spec, moe):
            with self.assertRaises(ValueError):
                self.launch(**more)
        with envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True):
            self.launch(
                **spec
            )  # one shape: speculative decoding is no reason to refuse
            with self.assertRaisesRegex(ValueError, "expert parallelism"):
                self.launch(**moe)

    def cache(self, configured_off=False):
        return _Tree(configured_off)

    def publish(self, mode, **more):
        rc.get_context().set_server_args(
            ServerArgs(
                model_path="dummy",
                disaggregation_mode=mode,
                enable_pd_role_switch=True,
                **more,
            )
        )

    def test_the_switch_counts_only_on_an_engine_that_changes_role(self):
        self.assertFalse(role_shape.enabled())  # nothing is published here
        self.enterContext(envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True))
        rc.get_context().set_server_args(
            ServerArgs(model_path="dummy", disaggregation_mode="prefill")
        )
        # a static prefill engine keeps nothing for another role
        self.assertFalse(role_shape.enabled())
        self.publish("prefill")
        self.assertTrue(role_shape.enabled())

    def test_without_the_switch_no_configuration_is_read(self):
        self.assertFalse(
            self.cache().disable
        )  # nothing is published here: reading it would raise
        self.assertTrue(self.cache(configured_off=True).disable)

    def test_the_tree_is_out_of_use_while_the_engine_plays_decode(self):
        self.enterContext(envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True))
        self.publish("decode")
        tree, off = self.cache(), self.cache(configured_off=True)
        self.assertTrue(tree.disable)
        s = NS(tree_cache=tree)
        rc.get_context().override("role_switch.flip", disaggregation_mode="prefill")
        self.assertTrue(
            tree.disable
        )  # a stored value: it changes when the switch says so
        role_shape.tree_follows_role(s)
        self.assertFalse(tree.disable)
        rc.get_context().override("role_switch.flip", disaggregation_mode="decode")
        role_shape.tree_follows_role(s)
        self.assertTrue(tree.disable)
        role_shape.tree_follows_role(NS(tree_cache=off))
        self.assertTrue(off.disable)  # off by configuration stays off in either role
        role_shape.tree_follows_role(
            NS(tree_cache=object())
        )  # another kind of cache is left alone

    def test_a_decode_engine_with_its_own_radix_cache_keeps_using_the_tree(self):
        self.enterContext(envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True))
        self.publish("decode", disaggregation_decode_enable_radix_cache=True)
        self.assertFalse(self.cache().disable)

    def built(self, is_pure_swa):
        """What the default chain builds for an enabled cache: the unified radix tree or another cache."""
        ctx = NS(
            params=NS(),
            disable_radix_cache=False,
            is_hybrid_swa=is_pure_swa,
            full_tokens_per_layer=0 if is_pure_swa else 8,
        )
        with (
            mock.patch.object(
                registry, "create_unified_radix_cache", lambda ctx: "unified"
            ),
            mock.patch(
                "sglang.srt.mem_cache.pure_swa_radix_cache.PureSWARadixCache",
                lambda params: "another",
            ),
            mock.patch(
                "sglang.srt.mem_cache.storage.flexkv._flexkv_factory",
                lambda ctx: "another",
            ),
        ):
            return registry.default_radix_cache_factory(ctx)

    def test_only_the_unified_tree_is_kept_for_the_prefill_role(self):
        self.enterContext(envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True))
        for linker, flexkv, is_pure_swa in itertools.product((False, True), repeat=3):
            with self.subTest(linker=linker, flexkv=flexkv, is_pure_swa=is_pure_swa):
                self.publish(
                    "decode",
                    enable_unified_cache_external_linker=linker,
                    enable_flexkv=flexkv,
                )
                # with another cache the decode engine has no tree, as without the switch
                self.assertEqual(
                    registry.decode_keeps_no_tree(is_pure_swa),
                    self.built(is_pure_swa) != "unified",
                )
        self.publish("decode", enable_flexkv=True, enable_lmcache=True)
        self.assertFalse(registry.decode_keeps_no_tree(True))
        self.publish("decode", radix_cache_backend="its own")
        self.assertTrue(registry.decode_keeps_no_tree(False))

    def test_another_cache_is_left_alone_where_no_tree_is_kept(self):
        for mode, more in (
            ("prefill", {}),
            ("decode", dict(disaggregation_decode_enable_radix_cache=True)),
        ):
            with envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True):
                self.publish(mode, enable_flexkv=True, **more)
                self.assertFalse(registry.decode_keeps_no_tree(True))
        self.assertFalse(registry.decode_keeps_no_tree(True))  # without the switch

    def test_the_decode_launch_checks_hold_for_an_engine_that_becomes_one(self):
        """What a decode engine is refused at launch, a prefill engine that can change role is refused too."""

        def ngram(**more):  # NGRAM with the decode radix cache
            sa = ServerArgs(
                model_path="dummy",
                disaggregation_mode="prefill",
                disaggregation_decode_enable_radix_cache=True,
                speculative_algorithm="NGRAM",
                **more,
            )
            # NGRAM's own handler needs a resolved launch; the check is before it,
            # and after the platform's, which is not what is tested here.
            with (
                mock.patch("sglang.srt.arg_groups.speculative_hook._handle_ngram"),
                mock.patch(
                    "sglang.srt.arg_groups.speculative_hook.current_platform"
                    ".supports_speculative_algorithm",
                    return_value=True,
                ),
            ):
                handle_speculative_decoding(sa)

        def eagle(**more):  # rejection sampling over a reduced draft vocabulary
            rc.get_context().set_server_args(
                ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    speculative_use_rejection_sampling=True,
                    **more,
                )
            )

            class Worker(eagle_worker_v2.EAGLEWorkerV2):
                # what alloc_memory_pool reads up to its check
                def __init__(self):
                    self.draft_runner, self.topk = mock.Mock(), 1
                    self.target_embed_and_head_shared = True
                    self.hot_token_id = torch.arange(8)
                    self._target_worker = NS(model_config=NS(vocab_size=16))

            w = Worker()
            with mock.patch.multiple(
                eagle_worker_v2,
                alloc_draft_runner_memory_pool=mock.DEFAULT,
                check_draft_branch_tail_copy=mock.DEFAULT,
                use_fused_draft_sample=mock.DEFAULT,
            ):
                w.alloc_memory_pool()

        for launch, refused in (
            (ngram, "decode-enable-radix-cache"),
            (eagle, "reduced draft"),
        ):
            with self.subTest(launch=launch.__name__):
                launch()
                with self.assertRaisesRegex(ValueError, refused):
                    launch(enable_pd_role_switch=True)


if __name__ == "__main__":
    unittest.main()
