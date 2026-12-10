"""Bit-exact KL guards for the unified radix cache on a hybrid SWA + mamba model.

The other KL tests in this directory gate on a loose threshold because their
models cannot score a token identically twice: Qwen3-Next's chunkwise prefill
scan and its decode recurrence are different algorithms and land an ulp apart, so
a tight floor there would fail on float noise. The shrunken Inkling checkpoint
reproduces every logprob exactly under deterministic inference, which turns the
same comparison into an exact one -- any nonzero KL is a state-reuse bug. It also
fits on one GPU, so these run per-commit rather than on a 4-GPU stage.

Reverting either #34184 or #29792 turns this file red, so a later threshold
change has to argue with a number. Which case fires is architecture-dependent
though, because prefill and decode take different fa4 kernels on SM90 and SM100.
Measured avg_kl_div:

                                             fix reverted                 fix
                                          SM100 (B200) SM90 (H200)   in place
  #34184   test_logprobs_match                5.58e-07         0.0        0.0
           test_prefill_cache_hit             6.22e-06    4.40e-06        0.0
           test_decode_cache_hit                   0.0         0.0        0.0
           multiturn branching                     0.0    2.01e-07        0.0
           lazy test_prefill_cache_hit        5.56e-06         n/a        0.0
  #29792   multiturn branching       9.43e-06/1.16e-05    5.14e-04        0.0
  unified  test_logprobs_match                     n/a    1.82e-03        0.0
  memory   test_prefill_cache_hit                  n/a    1.73e-03        0.0
  track    test_decode_cache_hit                   n/a    2.44e-03        0.0

The unified-memory rows were measured on SM90 only.

The lazy row was measured in the same session as the 1.18e-05 the non-lazy
`test_prefill_cache_hit` read on that GPU, so read the pair as "both fire",
not as one being weaker.

`test_prefill_cache_hit` is the only case that fires on both, so read the rest as
extra coverage rather than as the guard for one fix. CI runs `1-gpu-large`, which
is SM90.

These classes do not use UnifiedRadixTreeTestMixin: it bundles a gsm8k case an
undertrained checkpoint cannot gate on, and each class here runs the harness its
regression was actually reproduced with.

The imported `test_`-prefixed helpers are aliased so pytest does not collect them
as tests.
"""

import os
import random
import re
import shutil
import tempfile
import unittest

import requests

from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_tokenizer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.streaming_session_kit import SessionShareHistoryKitMixin
from sglang.test.kl_multiturn_utils import (
    _extract_output_logprobs,
    _flush_cache,
    _generate,
    _replay_and_compare_kl,
    make_mamba_decode_assert,
)
from sglang.test.kl_multiturn_utils import (
    test_input_output_logprobs_match_decode_cache_hit_helper as assert_multiturn_decode_cache_hit,
)
from sglang.test.kl_test_utils import (
    get_input_ids,
)
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_decode_cache_hit_helper as assert_decode_cache_hit,
)
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_prefill_cache_hit_helper as assert_prefill_cache_hit,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
    unified_radix_tree_server_env,
)

register_cuda_ci(est_time=903, stage="extra-a", runner_config="1-gpu-large")

_MODEL_PATH = os.environ.get("INKLING_TEST_MODEL_PATH", "thinkingmachines/Inkling")
_MODEL_REVISION = os.environ.get("INKLING_TEST_MODEL_REVISION", "test")

# Both classes measure exactly 0 in their fixed state -- every logprob matches bit
# for bit. The floor only keeps a stray ulp from failing the run; a state-reuse
# bug lands orders of magnitude above it. It cannot be 0.0: the comparison is a
# strict `<`, so an exact 0 would fail its own threshold.
KL_DIV_THRESHOLD = 1e-9

# Equal to the page size below. Out-of-window SWA slots are freed a page at a
# time, so only a checkpoint sitting on a page boundary still has a full window of
# SWA data below it -- at the default 256 half the sequence lengths land off that
# boundary and lose their decode prefix entirely.
TRACK_INTERVAL = 128
PAGE_SIZE = 128

# Past the 512-token sliding window, so decode carries the window through the
# handover from prompt tokens to generated ones.
MAX_NEW_TOKENS = 1024

# flush_cache drains staged file-backend writes, which can exceed 30 seconds.
_FLUSH_TIMEOUT_S = 600

# Seed a checkpoint strictly inside the prompt: prefix reuse excludes its last
# token. Keep file-backend writes bounded while decoding past the 512-token SWA.
BUFFER_ONLY_SAMPLES = 8
BUFFER_ONLY_SEED_TOKENS = 512
BUFFER_ONLY_PROMPT_TOKENS = 768
BUFFER_ONLY_MAX_NEW_TOKENS = 640

# Suffix tokens appended per turn, one tuple per sample. Samples 0-1 stay on the
# 256-token grid; samples 2-3 add 612 on turn 1, so every later prompt ends 100 off it.
RESUME_FIRST_TOKENS = 1024
RESUME_NEW_TOKENS = [(512, 512), (512, 512), (612, 512), (612, 512)]
RESUME_ALIGN = 256
RESUME_FOLLOW_UP_NEW_TOKENS = 256


def _random_suffixes(n: int, length: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randint(1, 30000) for _ in range(length)] for _ in range(n)]


def _base_args(
    mamba_strategy: str = "extra_buffer",
    swa_full_tokens_ratio: str = "0.1",
    *,
    mem_fraction_static: float = 0.6,
) -> list[str]:
    return [
        "--trust-remote-code",
        "--attention-backend",
        "fa4",
        "--page-size",
        str(PAGE_SIZE),
        "--mamba-radix-cache-strategy",
        mamba_strategy,
        "--swa-full-tokens-ratio",
        swa_full_tokens_ratio,
        "--mamba-full-memory-ratio",
        "0.1",
        # 0.85 was carried over from the 4-GPU B200 test and OOMs an 80 GB card:
        # the static pool leaves ~19 GB for the prefill graphs, the fa4 workspace
        # and the chunked-prefill activations, which is what this config needs.
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--mamba-track-interval",
        str(TRACK_INTERVAL),
        "--enable-deterministic-inference",
    ]


def _prefill_graph_count(base_url: str) -> float:
    metrics = requests.get(base_url + "/metrics", timeout=30).text
    matches = re.findall(
        r'^sglang:cuda_graph_passes_total\{[^}]*mode="prefill_cuda_graph"[^}]*\}'
        r"\s+([0-9.eE+-]+)$",
        metrics,
        re.MULTILINE,
    )
    return sum(map(float, matches), 0.0)


def _generate_resume_point_at_prompt_end(
    base_url: str, prompts: list[list[int]], max_new_tokens: int
) -> list[dict]:
    response = requests.post(
        base_url + "/generate",
        json={
            "input_ids": prompts,
            "mamba_checkpoint_pos": [len(prompt) for prompt in prompts],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": -1,
        },
        timeout=_FLUSH_TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json()


class TestUnifiedHybridBitExact(CustomTestCase):
    """Prefill and decode must score a token identically once every kernel on the
    path is batch-invariant, so any drift is a stale conv/mamba checkpoint or a
    prefix the cache restored wrong.

    Guards #34184 (stale track rows corrupting conv checkpoints under the prefill
    graph) through test_prefill_cache_hit, which is the case that fires on both
    architectures; see the table at the top for what the other two measure.
    test_decode_cache_hit stays 0.0 even with the fix reverted, so it covers
    decode-region state reuse in general rather than that regression.
    """

    # The one class on the Python fallback tree core; the others run the default
    # Rust core.
    tree_core_backend = "python"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = _base_args() + [
            # Pinned, not incidental: the prefill graph derives its fixed
            # request-slot count from this (chunked_prefill_size // 512), and those
            # slots are exactly what #34184 left stale. Lowering it shrinks the
            # sentinel tail and the guard stops firing while still passing.
            "--chunked-prefill-size",
            "16384",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def _run(self, helper):
        helper(
            self.base_url,
            {self.model: {"kl_div": KL_DIV_THRESHOLD}},
            self.model,
            max_samples=32,
            max_new_tokens=MAX_NEW_TOKENS,
            trust_remote_code=True,
        )

    def test_logprobs_match(self):
        self._run(assert_logprobs_match)

    def test_prefill_cache_hit(self):
        self._run(assert_prefill_cache_hit)

    def test_decode_cache_hit(self):
        self._run(assert_decode_cache_hit)


class TestRustUnifiedHybridLazyBitExact(TestUnifiedHybridBitExact):
    """Same exactness bar on the lazy extra-buffer strategy.

    Lazy is a different code path, not the same code under a flag: a request
    holds one ping-pong slot instead of two and the second is allocated only on
    the forward that crosses a track boundary, then freed again afterwards. The
    checkpoint therefore lands in a slot chosen per forward rather than one the
    request owns for its lifetime, and picking the wrong one restores another
    request's conv window.

    Admitted the same way the class it inherits from was: reverting #34184 takes
    test_prefill_cache_hit here to 5.56e-06, so this is a guard for that class of
    bug on the lazy path rather than coverage of a path nothing checks.
    """

    tree_core_backend = "rust"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = _base_args("extra_buffer_lazy") + [
            "--chunked-prefill-size",
            "16384",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )


class TestUnifiedMemoryHybridBitExact(TestUnifiedHybridBitExact):
    """Same exactness bar on the unified memory pool (virtual mamba slot ids)."""

    tree_core_backend = "rust"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = _base_args() + [
            "--enable-unified-memory",
            "--chunked-prefill-size",
            "16384",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )


class TestRustUnifiedHybridHiCacheBitExact(CustomTestCase):
    """Same exactness bar with the host tier in the loop, over interleaved
    branches so hits land at many prefix lengths rather than one aligned one.

    Guards #29792 (decode track save picking its slot from the producer-side
    pointer) on both architectures. The signal is sparse rather than uniform:
    3 of 9 samples dirty and the rest exactly 0. Reverting #34184 also lands here
    on SM90, so a red run means "state reuse broke", not "#29792 broke".

    Runs the multi-turn branching harness because the single-turn helpers above
    cannot produce a non-aligned hit length, which this regression needs.
    """

    tree_core_backend = "rust"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = _base_args() + [
            "--hybrid-cache-checkpoints-level",
            "3",
            "--enable-metrics",
            "--enable-hierarchical-cache",
            "--hicache-ratio",
            "4",
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "direct",
            # The mamba host pool only supports page_first and page_first_direct.
            "--hicache-mem-layout",
            "page_first_direct",
            # Tight pools and a small budget so decode crosses a track boundary and
            # the host tier is actually exercised instead of everything staying
            # resident on device.
            "--chunked-prefill-size",
            "2048",
            "--max-total-tokens",
            "65536",
            "--max-mamba-cache-size",
            "500",
            "--max-running-requests",
            "4",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )
        cls.input_ids = get_input_ids(
            tokenizer_path=cls.model, num_samples=9, trust_remote_code=True
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def test_multiturn_decode_cache_hit_branching(self):
        groups, branches = 3, 3
        n = groups * branches
        first_turn = []
        for g in range(groups):
            base = self.input_ids[g][:512]
            for _ in range(branches):
                first_turn.append(list(base))

        assert_multiturn_decode_cache_hit(
            self.base_url,
            self.model,
            KL_DIV_THRESHOLD,
            first_turn,
            turn_suffixes=[
                _random_suffixes(n, 512, seed=300),
                _random_suffixes(n, 256, seed=400),
            ],
            # Not the default exact equality: a mamba checkpoint lands on a track
            # boundary, so the reusable prefix is floor-aligned to the interval.
            assert_decode_cached_tokens=make_mamba_decode_assert(TRACK_INTERVAL),
            branches_per_group=branches,
            max_new_tokens=512,
            sampling_temperature=0,
        )


class TestUnifiedHybridHiCacheSlowLoadBitExact(TestRustUnifiedHybridHiCacheBitExact):
    """A prefill CUDA graph must not replay over a host-to-device load that has not
    landed; the delay makes the load lose that race every time."""

    @classmethod
    def setUpClass(cls):
        with envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.override(50_000_000):
            super().setUpClass()

    def test_multiturn_decode_cache_hit_branching(self):
        server_info = requests.get(self.base_url + "/server_info", timeout=30).json()
        self.assertEqual(server_info["cuda_graph_config"]["prefill"]["backend"], "full")
        graph_count = _prefill_graph_count(self.base_url)
        super().test_multiturn_decode_cache_hit_branching()
        self.assertGreater(
            _prefill_graph_count(self.base_url),
            graph_count,
            "Delayed HiCache test did not replay the configured Full CUDA graph.",
        )


class TestRustUnifiedHybridMTPBitExact(CustomTestCase):
    """Same exactness bar with MTP driving the decode loop.

    Speculative decoding advances several tokens per forward, so a track
    boundary can be crossed inside a verify step and the checkpoint is written
    from the verify path. #29792 was a wrong-slot pick in the non-spec save;
    nothing exercises the spec-side save today.

    `--speculative-num-steps 2` is load-bearing rather than incidental: it
    matches the two MTP heads this checkpoint ships, and a third step has no
    weights and the draft head refuses to start.

    Reaching the exact bar also needs the sheared relative-bias path out of the
    way, since its bias tile geometry follows the query count. Deterministic
    mode now selects the invariant path on its own, so this class carries no
    environment override; a regression there surfaces here as a nonzero KL.
    """

    tree_core_backend = "rust"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        # Target FullCG and both MTP draft workers retain graph pools, so this
        # class needs more dynamic-memory headroom than the non-spec tests.
        other_args = _base_args(mem_fraction_static=0.58) + [
            "--speculative-algorithm",
            "EAGLE",
            "--enable-multi-layer-eagle",
            "--speculative-num-steps",
            "2",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "3",
            "--chunked-prefill-size",
            "16384",
            "--enable-metrics",
            "--enable-streaming-session",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def _run(self, helper):
        server_info = requests.get(self.base_url + "/server_info", timeout=30).json()
        self.assertEqual(server_info["cuda_graph_config"]["prefill"]["backend"], "full")
        graph_count = _prefill_graph_count(self.base_url)
        helper(
            self.base_url,
            {self.model: {"kl_div": KL_DIV_THRESHOLD}},
            self.model,
            max_samples=32,
            max_new_tokens=MAX_NEW_TOKENS,
            trust_remote_code=True,
        )
        self.assertGreater(
            _prefill_graph_count(self.base_url),
            graph_count,
            "MTP target prefill did not replay the configured Full CUDA graph.",
        )

    def test_logprobs_match(self):
        self._run(assert_logprobs_match)

    def test_decode_cache_hit(self):
        self._run(assert_decode_cache_hit)

    def _generate(self, input_ids, max_new_tokens, **extra):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                **extra,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()

    def test_streaming_turn_matches_its_context_from_scratch(self):
        """A verify writes the working recurrent state at the depth it accepted,
        which is not where a turn ends, so a session's next turn starts from a
        tracked state checkpoint: its output equals the same context prefilled
        from scratch."""
        boundary = TRACK_INTERVAL * 3
        # Turn 1 as (prompt tokens, max_new_tokens). It ends just before a track
        # boundary with no checkpoint of its own; 20 tokens past its checkpoint;
        # and around the next boundary, where a verify can write a checkpoint
        # past the end.
        cases = [(boundary - m - j, m) for m in (3, 8) for j in (1, 2)]
        cases += [(boundary - 20, m) for m in (40, 147, 148, 149)]
        rng = random.Random(0)
        for case, (prompt_len, max_new_tokens) in enumerate(cases):
            with self.subTest(prompt_len=prompt_len, max_new_tokens=max_new_tokens):
                prompt = [rng.randint(1000, 30000) for _ in range(prompt_len)]
                follow_up = [rng.randint(1000, 30000) for _ in range(3)]
                session_id = requests.post(
                    self.base_url + "/open_session",
                    json={"capacity_of_str_len": 10**6, "streaming": True},
                    timeout=30,
                ).json()
                first = self._generate(
                    prompt,
                    max_new_tokens,
                    session_params={"id": session_id, "rid": None},
                )
                second = self._generate(
                    follow_up,
                    4,
                    session_params={
                        "id": session_id,
                        "rid": first["meta_info"]["id"],
                    },
                )
                requests.post(
                    self.base_url + "/close_session",
                    json={"session_id": session_id},
                    timeout=30,
                )
                scratch = self._generate(
                    prompt + first["output_ids"] + follow_up,
                    4,
                    extra_key=f"scratch-{case}",
                )
                self.assertEqual(second["output_ids"], scratch["output_ids"])
                self.assertEqual(
                    _extract_output_logprobs(second), _extract_output_logprobs(scratch)
                )
                if max_new_tokens == 40:
                    # Its own checkpoint, not the prefix tree's page below it.
                    self.assertEqual(second["meta_info"]["cached_tokens"], boundary)


class TestRustUnifiedHybridBitExact(TestUnifiedHybridBitExact):
    tree_core_backend = "rust"


class TestRustUnifiedHybridSessionShareHistory(
    CustomTestCase, SessionShareHistoryKitMixin
):
    """A streaming turn starts off the page grid, so its short-conv state must be
    saved at the exact page boundary its insert stops at; any other depth changes
    the reused prefix's logprobs."""

    logprob_atol = 0.0

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = ["--enable-streaming-session"] + _base_args()
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        with (
            envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.override(1),
            envs.SGLANG_CHECK_KV_PAGE_INVARIANTS.override(True),
        ):
            cls.process = popen_launch_server(
                cls.model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=other_args,
                env=unified_radix_tree_server_env("rust"),
            )
        cls.tokenizer = get_tokenizer(
            cls.model,
            trust_remote_code=True,
            tokenizer_revision=_MODEL_REVISION or None,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)


class TestUnifiedHybridBufferOnlyBitExact(CustomTestCase):
    """Restore FULL/SWA/Mamba from L3 and compare against recomputed logprobs.

    Flushing the device tree after seeding ensures hits come from storage.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.storage_dir = tempfile.mkdtemp(prefix="sgl-buffer-only-kl-")
        # Keep all seed SWA windows resident until their backups are staged.
        other_args = _base_args(swa_full_tokens_ratio="0.5") + [
            "--enable-hierarchical-cache",
            "--hicache-host-memory-mode",
            "buffer_only",
            "--hicache-storage-backend",
            "file",
            "--hicache-storage-backend-extra-config",
            '{"enable_metadata_cache": true}',
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "direct",
            # The mamba host pool only supports page_first and page_first_direct.
            "--hicache-mem-layout",
            "page_first_direct",
            # Partial fetches would make the hit assertions timing-dependent.
            "--hicache-storage-prefetch-policy",
            "wait_complete",
            "--chunked-prefill-size",
            "2048",
            "--max-total-tokens",
            "65536",
            "--max-mamba-cache-size",
            "500",
            "--max-running-requests",
            "4",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(
                "rust", SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=cls.storage_dir
            ),
        )
        cls.input_ids = [
            ids[:BUFFER_ONLY_PROMPT_TOKENS]
            for ids in get_input_ids(
                tokenizer_path=cls.model,
                num_samples=BUFFER_ONLY_SAMPLES,
                trust_remote_code=True,
            )
        ]

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)
        shutil.rmtree(cls.storage_dir, ignore_errors=True)

    def test_prefill_cache_hit_from_storage(self):
        full_ids = self.input_ids
        seed_ids = [ids[:BUFFER_ONLY_SEED_TOKENS] for ids in full_ids]

        # The second flush also waits for seed writes to reach L3.
        _flush_cache(self.base_url, timeout_s=_FLUSH_TIMEOUT_S)
        _generate(self.base_url, seed_ids, max_new_tokens=0)
        _flush_cache(self.base_url, timeout_s=_FLUSH_TIMEOUT_S)

        results = _generate(
            self.base_url,
            full_ids,
            BUFFER_ONLY_MAX_NEW_TOKENS,
            return_logprob=True,
        )
        self.assertEqual(len(results), len(full_ids))

        # The device tree was flushed: every hit comes back from L3, on the
        # checkpoint grid and within the seed.
        cached = [r["meta_info"]["cached_tokens"] for r in results]
        print(f"buffer_only storage hits: {cached}")
        self.assertTrue(all(0 < h <= BUFFER_ONLY_SEED_TOKENS for h in cached), cached)
        self.assertTrue(all(h % TRACK_INTERVAL == 0 for h in cached), cached)

        # Drain this pass's storage writes here: the replay's own flush uses
        # the 30s default, which they can outlast.
        _flush_cache(self.base_url, timeout_s=_FLUSH_TIMEOUT_S)
        _replay_and_compare_kl(
            self.base_url,
            self.model,
            KL_DIV_THRESHOLD,
            [full_ids[i] + results[i]["output_ids"] for i in range(len(results))],
            [_extract_output_logprobs(r) for r in results],
            label="buffer_only_prefill_cache_hit",
            # One batch avoids repeated 30s flushes while replay writes drain.
            batch_size=BUFFER_ONLY_SAMPLES,
            sampling_temperature=0,
        )


class TestUnifiedHybridResumePointBitExact(CustomTestCase):
    """Check bit-exact state reuse when the next turn drops the reply."""

    tree_core_backend = "python"

    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = _base_args() + [
            "--hybrid-cache-checkpoints-level",
            "2",
            "--chunked-prefill-size",
            "16384",
        ]
        if _MODEL_REVISION:
            other_args += ["--revision", _MODEL_REVISION]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env(cls.tree_core_backend),
        )
        cls.input_ids = get_input_ids(
            tokenizer_path=cls.model,
            num_samples=len(RESUME_NEW_TOKENS),
            trust_remote_code=True,
        )
        try:
            cls.prompts, cls.results = cls._run_turns()
            cls.follow_ups, cls.follow_up_results = cls._run_follow_ups()
        except BaseException:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def _assert_hits_at(self, results, state_ends, label):
        for i, (result, end) in enumerate(zip(results, state_ends)):
            cached = result["meta_info"]["cached_tokens"]
            floor = end // RESUME_ALIGN * RESUME_ALIGN
            self.assertTrue(
                floor <= cached <= end and cached % PAGE_SIZE == 0,
                f"{label}[{i}]: cached_tokens={cached}, want a multiple of "
                f"{PAGE_SIZE} in [{floor}, {end}]",
            )

    def _replay_all(self, prompts, results, label):
        _replay_and_compare_kl(
            self.base_url,
            self.model,
            KL_DIV_THRESHOLD,
            [prompts[i] + results[i]["output_ids"] for i in range(len(prompts))],
            [_extract_output_logprobs(r) for r in results],
            label=label,
            batch_size=len(prompts),
            sampling_temperature=0,
        )

    @classmethod
    def _run_turns(cls):
        n = len(RESUME_NEW_TOKENS)
        for ids in cls.input_ids[:n]:
            assert len(ids) >= RESUME_FIRST_TOKENS
        prompts = [[ids[:RESUME_FIRST_TOKENS] for ids in cls.input_ids[:n]]]
        for turn in range(len(RESUME_NEW_TOKENS[0])):
            prompts.append(
                [
                    prompts[-1][i]
                    + _random_suffixes(
                        1, RESUME_NEW_TOKENS[i][turn], 500 + 10 * turn + i
                    )[0]
                    for i in range(n)
                ]
            )
        _flush_cache(cls.base_url)
        results = []
        for batch in prompts:
            batch_results = _generate_resume_point_at_prompt_end(
                cls.base_url, batch, MAX_NEW_TOKENS
            )
            assert len(batch_results) == n
            results.append(batch_results)
        return prompts, results

    @classmethod
    def _run_follow_ups(cls):
        previous, last = cls.prompts[-2], cls.prompts[-1]
        # Both prefixes stop before the new checkpoint and need the matched state.
        follow_ups = [
            last[i][: len(previous[i]) + PAGE_SIZE]
            if i % 2 == 0
            else last[i][: len(last[i]) - PAGE_SIZE]
            for i in range(len(last))
        ]
        results = _generate_resume_point_at_prompt_end(
            cls.base_url, follow_ups, RESUME_FOLLOW_UP_NEW_TOKENS
        )
        assert len(results) == len(follow_ups)
        return follow_ups, results

    def test_next_turn_resumes_at_prompt_end(self):
        for turn in range(1, len(self.prompts)):
            self.assertEqual(len(self.results[turn]), len(self.prompts[turn]))
            self._assert_hits_at(
                self.results[turn],
                [len(p) for p in self.prompts[turn - 1]],
                f"turn{turn}",
            )
        for turn, (batch, batch_results) in enumerate(zip(self.prompts, self.results)):
            self._replay_all(batch, batch_results, f"resume_point_turn{turn}")

    def test_strict_prefix_follow_up_hits_matched_state(self):
        self._assert_hits_at(
            self.follow_up_results,
            [len(p) for p in self.prompts[-2]],
            "strict_prefix",
        )
        self._replay_all(
            self.follow_ups, self.follow_up_results, "resume_point_strict_prefix"
        )


if __name__ == "__main__":
    unittest.main()
