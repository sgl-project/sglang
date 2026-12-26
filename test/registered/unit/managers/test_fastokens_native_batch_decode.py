import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.detokenizer_manager import DetokenizerManager

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Backend:
    def __init__(self):
        self.calls = []

    def decode_batch(self, rows, skip_special_tokens):
        self.calls.append((rows, skip_special_tokens))
        return [_render(row, skip_special_tokens) for row in rows]


_Backend.__module__ = "fastokens"


def _render(row, skip):
    return "".join(str(token) for token in row if not (skip and token == 100))


class _Tokenizer:
    is_fast = True
    clean_up_tokenization_spaces = False

    def __init__(self):
        self.backend_tokenizer = _Backend()
        self.calls = []

    def batch_decode(self, rows, skip_special_tokens, spaces_between_special_tokens):
        self.calls.append((rows, skip_special_tokens, spaces_between_special_tokens))
        return [_render(row, skip_special_tokens) for row in rows]


# Model the wrapper whose _decode ignores spaces_between_special_tokens.
_Tokenizer.__module__ = "transformers.tokenization_utils_tokenizers"
_Tokenizer.__name__ = "TokenizersBackend"


class TestNativeBatchDecode(unittest.TestCase):
    def setUp(self):
        self.manager = SimpleNamespace(tokenizer=_Tokenizer())

    def grouped_batch_decode(self, ids_list, skip_list, space_list):
        return DetokenizerManager._grouped_batch_decode(
            self.manager, ids_list, skip_list, space_list
        )

    def decode(self):
        return self.grouped_batch_decode(
            [[], [1, 100], [2, 100], [3]],
            [True, True, False, True],
            [False, True, False, False],
        )

    def test_native_mixed_flags_and_order(self):
        self.assertEqual(self.decode(), ["", "1", "2100", "3"])
        self.assertEqual(len(self.manager.tokenizer.backend_tokenizer.calls), 2)
        self.assertEqual(self.manager.tokenizer.calls, [])

    def test_cleanup_falls_back(self):
        self.manager.tokenizer.clean_up_tokenization_spaces = True
        self.assertEqual(self.decode(), ["", "1", "2100", "3"])
        self.assertEqual(self.manager.tokenizer.backend_tokenizer.calls, [])
        self.assertTrue(self.manager.tokenizer.calls)

    def test_other_backend_falls_back(self):
        self.manager.tokenizer.backend_tokenizer = object()
        self.assertEqual(self.decode(), ["", "1", "2100", "3"])
        self.assertTrue(self.manager.tokenizer.calls)

    def test_missing_native_interface_falls_back(self):
        backend = type("Backend", (), {"__module__": "fastokens"})()
        self.manager.tokenizer.backend_tokenizer = backend
        self.assertEqual(self.decode(), ["", "1", "2100", "3"])
        self.assertTrue(self.manager.tokenizer.calls)

    def test_space_sensitive_wrapper_falls_back(self):
        class SpaceSensitiveTokenizer(_Tokenizer):
            def batch_decode(
                self, rows, skip_special_tokens, spaces_between_special_tokens
            ):
                self.calls.append(
                    (rows, skip_special_tokens, spaces_between_special_tokens)
                )
                separator = " " if spaces_between_special_tokens else ""
                return [separator.join(f"<{token}>" for token in row) for row in rows]

        self.manager.tokenizer = SpaceSensitiveTokenizer()
        rows = [[100, 101], [100, 101]]
        actual = self.grouped_batch_decode(rows, [False, False], [True, False])
        self.assertEqual(actual, ["<100> <101>", "<100><101>"])
        self.assertEqual(self.manager.tokenizer.backend_tokenizer.calls, [])

    def test_known_wrapper_space_false_matches_original(self):
        rows = [[100, 100], [1, 100]]
        expected = self.manager.tokenizer.batch_decode(
            rows, skip_special_tokens=False, spaces_between_special_tokens=False
        )
        self.manager.tokenizer.calls.clear()
        actual = self.grouped_batch_decode(rows, [False, False], [False, False])
        self.assertEqual(actual, expected)
        self.assertEqual(self.manager.tokenizer.calls, [])

    def test_slow_tokenizer_does_not_access_backend(self):
        class SlowTokenizer:
            is_fast = False
            all_special_ids = [100]

            @property
            def backend_tokenizer(self):
                raise RuntimeError("backend_tokenizer must not be read")

            def decode(self, ids):
                return _render(ids, False)

        self.manager.tokenizer = SlowTokenizer()
        self.assertEqual(self.decode(), ["", "1", "2100", "3"])

    def test_empty_inputs(self):
        self.assertEqual(self.grouped_batch_decode([], [], []), [])
        self.assertEqual(
            self.grouped_batch_decode([[], []], [True, False], [False, True]),
            ["", ""],
        )
        self.assertEqual(self.manager.tokenizer.calls, [])
        self.assertEqual(self.manager.tokenizer.backend_tokenizer.calls, [])


if __name__ == "__main__":
    unittest.main()
