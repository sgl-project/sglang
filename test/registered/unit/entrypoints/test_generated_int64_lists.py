import unittest
from enum import IntEnum
from unittest.mock import patch

from sglang.api.v1 import api_types
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DECODERS = (
    api_types.decode_TokenIds,
    api_types.decode_Int64List,
    api_types.decode_MatchedTokens,
)


class TestGeneratedInt64Lists(unittest.TestCase):
    def test_plain_integers_bypass_scalar_validation(self):
        ids = [0, 17, (1 << 63) - 1]
        for decode in DECODERS:
            with self.subTest(decoder=decode.__name__):
                with patch.object(
                    api_types, "_expect_int", wraps=api_types._expect_int
                ) as expect_int:
                    actual = decode(ids)
                self.assertEqual(actual, ids)
                self.assertIsNot(actual, ids)
                expect_int.assert_not_called()

    def test_special_cases_keep_scalar_validation(self):
        class Token(IntEnum):
            START = 7

        for decode in DECODERS:
            with self.subTest(decoder=decode.__name__):
                value = decode([0, Token.START])
                self.assertIs(value[1], Token.START)
                with self.assertRaisesRegex(
                    api_types.JsonContractError,
                    "invalid type: boolean `true`, expected i64",
                ):
                    decode([0, True])
                with self.assertRaisesRegex(api_types.JsonContractError, "a sequence"):
                    decode("0")


if __name__ == "__main__":
    unittest.main()
