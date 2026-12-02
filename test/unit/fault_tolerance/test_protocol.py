import pytest
from sglang.srt.fault_tolerance.protocol import parse_apply_request


def test_apply_requires_request_id():
    assert (
        parse_apply_request(b'{"instruction":"retry","request_id":"r1"}').request_id
        == "r1"
    )
    with pytest.raises(ValueError, match="non-empty string"):
        parse_apply_request(b'{"instruction":"retry"}')
