import pytest

from sglang.srt.fault_tolerance.protocol import parse_apply_request


def test_pause_targets():
    req = b'{"instruction":"pause","request_id":"p","params":{"target_dp_ranks":[0,2]}}'
    assert parse_apply_request(req).params.target_dp_ranks == [0, 2]
    with pytest.raises(ValueError, match="non-empty string"):
        parse_apply_request(b'{"instruction":"retry"}')
