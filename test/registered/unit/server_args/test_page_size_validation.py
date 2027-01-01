import pytest
from sglang.srt.arg_groups.validation_hook import validate_page_size
from sglang.srt.server_args import ServerArgs


@pytest.mark.parametrize("invalid_page_size", [0, -1, -16])
def test_non_positive_page_size_raises_value_error(invalid_page_size: int) -> None:

    args = ServerArgs(model_path="dummy", page_size=invalid_page_size)

    with pytest.raises(ValueError, match="page_size must be a positive integer"):
        args.resolve_once()


@pytest.mark.parametrize("valid_page_size", [None, 1, 16, 64])
def test_valid_page_size_passes_validation(valid_page_size: int | None) -> None:

    args = ServerArgs(model_path="dummy", page_size=valid_page_size)

    validate_page_size(args)
