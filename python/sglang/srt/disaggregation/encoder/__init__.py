PART_REQ_ID_SEPARATOR = "_local_part_"


def create_part_req_id(original_req_id: str, part_idx: int) -> str:
    """Create a unique part request ID by appending part index suffix."""
    return f"{original_req_id}{PART_REQ_ID_SEPARATOR}{part_idx}"
