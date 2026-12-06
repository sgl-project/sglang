GDN_BEAM_REPLAY_WINDOW = 3


def records_per_state_slot(value_dim: int, key_dim: int, element_size: int) -> int:
    return (value_dim * key_dim * element_size) // (4 * (value_dim + key_dim + 1))


def conv_records_per_state_slot(
    num_v_heads: int,
    value_dim: int,
    key_dim: int,
    temporal_element_size: int,
    conv_dim: int,
    conv_element_size: int,
) -> int:
    slot_bytes = num_v_heads * value_dim * key_dim * temporal_element_size
    record_bytes = conv_dim * conv_element_size
    return slot_bytes // record_bytes if record_bytes > 0 else 0
