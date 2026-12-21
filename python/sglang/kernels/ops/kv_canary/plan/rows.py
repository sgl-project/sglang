"""Operation-scoped adapter for the explicit scalar plan oracle."""

from sglang.kernels.ops.kvcache.physical_ids import AddressSource


def resolve_rows(ids, *, id_table, id_table_unit, num_label_rows):
    return AddressSource.for_slots(num_label_rows, id_table, id_table_unit).resolve(ids)
