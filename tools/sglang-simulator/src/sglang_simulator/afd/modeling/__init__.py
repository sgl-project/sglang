"""Selection of built-in virtual AFD execution adapters."""

from .virtual_adapter import VirtualAFDAdapter


def create_adapter(mode="afd", *, routing="f-side"):
    if routing not in ("f-side", "direct"):
        raise ValueError(f"AFD_ROUTING_UNSUPPORTED: {routing}")
    return VirtualAFDAdapter(mode, routing=routing)
