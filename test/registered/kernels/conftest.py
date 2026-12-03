import torch

# Registered kernel tests use CUDA device strings. Torchada must install its
# CUDA-to-MUSA mappings before those test modules capture CUDA APIs.
if hasattr(torch.version, "musa") and torch.version.musa is not None:
    import torchada  # noqa: F401
