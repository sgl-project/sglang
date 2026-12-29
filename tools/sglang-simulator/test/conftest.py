import os


def pytest_configure():
    # SGLang caches its platform on import, before test fixtures run.
    if "SGLANG_USE_CPU_ENGINE" in os.environ or os.getenv("SGLANG_PLATFORM"):
        return

    import torch

    if torch.accelerator.current_accelerator(check_available=True) is None:
        os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
