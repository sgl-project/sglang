from sglang.srt.runtime_context import get_exec


def install_npu_megakernel(runner) -> None:
    if runner.device != "npu" or not get_exec().kernel.enable_npu_megakernel:
        return

    from sglang.srt.kernel_plugins.npu.binding import install_megakernels

    runner.npu_binding = install_megakernels(runner)
