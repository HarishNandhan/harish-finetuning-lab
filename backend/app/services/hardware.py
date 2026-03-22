from __future__ import annotations

from app.schemas import HardwareInfo


def detect_hardware() -> HardwareInfo:
    try:
        import torch
    except Exception:
        return HardwareInfo(preferred_device="cpu", cuda_available=False)

    cuda_available = torch.cuda.is_available()
    torch_version = torch.__version__
    if "+cpu" in torch_version:
        return HardwareInfo(
            preferred_device="cpu",
            cuda_available=False,
            torch_version=torch_version,
        )

    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        mem_gb = round(props.total_memory / (1024**3), 2)
        return HardwareInfo(
            preferred_device="cuda",
            cuda_available=True,
            gpu_name=device_name,
            gpu_memory_gb=mem_gb,
            torch_version=torch_version,
        )

    return HardwareInfo(
        preferred_device="cpu",
        cuda_available=False,
        torch_version=torch_version,
    )
