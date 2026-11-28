from contextlib import nullcontext
import torch


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise RuntimeError("CUDA requested (--device cuda) but no CUDA device is available.")
        return torch.device("cuda")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    return "cpu"


def make_grad_scaler(device: torch.device):
    if device.type != "cuda":
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda")
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler()


def amp_autocast(device_type: str = "cuda", enabled: bool = True):
    if not enabled and device_type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast(device_type=device_type, enabled=enabled)
        except TypeError:
            pass
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=enabled)
    return nullcontext()
