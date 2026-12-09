"""Runtime hardware detection (Colab T4 GPU with automatic CPU fallback)."""

from __future__ import annotations

import ctypes
import glob
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .config import DeviceMode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeDeviceInfo:
    """Resolved execution device and ONNX Runtime provider configuration."""

    requested_mode: DeviceMode
    active_device: str  # "cuda" or "cpu"
    gpu_name: Optional[str]
    providers: List[str]
    ctx_id: int  # 0 for CUDA GPU, -1 for CPU (InsightFace convention)
    cpu_threads: int
    fallback_reason: Optional[str] = None

    @property
    def is_gpu(self) -> bool:
        return self.active_device == "cuda"

    def summary(self) -> str:
        if self.is_gpu:
            name = self.gpu_name or "CUDA GPU"
            return f"GPU ({name}) | providers={self.providers}"
        reason = f" ({self.fallback_reason})" if self.fallback_reason else ""
        return f"CPU (threads={self.cpu_threads}){reason} | providers={self.providers}"


def query_nvidia_gpu_name() -> Optional[str]:
    """Query GPU model name via nvidia-smi if available, otherwise return None."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def preload_cuda_libraries() -> List[str]:
    """Best-effort preload of CUDA/cuDNN shared libraries (especially for Google Colab T4).

    In Colab, `onnxruntime-gpu` can fail to locate `libcudnn.so.9` / `libcublas.so.12`
    unless they are preloaded from PyTorch / `nvidia-*` site-packages or via
    `onnxruntime.preload_dlls()`.
    """
    loaded: List[str] = []

    try:
        import onnxruntime as ort  # type: ignore

        preload_fn = getattr(ort, "preload_dlls", None)
        if callable(preload_fn):
            try:
                preload_fn(cuda=True, cudnn=True)
                loaded.append("ort.preload_dlls")
            except TypeError:
                preload_fn()
                loaded.append("ort.preload_dlls")
            except Exception as exc:
                logger.debug("ort.preload_dlls() skipped: %s", exc)
    except Exception:
        pass

    if not sys.platform.startswith("linux"):
        return loaded

    # Importing torch on Colab ensures its bundled CUDA/cuDNN libs are discoverable
    try:
        import torch  # type: ignore  # noqa: F401

        loaded.append("torch")
    except Exception:
        pass

    # Also scan nvidia/*/lib under site-packages for cuDNN 9 / cuBLAS 12 / cuRAND / cuFFT
    candidate_dirs: List[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        nvidia_dir = Path(entry) / "nvidia"
        if nvidia_dir.is_dir():
            for lib_dir in sorted(nvidia_dir.glob("*/lib")):
                if lib_dir.is_dir():
                    candidate_dirs.append(lib_dir)

    lib_patterns = (
        "libcudart.so.12*",
        "libcublasLt.so.12*",
        "libcublas.so.12*",
        "libcufft.so.11*",
        "libcurand.so.10*",
        "libcudnn*.so.9*",
    )
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    seen_libs = set()
    for lib_dir in candidate_dirs:
        for pattern in lib_patterns:
            for match in sorted(glob.glob(str(lib_dir / pattern))):
                if match in seen_libs or not os.path.isfile(match):
                    continue
                seen_libs.add(match)
                try:
                    ctypes.CDLL(match, mode=rtld_global)
                    loaded.append(Path(match).name)
                except OSError:
                    continue

    return loaded


def get_available_ort_providers() -> List[str]:
    """Return available ONNX Runtime execution providers (empty list if not installed)."""
    try:
        import onnxruntime as ort  # type: ignore

        return list(ort.get_available_providers())
    except Exception:
        return []


def detect_runtime_device(
    requested_mode: DeviceMode = "auto",
    available_providers: Optional[Sequence[str]] = None,
    gpu_name: Optional[str] = None,
    cpu_count: Optional[int] = None,
) -> RuntimeDeviceInfo:
    """Resolve whether to run on CUDA GPU (e.g., Colab T4) or fall back to CPU.

    Optional overrides (`available_providers`, `gpu_name`, `cpu_count`) make the
    decision logic deterministic and easily unit-testable.
    """
    threads = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 2))

    if requested_mode == "cpu":
        return RuntimeDeviceInfo(
            requested_mode=requested_mode,
            active_device="cpu",
            gpu_name=None,
            providers=["CPUExecutionProvider"],
            ctx_id=-1,
            cpu_threads=threads,
            fallback_reason="CPU выбран вручную",
        )

    providers = (
        list(available_providers)
        if available_providers is not None
        else get_available_ort_providers()
    )
    detected_gpu = gpu_name if gpu_name is not None else query_nvidia_gpu_name()
    has_cuda_provider = "CUDAExecutionProvider" in providers
    has_gpu_hardware = detected_gpu is not None

    if has_cuda_provider and has_gpu_hardware:
        return RuntimeDeviceInfo(
            requested_mode=requested_mode,
            active_device="cuda",
            gpu_name=detected_gpu,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ctx_id=0,
            cpu_threads=threads,
        )

    # Determine a clear human-readable fallback reason
    if not has_gpu_hardware:
        reason = "GPU не обнаружен (активна среда CPU или исчерпан лимит T4)"
    elif not has_cuda_provider:
        reason = (
            f"GPU найден ({detected_gpu}), но onnxruntime-gpu / CUDAExecutionProvider "
            "недоступен — используется CPU"
        )
    else:
        reason = "CUDA недоступна — используется CPU"

    if requested_mode == "cuda":
        raise RuntimeError(f"Запрошен режим device='cuda', но GPU недоступен: {reason}")

    return RuntimeDeviceInfo(
        requested_mode=requested_mode,
        active_device="cpu",
        gpu_name=detected_gpu,
        providers=["CPUExecutionProvider"],
        ctx_id=-1,
        cpu_threads=threads,
        fallback_reason=reason,
    )
