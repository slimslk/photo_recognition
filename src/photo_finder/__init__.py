"""Photo Finder — поиск и копирование фотографий по лицу (Google Colab T4 / CPU)."""

from .config import FinderConfig
from .device import RuntimeDeviceInfo, detect_runtime_device
from .pipeline import FacePhotoPipeline, PipelineStats

__all__ = [
    "FinderConfig",
    "RuntimeDeviceInfo",
    "detect_runtime_device",
    "FacePhotoPipeline",
    "PipelineStats",
]
