"""Configuration model and validation for Face Photo Finder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple

DeviceMode = Literal["auto", "cuda", "cpu"]
ModelPack = Literal["buffalo_l", "buffalo_s"]

DEFAULT_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
)

DEFAULT_EXCLUDED_DIR_NAMES: Tuple[str, ...] = (
    ".trash",
    ".trashes",
    ".ipynb_checkpoints",
    "__pycache__",
    ".git",
    "@eadir",
)


@dataclass
class FinderConfig:
    """Configuration for scanning, matching, and copying photos by face."""

    # Paths (defaults match standard Google Drive mount in Google Colab)
    source_dir: Path = Path("/content/drive/MyDrive/photo")
    reference_path: Path = Path("/content/drive/MyDrive/photo_reference")
    output_dir: Path = Path("/content/drive/MyDrive/photo_found")

    # Checkpoint / cache storage
    # On Google Drive FUSE, keep `local_state_db` on fast local Colab SSD
    # and periodically sync it to `drive_state_db` on Google Drive.
    drive_state_db: Optional[Path] = None
    local_state_db: Optional[Path] = None
    sync_every: int = 250
    store_embeddings: bool = True

    # Hardware & model settings
    device: DeviceMode = "auto"  # "auto" (T4 GPU if available, else CPU), "cuda", "cpu"
    model_pack: ModelPack = "buffalo_l"
    det_size: Tuple[int, int] = (640, 640)
    model_root: Optional[Path] = None  # Cache downloaded InsightFace models (e.g. on Drive)

    # Matching parameters
    threshold: float = 0.42
    min_det_score: float = 0.50
    min_face_size: int = 24
    strict_reference_single_face: bool = False

    # Image loading & performance
    max_image_side: int = 1024
    prefetch_workers: int = 6
    prefetch_queue_size: int = 32
    extensions: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_EXTENSIONS)
    excluded_dir_names: Tuple[str, ...] = field(
        default_factory=lambda: DEFAULT_EXCLUDED_DIR_NAMES
    )

    # Output behavior
    preserve_structure: bool = False
    dry_run: bool = False
    write_csv_report: bool = True
    retry_errors: bool = False

    def __post_init__(self) -> None:
        self.source_dir = Path(self.source_dir)
        self.reference_path = Path(self.reference_path)
        self.output_dir = Path(self.output_dir)

        if self.drive_state_db is None:
            self.drive_state_db = self.output_dir / ".face_finder_state.sqlite"
        else:
            self.drive_state_db = Path(self.drive_state_db)

        if self.local_state_db is not None:
            self.local_state_db = Path(self.local_state_db)

        if self.model_root is not None:
            self.model_root = Path(self.model_root)

        self.extensions = tuple(ext.lower() for ext in self.extensions)
        self.excluded_dir_names = tuple(name.lower() for name in self.excluded_dir_names)

        self.validate()

    def validate(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Invalid device={self.device!r}; expected 'auto', 'cuda', or 'cpu'.")
        if self.model_pack not in ("buffalo_l", "buffalo_s"):
            raise ValueError(
                f"Invalid model_pack={self.model_pack!r}; expected 'buffalo_l' or 'buffalo_s'."
            )
        if not (0.0 < self.threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {self.threshold}.")
        if not (0.0 <= self.min_det_score <= 1.0):
            raise ValueError(f"min_det_score must be in [0, 1], got {self.min_det_score}.")
        if self.min_face_size < 0:
            raise ValueError(f"min_face_size must be >= 0, got {self.min_face_size}.")
        if self.max_image_side < 256:
            raise ValueError(f"max_image_side must be >= 256, got {self.max_image_side}.")
        if self.sync_every < 1:
            raise ValueError(f"sync_every must be >= 1, got {self.sync_every}.")
        if self.prefetch_workers < 0:
            raise ValueError(f"prefetch_workers must be >= 0, got {self.prefetch_workers}.")
        if self.prefetch_queue_size < 1:
            raise ValueError(f"prefetch_queue_size must be >= 1, got {self.prefetch_queue_size}.")
        if (
            len(self.det_size) != 2
            or self.det_size[0] < 128
            or self.det_size[1] < 128
        ):
            raise ValueError(f"det_size must be a 2-tuple of ints >= 128, got {self.det_size}.")
