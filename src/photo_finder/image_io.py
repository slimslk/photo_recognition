"""Image discovery, exclusion rules, EXIF/HEIC-safe loading, and resizing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from .config import DEFAULT_EXCLUDED_DIR_NAMES, DEFAULT_EXTENSIONS

_HEIF_REGISTERED = False


def _ensure_heif_registered() -> None:
    """Register pillow-heif opener once if installed (for iPhone .heic/.heif photos)."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    try:
        from pillow_heif import register_heif_opener  # type: ignore

        register_heif_opener()
    except Exception:
        pass
    _HEIF_REGISTERED = True


def _resolve_safe(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def discover_images(
    source_dir: Path,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    excluded_paths: Iterable[Path] = (),
    excluded_dir_names: Sequence[str] = DEFAULT_EXCLUDED_DIR_NAMES,
) -> List[Path]:
    """Recursively find all supported image files inside `source_dir`.

    Automatically skips hidden directories (starting with '.'), system folders,
    and any path listed in `excluded_paths` (such as `output_dir` or `reference_path`
    if the user accidentally nested them inside `source_dir`).
    """
    source_root = _resolve_safe(Path(source_dir))
    if not source_root.exists():
        raise FileNotFoundError(f"Папка с фотографиями не найдена: {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"Ожидалась папка с фотографиями, но указан файл: {source_root}")

    ext_set: Set[str] = {ext.lower() for ext in extensions}
    excluded_name_set: Set[str] = {name.lower() for name in excluded_dir_names}
    resolved_excluded: List[Path] = [_resolve_safe(Path(p)) for p in excluded_paths]

    found: List[Path] = []

    for dirpath, dirnames, filenames in os.walk(source_root):
        current_dir = Path(dirpath)
        current_resolved = _resolve_safe(current_dir)

        # Prune excluded subdirectories in-place so os.walk never descends into them
        kept_dirs: List[str] = []
        for dirname in sorted(dirnames):
            lower_name = dirname.lower()
            if dirname.startswith(".") or lower_name in excluded_name_set:
                continue
            candidate_dir = _resolve_safe(current_dir / dirname)
            if any(_is_within(candidate_dir, ex) for ex in resolved_excluded):
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        # Also check current dir in case a symlink or edge case slipped through
        if any(_is_within(current_resolved, ex) for ex in resolved_excluded):
            continue

        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            suffix = Path(filename).suffix.lower()
            if suffix not in ext_set:
                continue
            file_path = current_dir / filename
            file_resolved = _resolve_safe(file_path)
            if any(
                file_resolved == ex or _is_within(file_resolved, ex)
                for ex in resolved_excluded
            ):
                continue
            found.append(file_path)

    found.sort(key=lambda p: p.as_posix())
    return found


def discover_reference_images(
    reference_path: Path,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> List[Path]:
    """Return list of reference photo paths from either a single file or a directory."""
    ref = Path(reference_path)
    if not ref.exists():
        raise FileNotFoundError(
            f"Эталонное фото или папка с эталонными фото не найдена: {ref}"
        )

    ext_set = {ext.lower() for ext in extensions}

    if ref.is_file():
        if ref.suffix.lower() not in ext_set:
            raise ValueError(
                f"Неподдерживаемое расширение эталонного файла: {ref.name}"
            )
        return [ref]

    images = discover_images(ref, extensions=extensions)
    if not images:
        raise ValueError(f"В папке эталонов не найдено изображений: {ref}")
    return images


def load_image_bgr(path: Path, max_image_side: int = 1024):
    """Load an image with EXIF orientation fix and fast downscale, returning BGR uint8 ndarray.

    Uses libjpeg-turbo DCT downscaling via `Image.draft()` for JPEGs and `BILINEAR`
    resampling for remaining downscales (4-8x faster on large phone/camera photos).
    The original file on disk is never modified.
    """
    import numpy as np  # type: ignore
    from PIL import Image, ImageOps  # type: ignore

    _ensure_heif_registered()

    with Image.open(path) as img:
        if max_image_side > 0 and img.format == "JPEG":
            try:
                img.draft("RGB", (max_image_side, max_image_side))
            except Exception:
                pass

        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")

        width, height = img.size
        longest = max(width, height)
        if max_image_side > 0 and longest > max_image_side:
            scale = max_image_side / float(longest)
            new_size: Tuple[int, int] = (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            )
            resampling = getattr(Image, "Resampling", Image).BILINEAR
            img = img.resize(new_size, resampling)

        rgb = np.asarray(img, dtype=np.uint8)
        # Convert RGB -> BGR contiguous array expected by InsightFace / OpenCV
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        return bgr


def get_file_stat(path: Path) -> Tuple[int, int]:
    """Return (file_size_bytes, mtime_ns) for checkpoint change detection."""
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns)
