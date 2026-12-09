"""Collision-safe photo copying and CSV report export."""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from .state_store import FileRecord


def short_rel_hash(rel_path: str) -> str:
    """Deterministic 8-character hash of a normalized POSIX relative path."""
    return hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:8]


class PhotoCopier:
    """Copies matched photos to `output_dir` without overwriting unrelated files."""

    def __init__(
        self,
        output_dir: Path,
        preserve_structure: bool = False,
        dry_run: bool = False,
        existing_claims: Optional[Dict[str, str]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.preserve_structure = preserve_structure
        self.dry_run = dry_run
        # Map normalized destination key (relative to output_dir, lowercase) -> source rel_path
        self._claimed_by_dst: Dict[str, str] = {}
        if existing_claims:
            for dst_rel, src_rel in existing_claims.items():
                self._claimed_by_dst[dst_rel.lower()] = src_rel

    def resolve_destination(
        self,
        source_file: Path,
        rel_path: str,
        previous_copied_path: Optional[str] = None,
    ) -> Path:
        """Compute deterministic, collision-safe destination path inside `output_dir`."""
        rel_posix = Path(rel_path).as_posix()

        if previous_copied_path:
            prev_path = Path(previous_copied_path)
            if not prev_path.is_absolute():
                prev_path = self.output_dir / prev_path
            try:
                prev_rel = prev_path.relative_to(self.output_dir).as_posix()
                owner = self._claimed_by_dst.get(prev_rel.lower())
                if owner is None or owner == rel_posix:
                    self._claimed_by_dst[prev_rel.lower()] = rel_posix
                    return prev_path
            except ValueError:
                pass

        if self.preserve_structure:
            dst_rel = rel_posix
            self._claimed_by_dst[dst_rel.lower()] = rel_posix
            return self.output_dir / rel_posix

        base_name = source_file.name
        base_key = base_name.lower()
        existing_owner = self._claimed_by_dst.get(base_key)
        candidate = self.output_dir / base_name

        needs_disambiguation = False
        if existing_owner is not None and existing_owner != rel_posix:
            needs_disambiguation = True
        elif existing_owner is None and candidate.exists():
            # Unknown file already exists on disk; avoid overwriting if size differs
            try:
                if candidate.stat().st_size != source_file.stat().st_size:
                    needs_disambiguation = True
            except OSError:
                needs_disambiguation = True

        if not needs_disambiguation:
            self._claimed_by_dst[base_key] = rel_posix
            return candidate

        hashed_name = f"{source_file.stem}__{short_rel_hash(rel_posix)}{source_file.suffix}"
        self._claimed_by_dst[hashed_name.lower()] = rel_posix
        return self.output_dir / hashed_name

    def copy(
        self,
        source_file: Path,
        rel_path: str,
        previous_copied_path: Optional[str] = None,
    ) -> Tuple[Path, bool]:
        """Copy `source_file` into `output_dir`.

        Returns `(destination_path, did_copy)`. If `destination_path` already exists
        with the exact same size (e.g., on resume) or `dry_run=True`, returns `did_copy=False`.
        """
        dst = self.resolve_destination(
            source_file=source_file,
            rel_path=rel_path,
            previous_copied_path=previous_copied_path,
        )

        if self.dry_run:
            return dst, False

        src_size = source_file.stat().st_size
        if dst.exists():
            try:
                if dst.stat().st_size == src_size:
                    return dst, False
            except OSError:
                pass

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".tmp_{dst.name}_{os.getpid()}")
        try:
            shutil.copy2(source_file, tmp_dst)
            os.replace(tmp_dst, dst)
        except Exception:
            if tmp_dst.exists():
                try:
                    tmp_dst.unlink()
                except OSError:
                    pass
            raise

        return dst, True


def write_matches_csv(report_path: Path, records: Iterable[FileRecord]) -> Path:
    """Write a UTF-8-BOM CSV report sorted by best_similarity descending."""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_records = sorted(
        records,
        key=lambda r: (r.status != "matched", -r.best_similarity, r.rel_path),
    )

    with report_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rel_path",
                "status",
                "best_similarity",
                "num_faces",
                "copied_path",
                "error_message",
            ]
        )
        for rec in sorted_records:
            writer.writerow(
                [
                    rec.rel_path,
                    rec.status,
                    f"{rec.best_similarity:.4f}",
                    rec.num_faces,
                    rec.copied_path or "",
                    rec.error_message or "",
                ]
            )

    return report_path
