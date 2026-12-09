"""Chronological photo renaming: YYYY_MM_DD_<prefix>_0001.<ext>.

Date resolution priority:
1. EXIF capture date (DateTimeOriginal / DateTimeDigitized / DateTime), including HEIC/HEIF.
2. Original folder name (nearest parent folder upwards, from checkpoint `rel_path` or disk path).
3. Original file name (from checkpoint `rel_path` or current filename).
4. File modification time (`mtime`).
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .config import DEFAULT_EXCLUDED_DIR_NAMES, DEFAULT_EXTENSIONS
from .copier import write_matches_csv
from .image_io import _ensure_heif_registered, discover_images
from .state_store import FileRecord, StateStore

logger = logging.getLogger(__name__)

ExifDateReader = Callable[[Path], Optional[datetime]]

# EXIF tag IDs
_EXIF_IFD_TAG = 0x8769
_EXIF_DATE_TAGS = (36867, 36868, 306)  # DateTimeOriginal, DateTimeDigitized, DateTime

_MIN_YEAR = 1950
_MAX_YEAR = 2100

# Patterns for full dates in strings (folders or filenames)
# 1) YYYY[-_. /]MM[-_. /]DD with optional time HH[-_.: ]MM[-_.: ]SS or HHMMSS
_RE_YMD_SEP = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})[-_.\s/](?P<m>0?[1-9]|1[0-2])[-_.\s/](?P<d>0?[1-9]|[12]\d|3[01])"
    r"(?:(?:[T_\-\s]|(?:\s+at\s+))(?P<H>[01]\d|2[0-3])[-_.:]?(?P<M>[0-5]\d)(?:[-_.:]?(?P<S>[0-5]\d))?)?"
    r"(?!\d)",
    re.IGNORECASE,
)

# 2) Compact YYYYMMDD with optional _HHMMSS or -HHMMSS
_RE_YMD_COMPACT = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<m>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])"
    r"(?:[-_\sT]?(?P<H>[01]\d|2[0-3])(?P<M>[0-5]\d)(?P<S>[0-5]\d))?"
    r"(?!\d)"
)

# 3) DD[-_. /]MM[-_. /]YYYY (European/Russian style, e.g. 15.07.2024)
_RE_DMY_SEP = re.compile(
    r"(?<!\d)(?P<d>0?[1-9]|[12]\d|3[01])[-_.\s/](?P<m>0?[1-9]|1[0-2])[-_.\s/](?P<y>(?:19|20)\d{2})(?!\d)"
)

# Partial folder patterns (checked only after full date in folder & filename fail)
_RE_YM_SEP = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})[-_.\s/](?P<m>0[1-9]|1[0-2])(?!\d)"
)
_RE_YEAR_ONLY = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})(?!\d)"
)


@dataclass(frozen=True)
class ResolvedDate:
    """Resolved capture timestamp and where it came from."""

    dt: datetime
    source: str  # "exif" | "folder" | "filename" | "mtime"

    @property
    def date_prefix(self) -> str:
        return self.dt.strftime("%Y_%m_%d")


@dataclass(frozen=True)
class RenameItem:
    """Planned or applied rename operation for a single photo."""

    src: Path
    dst: Path
    resolved_date: ResolvedDate
    source_rel_path: Optional[str] = None


@dataclass
class RenameStats:
    """Summary of a chronological rename run (or dry-run preview)."""

    total_files: int = 0
    renamed: int = 0
    unchanged: int = 0
    errors: int = 0
    dry_run: bool = False
    by_date_source: Dict[str, int] = field(
        default_factory=lambda: {"exif": 0, "folder": 0, "filename": 0, "mtime": 0}
    )
    plan: List[RenameItem] = field(default_factory=list)
    checkpoint_updated: bool = False
    report_path: Optional[Path] = None

    def summary(self, max_examples: int = 10) -> str:
        mode = "ПРЕДПРОСМОТР (dry-run, файлы не изменены)" if self.dry_run else "ВЫПОЛНЕНО"
        lines = [
            f"Переименование по дате: {mode}",
            f"Всего фото найдено: {self.total_files}",
            f"Будет переименовано: {self.renamed}" if self.dry_run else f"Переименовано: {self.renamed}",
            f"Уже имеют нужное имя: {self.unchanged} | Ошибок: {self.errors}",
            "Источники дат: "
            f"EXIF={self.by_date_source.get('exif', 0)} | "
            f"папка={self.by_date_source.get('folder', 0)} | "
            f"имя файла={self.by_date_source.get('filename', 0)} | "
            f"дата изменения (mtime)={self.by_date_source.get('mtime', 0)}",
        ]
        if self.checkpoint_updated:
            lines.append("Чекпоинт SQLite обновлён новыми путями (повторный запуск не создаст дубликатов).")
        if self.report_path:
            lines.append(f"Отчёт CSV обновлён: {self.report_path}")

        if self.plan and max_examples > 0:
            lines.append(f"\nПримеры (первые {min(max_examples, len(self.plan))} из {len(self.plan)}):")
            for item in self.plan[:max_examples]:
                arrow = "==" if item.src == item.dst else "->"
                lines.append(
                    f"  {item.src.name} {arrow} {item.dst.name}  [{item.resolved_date.source}]"
                )
        return "\n".join(lines)


def sanitize_prefix(prefix: str) -> str:
    """Clean filename prefix so it cannot contain path separators or illegal chars."""
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", prefix.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("_.")
    if not cleaned:
        raise ValueError("Префикс названия файла не может быть пустым.")
    return cleaned


def _safe_datetime(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> Optional[datetime]:
    if not (_MIN_YEAR <= year <= _MAX_YEAR):
        return None
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def parse_exif_datetime(raw: object) -> Optional[datetime]:
    """Parse EXIF datetime string like '2024:07:15 14:30:22'."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="ignore")
    else:
        text = str(raw)
    text = text.strip().strip("\x00").strip()
    if not text or text.startswith("0000"):
        return None

    m = re.match(
        r"^(?P<y>\d{4})[:\-/](?P<m>\d{1,2})[:\-/](?P<d>\d{1,2})"
        r"(?:[ T](?P<H>\d{1,2}):(?P<M>\d{1,2})(?::(?P<S>\d{1,2}))?)?",
        text,
    )
    if not m:
        return None
    return _safe_datetime(
        year=int(m.group("y")),
        month=int(m.group("m")),
        day=int(m.group("d")),
        hour=int(m.group("H") or 0),
        minute=int(m.group("M") or 0),
        second=int(m.group("S") or 0),
    )


def read_exif_datetime(path: Path) -> Optional[datetime]:
    """Read capture date from image EXIF metadata (supports JPEG, HEIC/HEIF, TIFF, PNG, WebP)."""
    try:
        from PIL import Image  # type: ignore
    except Exception:
        return None

    _ensure_heif_registered()

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None

            # Check Exif SubIFD first (DateTimeOriginal / DateTimeDigitized live here)
            candidates: List[object] = []
            try:
                exif_ifd = exif.get_ifd(_EXIF_IFD_TAG)
                if exif_ifd:
                    for tag in _EXIF_DATE_TAGS:
                        if tag in exif_ifd:
                            candidates.append(exif_ifd[tag])
            except Exception:
                pass

            # Fallback to root IFD tags
            for tag in _EXIF_DATE_TAGS:
                if tag in exif:
                    candidates.append(exif[tag])

            for raw in candidates:
                dt = parse_exif_datetime(raw)
                if dt is not None:
                    return dt
    except Exception as exc:
        logger.debug("Не удалось прочитать EXIF для %s: %s", path, exc)

    return None


def parse_full_date_from_text(text: str) -> Optional[datetime]:
    """Extract a full YYYY-MM-DD (or DD.MM.YYYY / YYYYMMDD) date from a folder or file name."""
    if not text:
        return None

    for pattern in (_RE_YMD_SEP, _RE_YMD_COMPACT):
        for m in pattern.finditer(text):
            dt = _safe_datetime(
                year=int(m.group("y")),
                month=int(m.group("m")),
                day=int(m.group("d")),
                hour=int(m.group("H") or 0),
                minute=int(m.group("M") or 0),
                second=int(m.group("S") or 0),
            )
            if dt is not None:
                return dt

    for m in _RE_DMY_SEP.finditer(text):
        dt = _safe_datetime(
            year=int(m.group("y")),
            month=int(m.group("m")),
            day=int(m.group("d")),
        )
        if dt is not None:
            return dt

    return None


def parse_full_date_from_folders(folder_parts: Sequence[str]) -> Optional[datetime]:
    """Extract full date from folder names (deepest parent first, plus YYYY/MM/DD hierarchy)."""
    if not folder_parts:
        return None

    # 1. Check multi-segment hierarchy YYYY/MM/DD (e.g., 2024/07/15) from deepest end
    if len(folder_parts) >= 3:
        for i in range(len(folder_parts) - 3, -1, -1):
            y_part, m_part, d_part = folder_parts[i], folder_parts[i + 1], folder_parts[i + 2]
            if (
                re.fullmatch(r"(?:19|20)\d{2}", y_part.strip())
                and re.fullmatch(r"0?[1-9]|1[0-2]", m_part.strip())
                and re.fullmatch(r"0?[1-9]|[12]\d|3[01]", d_part.strip())
            ):
                dt = _safe_datetime(int(y_part), int(m_part), int(d_part))
                if dt is not None:
                    return dt

    # 2. Check individual folder names from nearest parent upwards
    for part in reversed(folder_parts):
        dt = parse_full_date_from_text(part)
        if dt is not None:
            return dt

    return None


def parse_partial_date_from_folders(folder_parts: Sequence[str]) -> Optional[datetime]:
    """Fallback for folders containing only YYYY-MM (or YYYY/MM) or YYYY."""
    if not folder_parts:
        return None

    # 1. Multi-segment YYYY/MM
    if len(folder_parts) >= 2:
        for i in range(len(folder_parts) - 2, -1, -1):
            y_part, m_part = folder_parts[i].strip(), folder_parts[i + 1].strip()
            if re.fullmatch(r"(?:19|20)\d{2}", y_part) and re.fullmatch(r"0?[1-9]|1[0-2]", m_part):
                dt = _safe_datetime(int(y_part), int(m_part), 1)
                if dt is not None:
                    return dt

    # 2. Single folder YYYY-MM / YYYY_MM / YYYY.MM
    for part in reversed(folder_parts):
        m = _RE_YM_SEP.search(part)
        if m:
            dt = _safe_datetime(int(m.group("y")), int(m.group("m")), 1)
            if dt is not None:
                return dt

    # 3. Single folder containing a 4-digit year (e.g. '2024', 'Отпуск 2023')
    for part in reversed(folder_parts):
        m = _RE_YEAR_ONLY.search(part)
        if m:
            dt = _safe_datetime(int(m.group("y")), 1, 1)
            if dt is not None:
                return dt

    return None


def resolve_photo_date(
    file_path: Path,
    source_rel_path: Optional[str] = None,
    output_dir: Optional[Path] = None,
    fallback_mtime_ns: Optional[int] = None,
    exif_reader: Optional[ExifDateReader] = None,
) -> ResolvedDate:
    """Resolve photo date following strict priority: EXIF -> folder -> filename -> mtime."""
    reader = exif_reader or read_exif_datetime

    # 1. EXIF capture date
    exif_dt = reader(file_path)
    if exif_dt is not None:
        return ResolvedDate(dt=exif_dt, source="exif")

    # Collect folder names (prefer original source_rel_path folders; also check output_dir subfolder)
    folder_parts: List[str] = []
    if source_rel_path:
        rel_p = Path(source_rel_path)
        folder_parts = list(rel_p.parent.parts)
    elif output_dir is not None:
        try:
            rel_out = file_path.resolve().relative_to(output_dir.resolve())
            folder_parts = list(rel_out.parent.parts)
        except ValueError:
            folder_parts = []

    # Clean '.' from folder parts
    folder_parts = [p for p in folder_parts if p and p != "."]

    # 2. Full date in original folder name
    folder_dt = parse_full_date_from_folders(folder_parts)
    if folder_dt is not None:
        return ResolvedDate(dt=folder_dt, source="folder")

    # 3. Full date in original filename (or current filename)
    candidate_names: List[str] = []
    if source_rel_path:
        candidate_names.append(Path(source_rel_path).stem)
    if file_path.stem not in candidate_names:
        candidate_names.append(file_path.stem)

    for name in candidate_names:
        name_dt = parse_full_date_from_text(name)
        if name_dt is not None:
            return ResolvedDate(dt=name_dt, source="filename")

    # 3b. Partial date in folder name (e.g. '2024_07' or '2024/07' or '2024 Отпуск')
    partial_folder_dt = parse_partial_date_from_folders(folder_parts)
    if partial_folder_dt is not None:
        return ResolvedDate(dt=partial_folder_dt, source="folder")

    # 4. File modification time (mtime)
    if fallback_mtime_ns is not None and fallback_mtime_ns > 0:
        mtime_sec = fallback_mtime_ns / 1_000_000_000.0
    else:
        mtime_sec = file_path.stat().st_mtime
    return ResolvedDate(dt=datetime.fromtimestamp(mtime_sec), source="mtime")


def _match_records_by_copied_path(
    records: Sequence[FileRecord],
    output_dir: Path,
) -> Dict[Path, FileRecord]:
    """Map resolved path inside `output_dir` -> `FileRecord`."""
    out_resolved = output_dir.resolve()
    mapping: Dict[Path, FileRecord] = {}
    for rec in records:
        if not rec.copied_path:
            continue
        p = Path(rec.copied_path)
        if not p.is_absolute():
            p = out_resolved / p
        try:
            p_resolved = p.resolve()
        except OSError:
            p_resolved = p.absolute()
        mapping[p_resolved] = rec
    return mapping


def _resolve_local_db(drive_state_db: Path, local_state_db: Optional[Path]) -> Path:
    if local_state_db is not None:
        return local_state_db
    if str(drive_state_db).startswith("/content/drive/") and Path("/content").is_dir():
        return Path("/content") / f".local_{drive_state_db.name}"
    return drive_state_db


def _apply_two_phase_rename(items: Sequence[RenameItem]) -> int:
    """Safely rename all changed files via temporary names to avoid cyclic/ordering collisions."""
    to_rename: List[RenameItem] = []
    for item in items:
        if item.src == item.dst:
            continue
        to_rename.append(item)

    if not to_rename:
        return 0

    src_set = {item.src.resolve() for item in to_rename}
    # Verify no destination collides with an unrelated file outside this batch
    for item in to_rename:
        if item.dst.exists() and item.dst.resolve() not in src_set:
            raise FileExistsError(
                f"Конфликт при переименовании: целевой файл уже существует и не входит в пакет: {item.dst}"
            )

    batch_id = uuid.uuid4().hex[:8]
    staged: List[Tuple[Path, Path, Path]] = []  # (orig_src, tmp_path, final_dst)

    # Phase 1: src -> unique temporary name in same folder
    try:
        for idx, item in enumerate(to_rename):
            tmp_name = f".rename_tmp_{os.getpid()}_{batch_id}_{idx}{item.src.suffix}"
            tmp_path = item.src.with_name(tmp_name)
            os.rename(item.src, tmp_path)
            staged.append((item.src, tmp_path, item.dst))
    except Exception:
        # Rollback Phase 1 on any error
        for orig_src, tmp_path, _ in reversed(staged):
            if tmp_path.exists() and not orig_src.exists():
                try:
                    os.rename(tmp_path, orig_src)
                except OSError:
                    pass
        raise

    # Phase 2: tmp -> final dst
    renamed_count = 0
    for orig_src, tmp_path, final_dst in staged:
        final_dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(tmp_path, final_dst)
        renamed_count += 1

    return renamed_count


def rename_sorted_photos(
    output_dir: Path,
    prefix: str = "photo",
    min_digits: int = 4,
    lowercase_ext: bool = True,
    dry_run: bool = False,
    drive_state_db: Optional[Path] = None,
    local_state_db: Optional[Path] = None,
    model_pack: str = "buffalo_l",
    write_csv_report: bool = True,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    excluded_dir_names: Sequence[str] = DEFAULT_EXCLUDED_DIR_NAMES,
    exif_reader: Optional[ExifDateReader] = None,
) -> RenameStats:
    """Rename copied photos in `output_dir` chronologically: `YYYY_MM_DD_<prefix>_0001.<ext>`.

    - Extracts date with priority: EXIF -> original folder name -> original filename -> mtime.
    - Sorts photos chronologically and assigns global sequential numbering.
    - Uses safe two-phase renaming so re-running never overwrites existing files.
    - If a SQLite checkpoint (`drive_state_db` or `<output_dir>/.face_finder_state.sqlite`) exists,
      updates `copied_path` in the checkpoint (via local SSD + atomic Drive sync) and refreshes
      `matches_report.csv`, so future scans/refilters stay idempotent.
    """
    out_dir = Path(output_dir)
    if not out_dir.exists() or not out_dir.is_dir():
        raise FileNotFoundError(f"Папка с найденными фото не найдена: {out_dir}")

    clean_prefix = sanitize_prefix(prefix)
    if min_digits < 1:
        raise ValueError(f"min_digits must be >= 1, got {min_digits}")

    stats = RenameStats(dry_run=dry_run)

    # Locate optional SQLite checkpoint
    db_path = Path(drive_state_db) if drive_state_db is not None else (out_dir / ".face_finder_state.sqlite")
    has_checkpoint = db_path.exists()

    records_by_path: Dict[Path, FileRecord] = {}
    store: Optional[StateStore] = None
    if has_checkpoint:
        local_db = _resolve_local_db(db_path, local_state_db)
        if dry_run:
            records_by_path = _match_records_by_copied_path(
                _read_records_readonly(db_path, local_db), out_dir
            )
        else:
            effective_model_pack = _peek_model_pack(db_path, local_db) or model_pack
            store = StateStore(
                local_path=local_db,
                model_pack=effective_model_pack,
                drive_backup_path=db_path,
            )
            records_by_path = _match_records_by_copied_path(store.get_all(), out_dir)

    try:
        files = discover_images(
            source_dir=out_dir,
            extensions=extensions,
            excluded_dir_names=excluded_dir_names,
        )
        stats.total_files = len(files)
        if not files:
            return stats

        entries: List[Tuple[Path, ResolvedDate, Optional[FileRecord]]] = []
        for file_path in files:
            resolved_path = file_path.resolve()
            rec = records_by_path.get(resolved_path)
            try:
                resolved_date = resolve_photo_date(
                    file_path=file_path,
                    source_rel_path=rec.rel_path if rec else None,
                    output_dir=out_dir,
                    fallback_mtime_ns=rec.mtime_ns if rec else None,
                    exif_reader=exif_reader,
                )
                entries.append((file_path, resolved_date, rec))
                stats.by_date_source[resolved_date.source] = (
                    stats.by_date_source.get(resolved_date.source, 0) + 1
                )
            except Exception as exc:
                stats.errors += 1
                logger.warning("Не удалось определить дату для %s: %s", file_path, exc)

        # Sort chronologically: (timestamp, original rel_path or current name)
        entries.sort(
            key=lambda e: (
                e[1].dt,
                e[2].rel_path.lower() if e[2] else e[0].as_posix().lower(),
            )
        )

        digits = max(min_digits, len(str(len(entries))))
        plan: List[RenameItem] = []
        updated_records: List[FileRecord] = []

        out_resolved = out_dir.resolve()
        for idx, (file_path, resolved_date, rec) in enumerate(entries, start=1):
            ext = file_path.suffix.lower() if lowercase_ext else file_path.suffix
            new_name = f"{resolved_date.date_prefix}_{clean_prefix}_{idx:0{digits}d}{ext}"
            dst_path = file_path.with_name(new_name)
            try:
                rel_in_out = dst_path.resolve().relative_to(out_resolved)
            except ValueError:
                rel_in_out = dst_path.relative_to(out_resolved)
            stored_dst = out_dir / rel_in_out

            item = RenameItem(
                src=file_path,
                dst=dst_path,
                resolved_date=resolved_date,
                source_rel_path=rec.rel_path if rec else None,
            )
            plan.append(item)

            if file_path == dst_path:
                stats.unchanged += 1
            else:
                if dry_run:
                    stats.renamed += 1

            if rec is not None and str(stored_dst) != rec.copied_path:
                updated_records.append(
                    FileRecord(
                        rel_path=rec.rel_path,
                        file_size=rec.file_size,
                        mtime_ns=rec.mtime_ns,
                        status=rec.status,
                        best_similarity=rec.best_similarity,
                        num_faces=rec.num_faces,
                        copied_path=str(stored_dst),
                        error_message=rec.error_message,
                        embeddings=rec.embeddings,
                        processed_at=rec.processed_at,
                    )
                )

        stats.plan = plan

        if not dry_run:
            stats.renamed = _apply_two_phase_rename(plan)

            if store is not None and updated_records:
                for updated in updated_records:
                    store.upsert(updated, store_embeddings=bool(updated.embeddings))
                store.sync_to_drive(force=True)
                stats.checkpoint_updated = True

                if write_csv_report:
                    report_path = out_dir / "matches_report.csv"
                    write_matches_csv(report_path, store.get_all())
                    stats.report_path = report_path
    finally:
        if store is not None:
            store.close(sync=not dry_run)

    return stats


def _read_records_readonly(db_path: Path, local_db: Path) -> List[FileRecord]:
    """Read FileRecord rows without modifying `db_path` (safe for Drive FUSE and dry-run)."""
    import shutil
    import sqlite3

    from .state_store import deserialize_embeddings

    read_path = db_path
    if db_path.resolve() != local_db.resolve():
        local_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(db_path, local_db)
        read_path = local_db

    conn = sqlite3.connect(str(read_path))
    try:
        rows = conn.execute(
            """
            SELECT rel_path, file_size, mtime_ns, status, best_similarity,
                   num_faces, copied_path, error_message, embedding_dim,
                   embeddings_blob, processed_at
            FROM files
            ORDER BY rel_path ASC
            """
        ).fetchall()
        return [
            FileRecord(
                rel_path=row[0],
                file_size=int(row[1]),
                mtime_ns=int(row[2]),
                status=row[3],
                best_similarity=float(row[4]),
                num_faces=int(row[5]),
                copied_path=row[6],
                error_message=row[7],
                embeddings=deserialize_embeddings(row[9], int(row[8])),
                processed_at=float(row[10]),
            )
            for row in rows
        ]
    finally:
        conn.close()


def _peek_model_pack(db_path: Path, local_db: Path) -> Optional[str]:
    """Read `model_pack` from an existing SQLite checkpoint via local copy (FUSE-safe)."""
    import shutil
    import sqlite3

    read_path = db_path
    if db_path.resolve() != local_db.resolve():
        local_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(db_path, local_db)
        read_path = local_db

    try:
        conn = sqlite3.connect(str(read_path))
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'model_pack'").fetchone()
            return str(row[0]) if row else None
        finally:
            conn.close()
    except Exception:
        return None
