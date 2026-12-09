"""Resumable SQLite checkpoint & face embedding cache with atomic Google Drive sync."""

from __future__ import annotations

import array
import logging
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class FileRecord:
    """Stored processing result for one source photo."""

    rel_path: str
    file_size: int
    mtime_ns: int
    status: str  # "matched" | "no_match" | "no_face" | "error"
    best_similarity: float
    num_faces: int
    copied_path: Optional[str] = None
    error_message: Optional[str] = None
    embeddings: Optional[Tuple[Tuple[float, ...], ...]] = None
    processed_at: float = 0.0


def serialize_embeddings(
    embeddings: Optional[Sequence[Sequence[float]]],
) -> Tuple[Optional[bytes], int]:
    """Pack a sequence of equal-length float vectors into compact little-endian float32 bytes."""
    if not embeddings:
        return None, 0

    dim = len(embeddings[0])
    if dim == 0:
        return None, 0

    buf = array.array("f")
    for emb in embeddings:
        if len(emb) != dim:
            raise ValueError(
                f"Все эмбеддинги одного файла должны иметь одинаковую размерность ({dim} vs {len(emb)})"
            )
        buf.extend(float(v) for v in emb)

    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes(), dim


def deserialize_embeddings(
    blob: Optional[bytes],
    dim: int,
) -> Optional[Tuple[Tuple[float, ...], ...]]:
    """Unpack little-endian float32 bytes back into a tuple of embedding tuples."""
    if not blob or dim <= 0:
        return None

    buf = array.array("f")
    buf.frombytes(blob)
    if sys.byteorder != "little":
        buf.byteswap()

    total = len(buf)
    if total == 0 or total % dim != 0:
        return None

    count = total // dim
    return tuple(tuple(buf[i * dim : (i + 1) * dim]) for i in range(count))


class StateStore:
    """SQLite state store for seamless T4 -> CPU resume and fast threshold re-filtering.

    When `drive_backup_path` differs from `local_path` (recommended on Google Colab),
    all SQLite operations run against `local_path` on fast local SSD to avoid Google Drive
    FUSE locking/corruption issues, and `sync_to_drive()` atomically copies snapshots back
    to Google Drive.
    """

    def __init__(
        self,
        local_path: Path,
        model_pack: str,
        det_size: Tuple[int, int] = (640, 640),
        drive_backup_path: Optional[Path] = None,
    ) -> None:
        self.local_path = Path(local_path)
        self.drive_backup_path = Path(drive_backup_path) if drive_backup_path else None
        self.model_pack = model_pack
        self.det_size = det_size

        self.local_path.parent.mkdir(parents=True, exist_ok=True)

        # Restore existing checkpoint from Google Drive to local SSD on startup
        if (
            self.drive_backup_path is not None
            and self.drive_backup_path.resolve() != self.local_path.resolve()
            and self.drive_backup_path.exists()
        ):
            logger.info(
                "Восстанавливаю чекпоинт с Google Диска: %s -> %s",
                self.drive_backup_path,
                self.local_path,
            )
            shutil.copy2(self.drive_backup_path, self.local_path)

        self._conn = sqlite3.connect(str(self.local_path))
        self._conn.execute("PRAGMA journal_mode=DELETE;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._validate_or_init_meta()
        self._dirty_count = 0

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS files (
                rel_path TEXT PRIMARY KEY,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                status TEXT NOT NULL,
                best_similarity REAL NOT NULL,
                num_faces INTEGER NOT NULL,
                copied_path TEXT,
                error_message TEXT,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                embeddings_blob BLOB,
                processed_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def _validate_or_init_meta(self) -> None:
        cur = self._conn.execute("SELECT key, value FROM meta")
        existing = dict(cur.fetchall())

        if "model_pack" in existing and existing["model_pack"] != self.model_pack:
            raise ValueError(
                f"Чекпоинт создан с моделью '{existing['model_pack']}', "
                f"а сейчас указана '{self.model_pack}'. Эмбеддинги разных моделей "
                f"несовместимы. Используйте '{existing['model_pack']}' или укажите "
                "новый файл чекпоинта."
            )

        now_str = str(time.time())
        defaults = {
            "schema_version": SCHEMA_VERSION,
            "model_pack": self.model_pack,
            "det_size": f"{self.det_size[0]}x{self.det_size[1]}",
            "created_at": existing.get("created_at", now_str),
            "updated_at": now_str,
        }
        self._conn.executemany(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            list(defaults.items()),
        )
        self._conn.commit()

    def get(self, rel_path: str) -> Optional[FileRecord]:
        row = self._conn.execute(
            """
            SELECT rel_path, file_size, mtime_ns, status, best_similarity,
                   num_faces, copied_path, error_message, embedding_dim,
                   embeddings_blob, processed_at
            FROM files
            WHERE rel_path = ?
            """,
            (rel_path,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def get_all(self) -> List[FileRecord]:
        rows = self._conn.execute(
            """
            SELECT rel_path, file_size, mtime_ns, status, best_similarity,
                   num_faces, copied_path, error_message, embedding_dim,
                   embeddings_blob, processed_at
            FROM files
            ORDER BY rel_path ASC
            """
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_all_map(self) -> Dict[str, FileRecord]:
        return {rec.rel_path: rec for rec in self.get_all()}

    @staticmethod
    def _row_to_record(row) -> FileRecord:
        return FileRecord(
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

    def upsert(
        self,
        record: FileRecord,
        store_embeddings: bool = True,
        commit: bool = False,
    ) -> None:
        if store_embeddings and record.embeddings:
            blob, dim = serialize_embeddings(record.embeddings)
        else:
            blob, dim = None, 0

        self._conn.execute(
            """
            INSERT OR REPLACE INTO files (
                rel_path, file_size, mtime_ns, status, best_similarity,
                num_faces, copied_path, error_message, embedding_dim,
                embeddings_blob, processed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.rel_path,
                record.file_size,
                record.mtime_ns,
                record.status,
                record.best_similarity,
                record.num_faces,
                record.copied_path,
                record.error_message,
                dim,
                blob,
                record.processed_at or time.time(),
            ),
        )
        self._dirty_count += 1
        if commit:
            self.commit()

    def commit(self) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('updated_at', ?)",
            (str(time.time()),),
        )
        self._conn.commit()

    def sync_to_drive(self, force: bool = False) -> bool:
        """Commit local SQLite and atomically copy it to `drive_backup_path`."""
        if not force and self._dirty_count == 0:
            return False

        self.commit()
        self._dirty_count = 0

        if self.drive_backup_path is None:
            return True

        if self.drive_backup_path.resolve() == self.local_path.resolve():
            return True

        self.drive_backup_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.drive_backup_path.with_name(
            self.drive_backup_path.name + ".tmp"
        )
        shutil.copy2(self.local_path, tmp_path)
        os.replace(tmp_path, self.drive_backup_path)
        return True

    def close(self, sync: bool = True) -> None:
        try:
            if sync:
                self.sync_to_drive(force=True)
            else:
                self.commit()
        finally:
            self._conn.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(sync=True)
