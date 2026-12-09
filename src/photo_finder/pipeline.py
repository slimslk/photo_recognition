"""Main orchestration pipeline: scan, resume (T4 -> CPU), match, copy, and refilter."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .config import FinderConfig
from .copier import PhotoCopier, write_matches_csv
from .image_io import (
    discover_images,
    discover_reference_images,
    get_file_stat,
    load_image_bgr,
)
from .recognizer import (
    DetectedFace,
    FaceRecognizer,
    InsightFaceRecognizer,
    best_match_similarity,
)
from .renamer import ExifDateReader, RenameStats, rename_sorted_photos
from .state_store import FileRecord, StateStore

logger = logging.getLogger(__name__)

ImageLoader = Callable[[Path, int], Any]
ProgressFactory = Callable[[Iterable[Any], int, str], Iterable[Any]]


@dataclass
class PipelineStats:
    """Summary statistics returned after a scan or refilter run."""

    total_discovered: int = 0
    skipped_from_cache: int = 0
    processed_now: int = 0
    matched: int = 0
    copied_now: int = 0
    already_copied: int = 0
    no_match: int = 0
    no_face: int = 0
    errors: int = 0
    elapsed_seconds: float = 0.0
    load_wait_seconds: float = 0.0
    infer_seconds: float = 0.0
    copy_seconds: float = 0.0
    sync_seconds: float = 0.0
    active_device: str = "unknown"
    report_path: Optional[Path] = None

    def summary(self) -> str:
        speed = (
            self.processed_now / self.elapsed_seconds
            if self.elapsed_seconds > 0 and self.processed_now > 0
            else 0.0
        )
        lines = [
            f"Устройство: {self.active_device}",
            f"Всего фото найдено: {self.total_discovered}",
            f"Пропущено из чекпоинта (кэша): {self.skipped_from_cache}",
            f"Обработано в этом запуске: {self.processed_now} ({speed:.2f} фото/сек)",
            f"Совпадений найдено: {self.matched} (скопировано сейчас: {self.copied_now}, уже были: {self.already_copied})",
            f"Без совпадения: {self.no_match} | Без лиц: {self.no_face} | Ошибок: {self.errors}",
            f"Время выполнения: {self.elapsed_seconds:.1f} сек",
        ]
        if self.processed_now > 0:
            n = float(self.processed_now)
            lines.append(
                "Профиль времени (на фото): "
                f"ожидание I/O={self.load_wait_seconds / n * 1000:.0f}мс | "
                f"нейросеть={self.infer_seconds / n * 1000:.0f}мс | "
                f"копирование={self.copy_seconds / n * 1000:.0f}мс | "
                f"синхр. БД={self.sync_seconds / n * 1000:.0f}мс"
            )
        if self.report_path:
            lines.append(f"Отчёт CSV: {self.report_path}")
        return "\n".join(lines)


def _default_progress(iterable: Iterable[Any], total: int, desc: str) -> Iterable[Any]:
    try:
        from tqdm.auto import tqdm  # type: ignore

        return tqdm(iterable, total=total, desc=desc, unit="img")
    except Exception:
        return iterable


def _resolve_local_state_db(config: FinderConfig) -> Path:
    """Pick a fast local SQLite path on Colab (/content) to avoid Drive FUSE locks."""
    if config.local_state_db is not None:
        return config.local_state_db

    drive_db = config.drive_state_db
    assert drive_db is not None

    # Detect Google Colab Google Drive mount
    if str(drive_db).startswith("/content/drive/") and Path("/content").is_dir():
        return Path("/content") / f".local_{drive_db.name}"

    return drive_db


def _seed_existing_claims(
    records: Dict[str, FileRecord],
    output_dir: Path,
) -> Dict[str, str]:
    claims: Dict[str, str] = {}
    for rec in records.values():
        if not rec.copied_path:
            continue
        p = Path(rec.copied_path)
        try:
            rel_dst = p.relative_to(output_dir).as_posix() if p.is_absolute() else p.as_posix()
            claims[rel_dst] = rec.rel_path
        except ValueError:
            continue
    return claims


class FacePhotoPipeline:
    """Coordinates reference extraction, resumable scanning, copying, and cache re-filtering."""

    def __init__(
        self,
        config: FinderConfig,
        recognizer: Optional[FaceRecognizer] = None,
        image_loader: Optional[ImageLoader] = None,
        progress_factory: Optional[ProgressFactory] = None,
    ) -> None:
        self.config = config
        self._recognizer = recognizer
        self._image_loader = image_loader or load_image_bgr
        self._progress_factory = progress_factory or _default_progress

    def _get_recognizer(self) -> FaceRecognizer:
        if self._recognizer is None:
            self._recognizer = InsightFaceRecognizer(
                model_pack=self.config.model_pack,
                device=self.config.device,
                det_size=self.config.det_size,
                model_root=self.config.model_root,
            )
        return self._recognizer

    def _filter_faces(self, faces: Sequence[DetectedFace]) -> List[DetectedFace]:
        return [
            face
            for face in faces
            if face.det_score >= self.config.min_det_score
            and face.min_side >= self.config.min_face_size
        ]

    def load_reference_embeddings(
        self,
        recognizer: Optional[FaceRecognizer] = None,
    ) -> List[Tuple[float, ...]]:
        """Extract normalized face embeddings from 1 or more reference photos."""
        rec = recognizer or self._get_recognizer()
        ref_files = discover_reference_images(
            self.config.reference_path,
            extensions=self.config.extensions,
        )

        ref_embeddings: List[Tuple[float, ...]] = []
        for ref_file in ref_files:
            try:
                img = self._image_loader(ref_file, self.config.max_image_side)
                faces = self._filter_faces(rec.extract_faces(img))
            except Exception as exc:
                logger.warning("Не удалось прочитать эталонное фото %s: %s", ref_file, exc)
                continue

            if not faces:
                logger.warning("На эталонном фото %s лицо не обнаружено — пропускаю.", ref_file)
                continue

            if len(faces) > 1:
                if self.config.strict_reference_single_face:
                    raise ValueError(
                        f"На эталонном фото {ref_file} найдено несколько лиц ({len(faces)}). "
                        "Используйте фото с одним человеком или отключите strict_reference_single_face."
                    )
                logger.warning(
                    "На эталонном фото %s найдено %d лиц — выбираю самое крупное.",
                    ref_file,
                    len(faces),
                )
                chosen = max(faces, key=lambda f: f.area)
            else:
                chosen = faces[0]

            ref_embeddings.append(chosen.embedding)

        if not ref_embeddings:
            raise ValueError(
                f"Не удалось извлечь ни одного эталонного лица из {self.config.reference_path}. "
                "Проверьте качество и расположение эталонных фотографий."
            )

        logger.info("Загружено эталонных лиц: %d (из %d файлов)", len(ref_embeddings), len(ref_files))
        return ref_embeddings

    def _iter_prefetched(
        self,
        items: Sequence[Tuple[Path, str, int, int, Optional[FileRecord]]],
    ) -> Iterator[
        Tuple[Path, str, int, int, Optional[FileRecord], Any, Optional[Exception], float]
    ]:
        """Yield loaded images using a bounded thread pool to overlap Drive I/O with inference."""
        workers = self.config.prefetch_workers
        if workers <= 0 or len(items) <= 1:
            for path, rel_path, size, mtime, prev in items:
                t0 = time.monotonic()
                try:
                    img = self._image_loader(path, self.config.max_image_side)
                    yield path, rel_path, size, mtime, prev, img, None, time.monotonic() - t0
                except Exception as exc:
                    yield path, rel_path, size, mtime, prev, None, exc, time.monotonic() - t0
            return

        queue_limit = max(workers, self.config.prefetch_queue_size)
        pending: List[Tuple[Tuple[Path, str, int, int, Optional[FileRecord]], Future[Any]]] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            item_iter = iter(items)

            # Prime the bounded queue
            for _ in range(queue_limit):
                try:
                    item = next(item_iter)
                except StopIteration:
                    break
                fut = pool.submit(self._image_loader, item[0], self.config.max_image_side)
                pending.append((item, fut))

            while pending:
                item, fut = pending.pop(0)
                # Keep the queue topped up before blocking on current future
                try:
                    nxt = next(item_iter)
                    pending.append(
                        (nxt, pool.submit(self._image_loader, nxt[0], self.config.max_image_side))
                    )
                except StopIteration:
                    pass

                path, rel_path, size, mtime, prev = item
                t0 = time.monotonic()
                try:
                    img = fut.result()
                    yield path, rel_path, size, mtime, prev, img, None, time.monotonic() - t0
                except Exception as exc:
                    yield path, rel_path, size, mtime, prev, None, exc, time.monotonic() - t0

    def _open_store(self) -> StateStore:
        local_db = _resolve_local_state_db(self.config)
        return StateStore(
            local_path=local_db,
            model_pack=self.config.model_pack,
            det_size=self.config.det_size,
            drive_backup_path=self.config.drive_state_db,
        )

    def _discover_candidates(self) -> List[Path]:
        excluded = [self.config.output_dir, self.config.reference_path]
        if self.config.drive_state_db is not None:
            excluded.append(self.config.drive_state_db)
        return discover_images(
            source_dir=self.config.source_dir,
            extensions=self.config.extensions,
            excluded_paths=excluded,
            excluded_dir_names=self.config.excluded_dir_names,
        )

    def run(self) -> PipelineStats:
        """Run full resumable scan -> match -> copy workflow."""
        start_time = time.monotonic()
        stats = PipelineStats()

        recognizer = self._get_recognizer()
        stats.active_device = recognizer.device_info.summary()
        logger.info("Запуск пайплайна | %s", stats.active_device)

        ref_embeddings = self.load_reference_embeddings(recognizer)
        candidates = self._discover_candidates()
        stats.total_discovered = len(candidates)

        if not self.config.dry_run:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)

        source_root = self.config.source_dir.resolve()

        with self._open_store() as store:
            cached_map = store.get_all_map()
            copier = PhotoCopier(
                output_dir=self.config.output_dir,
                preserve_structure=self.config.preserve_structure,
                dry_run=self.config.dry_run,
                existing_claims=_seed_existing_claims(cached_map, self.config.output_dir),
            )

            to_process: List[Tuple[Path, str, int, int, Optional[FileRecord]]] = []

            for path in candidates:
                rel_path = path.resolve().relative_to(source_root).as_posix()
                try:
                    file_size, mtime_ns = get_file_stat(path)
                except OSError as exc:
                    stats.errors += 1
                    logger.warning("Не удалось получить stat для %s: %s", path, exc)
                    continue

                prev = cached_map.get(rel_path)
                is_unchanged = (
                    prev is not None
                    and prev.file_size == file_size
                    and prev.mtime_ns == mtime_ns
                )
                can_skip = is_unchanged and (
                    prev.status != "error" or not self.config.retry_errors
                )

                if can_skip and prev is not None:
                    stats.skipped_from_cache += 1
                    self._handle_cached_record(
                        path=path,
                        prev=prev,
                        ref_embeddings=ref_embeddings,
                        copier=copier,
                        store=store,
                        stats=stats,
                    )
                else:
                    to_process.append((path, rel_path, file_size, mtime_ns, prev))

            # Sync any cache re-evaluations before heavy inference
            store.sync_to_drive(force=False)

            processed_since_sync = 0
            try:
                stream = self._iter_prefetched(to_process)
                wrapped = self._progress_factory(
                    stream,
                    len(to_process),
                    f"Сканирование ({recognizer.device_info.active_device.upper()})",
                )
                for path, rel_path, file_size, mtime_ns, prev, img, load_err, load_wait in wrapped:
                    stats.processed_now += 1
                    stats.load_wait_seconds += load_wait
                    processed_since_sync += 1

                    if load_err is not None:
                        stats.errors += 1
                        rec = FileRecord(
                            rel_path=rel_path,
                            file_size=file_size,
                            mtime_ns=mtime_ns,
                            status="error",
                            best_similarity=-1.0,
                            num_faces=0,
                            copied_path=prev.copied_path if prev else None,
                            error_message=f"load_error: {load_err}",
                            embeddings=None,
                            processed_at=time.time(),
                        )
                        store.upsert(rec, store_embeddings=False)
                    else:
                        rec = self._process_loaded_image(
                            path=path,
                            rel_path=rel_path,
                            file_size=file_size,
                            mtime_ns=mtime_ns,
                            prev=prev,
                            img=img,
                            recognizer=recognizer,
                            ref_embeddings=ref_embeddings,
                            copier=copier,
                            stats=stats,
                        )
                        store.upsert(rec, store_embeddings=self.config.store_embeddings)

                    if processed_since_sync >= self.config.sync_every:
                        t_sync = time.monotonic()
                        store.sync_to_drive(force=True)
                        stats.sync_seconds += time.monotonic() - t_sync
                        processed_since_sync = 0
            except KeyboardInterrupt:
                logger.warning("Прервано пользователем! Сохраняю чекпоинт на Google Диск...")
                t_sync = time.monotonic()
                store.sync_to_drive(force=True)
                stats.sync_seconds += time.monotonic() - t_sync
                raise
            finally:
                t_sync = time.monotonic()
                store.sync_to_drive(force=True)
                stats.sync_seconds += time.monotonic() - t_sync

            if self.config.write_csv_report:
                report_path = self.config.output_dir / "matches_report.csv"
                write_matches_csv(report_path, store.get_all())
                stats.report_path = report_path

        stats.elapsed_seconds = time.monotonic() - start_time
        return stats

    def _handle_cached_record(
        self,
        path: Path,
        prev: FileRecord,
        ref_embeddings: Sequence[Tuple[float, ...]],
        copier: PhotoCopier,
        store: StateStore,
        stats: PipelineStats,
    ) -> None:
        """Re-evaluate cached embeddings (if present) and ensure matched files are copied."""
        updated_record = prev

        if prev.status == "error":
            stats.errors += 1
            return

        if prev.embeddings:
            sim = best_match_similarity(prev.embeddings, ref_embeddings)
            new_status = "matched" if sim >= self.config.threshold else "no_match"
            if new_status != prev.status or abs(sim - prev.best_similarity) > 1e-4:
                updated_record = FileRecord(
                    rel_path=prev.rel_path,
                    file_size=prev.file_size,
                    mtime_ns=prev.mtime_ns,
                    status=new_status,
                    best_similarity=sim,
                    num_faces=prev.num_faces,
                    copied_path=prev.copied_path,
                    error_message=None,
                    embeddings=prev.embeddings,
                    processed_at=prev.processed_at,
                )

        if updated_record.status == "matched":
            stats.matched += 1
            dst, did_copy = copier.copy(
                source_file=path,
                rel_path=updated_record.rel_path,
                previous_copied_path=updated_record.copied_path,
            )
            if did_copy:
                stats.copied_now += 1
            else:
                stats.already_copied += 1

            copied_str = str(dst) if not self.config.dry_run else updated_record.copied_path
            if updated_record is not prev or copied_str != prev.copied_path:
                updated_record = FileRecord(
                    rel_path=updated_record.rel_path,
                    file_size=updated_record.file_size,
                    mtime_ns=updated_record.mtime_ns,
                    status=updated_record.status,
                    best_similarity=updated_record.best_similarity,
                    num_faces=updated_record.num_faces,
                    copied_path=copied_str,
                    error_message=None,
                    embeddings=updated_record.embeddings,
                    processed_at=updated_record.processed_at,
                )
                store.upsert(updated_record, store_embeddings=self.config.store_embeddings)
        elif updated_record.status == "no_face":
            stats.no_face += 1
        else:
            stats.no_match += 1
            if updated_record is not prev:
                store.upsert(updated_record, store_embeddings=self.config.store_embeddings)

    def _process_loaded_image(
        self,
        path: Path,
        rel_path: str,
        file_size: int,
        mtime_ns: int,
        prev: Optional[FileRecord],
        img: Any,
        recognizer: FaceRecognizer,
        ref_embeddings: Sequence[Tuple[float, ...]],
        copier: PhotoCopier,
        stats: PipelineStats,
    ) -> FileRecord:
        t_infer = time.monotonic()
        try:
            faces = self._filter_faces(recognizer.extract_faces(img))
        except Exception as exc:
            stats.infer_seconds += time.monotonic() - t_infer
            stats.errors += 1
            return FileRecord(
                rel_path=rel_path,
                file_size=file_size,
                mtime_ns=mtime_ns,
                status="error",
                best_similarity=-1.0,
                num_faces=0,
                copied_path=prev.copied_path if prev else None,
                error_message=f"inference_error: {exc}",
                embeddings=None,
                processed_at=time.time(),
            )
        stats.infer_seconds += time.monotonic() - t_infer

        if not faces:
            stats.no_face += 1
            return FileRecord(
                rel_path=rel_path,
                file_size=file_size,
                mtime_ns=mtime_ns,
                status="no_face",
                best_similarity=-1.0,
                num_faces=0,
                copied_path=None,
                error_message=None,
                embeddings=None,
                processed_at=time.time(),
            )

        face_embeddings = tuple(f.embedding for f in faces)
        best_sim = best_match_similarity(face_embeddings, ref_embeddings)

        if best_sim >= self.config.threshold:
            stats.matched += 1
            t_copy = time.monotonic()
            dst, did_copy = copier.copy(
                source_file=path,
                rel_path=rel_path,
                previous_copied_path=prev.copied_path if prev else None,
            )
            stats.copy_seconds += time.monotonic() - t_copy
            if did_copy:
                stats.copied_now += 1
            else:
                stats.already_copied += 1

            return FileRecord(
                rel_path=rel_path,
                file_size=file_size,
                mtime_ns=mtime_ns,
                status="matched",
                best_similarity=best_sim,
                num_faces=len(faces),
                copied_path=str(dst) if not self.config.dry_run else None,
                error_message=None,
                embeddings=face_embeddings,
                processed_at=time.time(),
            )

        stats.no_match += 1
        return FileRecord(
            rel_path=rel_path,
            file_size=file_size,
            mtime_ns=mtime_ns,
            status="no_match",
            best_similarity=best_sim,
            num_faces=len(faces),
            copied_path=None,
            error_message=None,
            embeddings=face_embeddings,
            processed_at=time.time(),
        )

    def refilter_from_cache(self, new_threshold: Optional[float] = None) -> PipelineStats:
        """Re-evaluate all cached face embeddings against a new threshold/references on CPU in seconds.

        Does NOT re-run face detection on already scanned Drive images.
        """
        start_time = time.monotonic()
        if new_threshold is not None:
            if not (0.0 < new_threshold < 1.0):
                raise ValueError(f"threshold must be in (0, 1), got {new_threshold}")
            self.config.threshold = new_threshold

        stats = PipelineStats()
        recognizer = self._get_recognizer()
        stats.active_device = f"{recognizer.device_info.summary()} [refilter-from-cache]"

        ref_embeddings = self.load_reference_embeddings(recognizer)
        if not self.config.dry_run:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)

        source_root = self.config.source_dir.resolve()

        with self._open_store() as store:
            cached_map = store.get_all_map()
            stats.total_discovered = len(cached_map)
            copier = PhotoCopier(
                output_dir=self.config.output_dir,
                preserve_structure=self.config.preserve_structure,
                dry_run=self.config.dry_run,
                existing_claims=_seed_existing_claims(cached_map, self.config.output_dir),
            )

            for rec in cached_map.values():
                stats.skipped_from_cache += 1
                src_path = source_root / rec.rel_path
                if not src_path.exists():
                    continue
                self._handle_cached_record(
                    path=src_path,
                    prev=rec,
                    ref_embeddings=ref_embeddings,
                    copier=copier,
                    store=store,
                    stats=stats,
                )

            store.sync_to_drive(force=True)
            if self.config.write_csv_report:
                report_path = self.config.output_dir / "matches_report.csv"
                write_matches_csv(report_path, store.get_all())
                stats.report_path = report_path

        stats.elapsed_seconds = time.monotonic() - start_time
        return stats

    def rename_copied_photos(
        self,
        prefix: str = "photo",
        min_digits: int = 4,
        lowercase_ext: bool = True,
        dry_run: Optional[bool] = None,
        exif_reader: Optional[ExifDateReader] = None,
    ) -> RenameStats:
        """Chronologically rename copied photos in `output_dir`: `YYYY_MM_DD_<prefix>_0001.<ext>`."""
        effective_dry_run = self.config.dry_run if dry_run is None else dry_run
        return rename_sorted_photos(
            output_dir=self.config.output_dir,
            prefix=prefix,
            min_digits=min_digits,
            lowercase_ext=lowercase_ext,
            dry_run=effective_dry_run,
            drive_state_db=self.config.drive_state_db,
            local_state_db=self.config.local_state_db,
            model_pack=self.config.model_pack,
            write_csv_report=self.config.write_csv_report,
            extensions=self.config.extensions,
            excluded_dir_names=self.config.excluded_dir_names,
            exif_reader=exif_reader,
        )
