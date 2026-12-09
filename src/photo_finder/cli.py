"""Command-line interface for running Face Photo Finder."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

from .config import FinderConfig
from .pipeline import FacePhotoPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo_finder",
        description="Поиск и копирование фотографий по лицу (Google Colab T4 GPU / CPU).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/content/drive/MyDrive/photo"),
        help="Путь к папке с фотографиями (по умолчанию: /content/drive/MyDrive/photo).",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("/content/drive/MyDrive/photo_reference"),
        help="Путь к эталонному фото или папке с эталонными фото нужного человека.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/content/drive/MyDrive/photo_found"),
        help="Папка, куда копировать найденные фотографии.",
    )
    parser.add_argument(
        "--state-db",
        type=Path,
        default=None,
        help="Путь к файлу чекпоинта SQLite на Google Диске (по умолчанию: <output>/.face_finder_state.sqlite).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Режим вычислений: auto (T4 GPU с автоматическим откатом на CPU), cuda или cpu.",
    )
    parser.add_argument(
        "--model-pack",
        choices=("buffalo_l", "buffalo_s"),
        default="buffalo_l",
        help="Пакет моделей InsightFace (buffalo_l — точнее, buffalo_s — быстрее на CPU).",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Папка для кэширования весов InsightFace (можно указать папку на Google Диске).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.42,
        help="Порог косинусного сходства (0.35..0.50; по умолчанию 0.42).",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=640,
        help="Размер входа детектора лиц (640 — точнее, 480 или 320 — быстрее на CPU).",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=1024,
        help="Максимальная сторона фото в памяти при детекции лиц (оригинал копируется без изменений).",
    )
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=6,
        help="Число потоков предзагрузки фото с Google Диска.",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=250,
        help="Как часто сохранять чекпоинт на Google Диск (в количестве фото).",
    )
    parser.add_argument(
        "--preserve-structure",
        action="store_true",
        help="Сохранять исходную вложенность папок при копировании.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только сканировать и составить CSV-отчёт, не копируя файлы.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Повторно попробовать обработать файлы, ранее завершившиеся с ошибкой.",
    )
    parser.add_argument(
        "--refilter-only",
        action="store_true",
        help="Не сканировать Drive заново — мгновенно пересчитать совпадения по кэшу эмбеддингов.",
    )
    parser.add_argument(
        "--rename-only",
        action="store_true",
        help="Переименовать уже найденные фото в --output по дате: ГГГГ_ММ_ДД_<prefix>_0001.<ext>.",
    )
    parser.add_argument(
        "--rename-prefix",
        type=str,
        default="photo",
        help="Префикс имени при --rename-only (по умолчанию: photo -> 2024_07_15_photo_0001.jpg).",
    )
    parser.add_argument(
        "--rename-digits",
        type=int,
        default=4,
        help="Минимальное число цифр в сквозной нумерации при --rename-only (по умолчанию: 4).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Подробный вывод логов.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    config = FinderConfig(
        source_dir=args.source,
        reference_path=args.reference,
        output_dir=args.output,
        drive_state_db=args.state_db,
        device=args.device,
        model_pack=args.model_pack,
        det_size=(args.det_size, args.det_size),
        model_root=args.model_root,
        threshold=args.threshold,
        max_image_side=args.max_image_side,
        prefetch_workers=args.prefetch_workers,
        sync_every=args.sync_every,
        preserve_structure=args.preserve_structure,
        dry_run=args.dry_run,
        retry_errors=args.retry_errors,
    )

    pipeline = FacePhotoPipeline(config)
    if args.rename_only:
        rename_stats = pipeline.rename_copied_photos(
            prefix=args.rename_prefix,
            min_digits=args.rename_digits,
            dry_run=args.dry_run,
        )
        print("\n" + "=" * 60)
        print(rename_stats.summary(max_examples=20))
        print("=" * 60)
        return 0

    if args.refilter_only:
        stats = pipeline.refilter_from_cache()
    else:
        stats = pipeline.run()

    print("\n" + "=" * 60)
    print(stats.summary())
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
