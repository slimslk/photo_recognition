import csv
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from photo_finder.config import FinderConfig
from photo_finder.device import RuntimeDeviceInfo
from photo_finder.pipeline import FacePhotoPipeline
from photo_finder.recognizer import DetectedFace, normalize_embedding
from photo_finder.renamer import (
    parse_exif_datetime,
    parse_full_date_from_folders,
    parse_full_date_from_text,
    parse_partial_date_from_folders,
    rename_sorted_photos,
    resolve_photo_date,
    sanitize_prefix,
)
from photo_finder.state_store import StateStore


class _StubRecognizer:
    def __init__(self, mapping: Dict[str, List[DetectedFace]]) -> None:
        self._mapping = mapping
        self.device_info = RuntimeDeviceInfo(
            requested_mode="cpu",
            active_device="cpu",
            gpu_name=None,
            providers=["CPUExecutionProvider"],
            ctx_id=-1,
            cpu_threads=2,
            fallback_reason="test stub",
        )

    def extract_faces(self, image_bgr):
        return list(self._mapping.get(str(image_bgr), []))


class TestDateParsing(unittest.TestCase):
    def test_parse_exif_datetime(self) -> None:
        self.assertEqual(
            parse_exif_datetime("2024:07:15 14:30:22"),
            datetime(2024, 7, 15, 14, 30, 22),
        )
        self.assertEqual(
            parse_exif_datetime(b"2023:12:01 09:05:00\x00"),
            datetime(2023, 12, 1, 9, 5, 0),
        )
        self.assertIsNone(parse_exif_datetime("0000:00:00 00:00:00"))
        self.assertIsNone(parse_exif_datetime("not a date"))

    def test_parse_full_date_from_filename_and_avoid_frame_numbers(self) -> None:
        self.assertEqual(
            parse_full_date_from_text("IMG_20240715_143022"),
            datetime(2024, 7, 15, 14, 30, 22),
        )
        self.assertEqual(
            parse_full_date_from_text("WhatsApp Image 2024-07-15 at 14.30.22"),
            datetime(2024, 7, 15, 14, 30, 22),
        )
        self.assertEqual(
            parse_full_date_from_text("15.07.2024_vacation"),
            datetime(2024, 7, 15, 0, 0, 0),
        )
        # Camera frame counters like IMG_1998 must NOT be treated as a date
        self.assertIsNone(parse_full_date_from_text("IMG_1998"))
        self.assertIsNone(parse_full_date_from_text("DSC02024"))

    def test_parse_folder_dates(self) -> None:
        self.assertEqual(
            parse_full_date_from_folders(["2022", "2023_08_14_Turkey"]),
            datetime(2023, 8, 14, 0, 0, 0),
        )
        self.assertEqual(
            parse_full_date_from_folders(["archive", "2024", "07", "15"]),
            datetime(2024, 7, 15, 0, 0, 0),
        )
        self.assertEqual(
            parse_partial_date_from_folders(["archive", "2024", "07"]),
            datetime(2024, 7, 1, 0, 0, 0),
        )
        self.assertEqual(
            parse_partial_date_from_folders(["2021_05_Sea"]),
            datetime(2021, 5, 1, 0, 0, 0),
        )
        self.assertEqual(
            parse_partial_date_from_folders(["Отпуск 2020"]),
            datetime(2020, 1, 1, 0, 0, 0),
        )

    def test_resolve_priority_exif_folder_filename_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "IMG_20220304_112233.jpg"
            p.write_bytes(b"img")
            fixed_ts = datetime(2026, 1, 2, 3, 4, 5).timestamp()
            os.utime(p, (fixed_ts, fixed_ts))

            # 1. EXIF wins over folder, filename, mtime
            res_exif = resolve_photo_date(
                p,
                source_rel_path="2021_05_10_Trip/IMG_20220304_112233.jpg",
                exif_reader=lambda _: datetime(2024, 7, 15, 12, 0, 0),
            )
            self.assertEqual(res_exif.source, "exif")
            self.assertEqual(res_exif.date_prefix, "2024_07_15")

            # 2. Folder full date wins over filename and mtime
            res_folder = resolve_photo_date(
                p,
                source_rel_path="2021_05_10_Trip/IMG_20220304_112233.jpg",
                exif_reader=lambda _: None,
            )
            self.assertEqual(res_folder.source, "folder")
            self.assertEqual(res_folder.date_prefix, "2021_05_10")

            # 3. Filename full date wins over partial year-only folder and mtime
            res_filename = resolve_photo_date(
                p,
                source_rel_path="2022/IMG_20220304_112233.jpg",
                exif_reader=lambda _: None,
            )
            self.assertEqual(res_filename.source, "filename")
            self.assertEqual(res_filename.date_prefix, "2022_03_04")

            # 4. Partial folder date wins over mtime when filename has no date
            p_nodate = Path(tmp) / "IMG_0042.jpg"
            p_nodate.write_bytes(b"img2")
            os.utime(p_nodate, (fixed_ts, fixed_ts))
            res_partial_folder = resolve_photo_date(
                p_nodate,
                source_rel_path="2021_05_Trip/IMG_0042.jpg",
                exif_reader=lambda _: None,
            )
            self.assertEqual(res_partial_folder.source, "folder")
            self.assertEqual(res_partial_folder.date_prefix, "2021_05_01")

            # 5. mtime fallback when nothing else has a date
            res_mtime = resolve_photo_date(
                p_nodate,
                source_rel_path="misc/IMG_0042.jpg",
                exif_reader=lambda _: None,
            )
            self.assertEqual(res_mtime.source, "mtime")
            self.assertEqual(res_mtime.date_prefix, "2026_01_02")

    def test_sanitize_prefix(self) -> None:
        self.assertEqual(sanitize_prefix("photo"), "photo")
        self.assertEqual(sanitize_prefix("  my/photo:set  "), "my_photo_set")
        with self.assertRaises(ValueError):
            sanitize_prefix("   ///  ")


class TestRenamePipelineIntegration(unittest.TestCase):
    def test_end_to_end_rename_updates_checkpoint_and_prevents_duplicates(self) -> None:
        target_vec = normalize_embedding([1.0, 0.0, 0.0, 0.0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "photo"
            ref = root / "ref"
            out = root / "found"
            ref.mkdir()
            (src / "2021_05_10_Trip").mkdir(parents=True)
            (src / "misc").mkdir(parents=True)
            (src / "unsorted").mkdir(parents=True)
            (src / "2020_01_01").mkdir(parents=True)

            ref_file = ref / "ref.jpg"
            ref_file.write_bytes(b"ref")

            # 4 matched photos covering all 4 date sources
            f_folder = src / "2021_05_10_Trip" / "IMG_001.JPG"
            f_filename = src / "misc" / "IMG_20220304_090000.HEIC"
            f_mtime = src / "unsorted" / "random_shot.jpg"
            f_exif = src / "2020_01_01" / "exif_override.jpg"

            f_folder.write_bytes(b"folder-photo-bytes")
            f_filename.write_bytes(b"filename-photo-bytes")
            f_mtime.write_bytes(b"mtime-photo-bytes")
            f_exif.write_bytes(b"exif-photo-bytes")

            mtime_ts = datetime(2023, 6, 7, 8, 9, 10).timestamp()
            os.utime(f_mtime, (mtime_ts, mtime_ts))

            mapping = {
                "ref": [DetectedFace(embedding=target_vec, det_score=0.99, bbox=(0, 0, 100, 100))],
                "folder-photo-bytes": [DetectedFace(embedding=target_vec, det_score=0.98, bbox=(0, 0, 100, 100))],
                "filename-photo-bytes": [DetectedFace(embedding=target_vec, det_score=0.97, bbox=(0, 0, 100, 100))],
                "mtime-photo-bytes": [DetectedFace(embedding=target_vec, det_score=0.96, bbox=(0, 0, 100, 100))],
                "exif-photo-bytes": [DetectedFace(embedding=target_vec, det_score=0.95, bbox=(0, 0, 100, 100))],
            }

            def loader(path: Path, _max_side: int):
                return path.read_bytes().decode("utf-8")

            cfg = FinderConfig(
                source_dir=src,
                reference_path=ref,
                output_dir=out,
                device="cpu",
                prefetch_workers=0,
            )
            pipeline = FacePhotoPipeline(
                config=cfg,
                recognizer=_StubRecognizer(mapping),
                image_loader=loader,
                progress_factory=lambda it, _total, _desc: it,
            )
            run_stats = pipeline.run()
            self.assertEqual(run_stats.copied_now, 4)

            def fake_exif_reader(path: Path) -> Optional[datetime]:
                if path.read_bytes() == b"exif-photo-bytes":
                    return datetime(2024, 7, 15, 14, 0, 0)
                return None

            # 1. Dry-run preview must not rename files or modify checkpoint
            preview = pipeline.rename_copied_photos(
                prefix="photo",
                min_digits=4,
                dry_run=True,
                exif_reader=fake_exif_reader,
            )
            self.assertTrue(preview.dry_run)
            self.assertEqual(preview.total_files, 4)
            self.assertEqual(preview.renamed, 4)
            self.assertEqual(
                preview.by_date_source,
                {"exif": 1, "folder": 1, "filename": 1, "mtime": 1},
            )
            self.assertTrue((out / "IMG_001.JPG").exists())
            self.assertFalse(preview.checkpoint_updated)

            # 2. Real rename
            applied = pipeline.rename_copied_photos(
                prefix="photo",
                min_digits=4,
                dry_run=False,
                exif_reader=fake_exif_reader,
            )
            self.assertEqual(applied.renamed, 4)
            self.assertTrue(applied.checkpoint_updated)
            self.assertIsNotNone(applied.report_path)

            expected_files = {
                "2021_05_10_photo_0001.jpg": b"folder-photo-bytes",
                "2022_03_04_photo_0002.heic": b"filename-photo-bytes",
                "2023_06_07_photo_0003.jpg": b"mtime-photo-bytes",
                "2024_07_15_photo_0004.jpg": b"exif-photo-bytes",
            }
            for fname, content in expected_files.items():
                p = out / fname
                self.assertTrue(p.exists(), f"Expected renamed file missing: {fname}")
                self.assertEqual(p.read_bytes(), content)

            # Verify CSV report reflects new filenames
            with (out / "matches_report.csv").open("r", encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            copied_names = {Path(r["copied_path"]).name for r in rows if r["copied_path"]}
            self.assertEqual(copied_names, set(expected_files.keys()))

            # 3. Re-running pipeline must NOT re-copy duplicates with old names
            rerun_stats = pipeline.run()
            self.assertEqual(rerun_stats.copied_now, 0)
            self.assertEqual(rerun_stats.already_copied, 4)
            actual_images = sorted(
                p.name for p in out.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix != ".csv"
            )
            self.assertEqual(actual_images, sorted(expected_files.keys()))

            # 4. Two-phase rename safety: insert an earlier photo (2019) and re-rename
            f_earlier = src / "2019_01_02" / "first_ever.jpg"
            f_earlier.parent.mkdir(parents=True)
            f_earlier.write_bytes(b"earlier-photo-bytes")
            mapping["earlier-photo-bytes"] = [
                DetectedFace(embedding=target_vec, det_score=0.99, bbox=(0, 0, 100, 100))
            ]

            run_with_new = pipeline.run()
            self.assertEqual(run_with_new.copied_now, 1)

            rerename = pipeline.rename_copied_photos(
                prefix="photo",
                min_digits=4,
                dry_run=False,
                exif_reader=fake_exif_reader,
            )
            self.assertEqual(rerename.total_files, 5)
            self.assertEqual(rerename.renamed, 5)

            shifted_expected = {
                "2019_01_02_photo_0001.jpg": b"earlier-photo-bytes",
                "2021_05_10_photo_0002.jpg": b"folder-photo-bytes",
                "2022_03_04_photo_0003.heic": b"filename-photo-bytes",
                "2023_06_07_photo_0004.jpg": b"mtime-photo-bytes",
                "2024_07_15_photo_0005.jpg": b"exif-photo-bytes",
            }
            for fname, content in shifted_expected.items():
                p = out / fname
                self.assertTrue(p.exists(), f"Missing shifted file: {fname}")
                self.assertEqual(p.read_bytes(), content)

            # 5. Re-running rename with no changes is a no-op (unchanged == 5)
            idempotent = pipeline.rename_copied_photos(
                prefix="photo",
                min_digits=4,
                dry_run=False,
                exif_reader=fake_exif_reader,
            )
            self.assertEqual(idempotent.renamed, 0)
            self.assertEqual(idempotent.unchanged, 5)

    def test_standalone_rename_without_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "standalone"
            out.mkdir()
            a = out / "IMG_20240501_100000.JPG"
            b = out / "IMG_20230115_080000.jpg"
            a.write_bytes(b"aaa")
            b.write_bytes(b"bbb")

            stats = rename_sorted_photos(
                output_dir=out,
                prefix="photo",
                min_digits=4,
                dry_run=False,
                exif_reader=lambda _: None,
            )
            self.assertEqual(stats.total_files, 2)
            self.assertEqual(stats.renamed, 2)
            self.assertFalse(stats.checkpoint_updated)
            self.assertEqual((out / "2023_01_15_photo_0001.jpg").read_bytes(), b"bbb")
            self.assertEqual((out / "2024_05_01_photo_0002.jpg").read_bytes(), b"aaa")


if __name__ == "__main__":
    unittest.main()
