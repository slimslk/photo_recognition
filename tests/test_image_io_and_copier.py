"""Tests for image discovery, exclusion rules, collision-safe copying, and CSV reports."""

import csv
import tempfile
import unittest
from pathlib import Path

from photo_finder.copier import PhotoCopier, write_matches_csv
from photo_finder.image_io import discover_images, discover_reference_images
from photo_finder.state_store import FileRecord


class TestImageDiscovery(unittest.TestCase):
    def test_recursive_discovery_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photo"
            (root / "2023").mkdir(parents=True)
            (root / "2024").mkdir(parents=True)
            (root / ".Trash").mkdir(parents=True)
            (root / "nested_output").mkdir(parents=True)
            (root / "nested_ref").mkdir(parents=True)

            (root / "2023" / "a.JPG").write_bytes(b"img1")
            (root / "2024" / "b.heic").write_bytes(b"img2")
            (root / "2024" / "notes.txt").write_text("not an image")
            (root / ".Trash" / "deleted.jpg").write_bytes(b"trash")
            (root / "nested_output" / "copied.jpg").write_bytes(b"out")
            (root / "nested_ref" / "ref.jpg").write_bytes(b"ref")

            found = discover_images(
                source_dir=root,
                excluded_paths=[root / "nested_output", root / "nested_ref"],
            )
            rels = [p.relative_to(root.resolve()).as_posix() for p in found]
            self.assertEqual(rels, ["2023/a.JPG", "2024/b.heic"])

    def test_reference_single_file_and_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "refs"
            ref_dir.mkdir()
            f1 = ref_dir / "face1.jpg"
            f2 = ref_dir / "face2.png"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")

            self.assertEqual(discover_reference_images(f1), [f1])
            self.assertEqual(len(discover_reference_images(ref_dir)), 2)


class TestPhotoCopier(unittest.TestCase):
    def test_flat_copy_resolves_filename_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "photo"
            out = root / "found"
            (src / "a").mkdir(parents=True)
            (src / "b").mkdir(parents=True)

            f1 = src / "a" / "IMG_001.jpg"
            f2 = src / "b" / "IMG_001.jpg"
            f1.write_bytes(b"photo-from-a")
            f2.write_bytes(b"photo-from-b-longer")

            copier = PhotoCopier(output_dir=out, preserve_structure=False)
            dst1, copied1 = copier.copy(f1, "a/IMG_001.jpg")
            dst2, copied2 = copier.copy(f2, "b/IMG_001.jpg")

            self.assertTrue(copied1)
            self.assertTrue(copied2)
            self.assertNotEqual(dst1, dst2)
            self.assertEqual(dst1.name, "IMG_001.jpg")
            self.assertTrue(dst2.name.startswith("IMG_001__"))
            self.assertEqual(dst1.read_bytes(), b"photo-from-a")
            self.assertEqual(dst2.read_bytes(), b"photo-from-b-longer")

            # Re-copying same file is a no-op (resume safety)
            dst1_again, copied1_again = copier.copy(
                f1, "a/IMG_001.jpg", previous_copied_path=str(dst1)
            )
            self.assertEqual(dst1_again, dst1)
            self.assertFalse(copied1_again)

    def test_preserve_structure_and_csv_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "photo" / "trip" / "pic.jpg"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"hello")
            out = root / "found"

            copier = PhotoCopier(output_dir=out, preserve_structure=True)
            dst, did_copy = copier.copy(src, "trip/pic.jpg")
            self.assertTrue(did_copy)
            self.assertEqual(dst, out / "trip" / "pic.jpg")

            report = write_matches_csv(
                out / "matches_report.csv",
                [
                    FileRecord("b.jpg", 10, 1, "no_match", 0.2, 1),
                    FileRecord("trip/pic.jpg", 5, 1, "matched", 0.85, 1, str(dst)),
                ],
            )
            with report.open("r", encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["rel_path"], "trip/pic.jpg")
            self.assertEqual(rows[0]["status"], "matched")


if __name__ == "__main__":
    unittest.main()
