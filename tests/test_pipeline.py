"""End-to-end tests for FacePhotoPipeline: T4 -> CPU resume, refilter, and notebook syntax."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from photo_finder.config import FinderConfig
from photo_finder.device import RuntimeDeviceInfo
from photo_finder.pipeline import FacePhotoPipeline
from photo_finder.recognizer import DetectedFace, normalize_embedding


class FakeRecognizer:
    """Deterministic in-memory FaceRecognizer keyed by image filename/tag."""

    def __init__(self, face_map: Dict[str, List[DetectedFace]], device: str = "cuda") -> None:
        self._face_map = face_map
        self.calls: List[str] = []
        self._device_info = RuntimeDeviceInfo(
            requested_mode="auto",
            active_device=device,
            gpu_name="Tesla T4" if device == "cuda" else None,
            providers=(
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            ),
            ctx_id=0 if device == "cuda" else -1,
            cpu_threads=2,
        )

    @property
    def device_info(self) -> RuntimeDeviceInfo:
        return self._device_info

    def extract_faces(self, image: str) -> List[DetectedFace]:
        self.calls.append(image)
        return self._face_map.get(image, [])


def _fake_loader(path: Path, _max_side: int) -> str:
    return path.name


class TestPipelineEndToEnd(unittest.TestCase):
    def test_t4_run_then_cpu_resume_then_refilter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "photo"
            ref_dir = root / "photo_reference"
            out_dir = root / "photo_found"
            (source_dir / "2023").mkdir(parents=True)
            (source_dir / "2024").mkdir(parents=True)
            ref_dir.mkdir(parents=True)

            # Create synthetic photo files
            (ref_dir / "ref.jpg").write_bytes(b"ref")
            (source_dir / "2023" / "match_exact.jpg").write_bytes(b"exact")
            (source_dir / "2023" / "group_with_target.jpg").write_bytes(b"group")
            (source_dir / "2024" / "borderline.jpg").write_bytes(b"borderline")
            (source_dir / "2024" / "stranger.jpg").write_bytes(b"stranger")
            (source_dir / "2024" / "landscape.jpg").write_bytes(b"landscape")

            target_emb = normalize_embedding([1.0, 0.0, 0.0, 0.0])
            stranger_emb = normalize_embedding([0.0, 1.0, 0.0, 0.0])
            # Cosine similarity with target_emb = 0.40 / sqrt(0.40^2 + 0.9165^2) ~= 0.40
            borderline_emb = normalize_embedding([0.40, 0.9165, 0.0, 0.0])

            face_map = {
                "ref.jpg": [
                    # Smaller background face + larger main target face
                    DetectedFace(stranger_emb, 0.95, (0, 0, 40, 40)),
                    DetectedFace(target_emb, 0.98, (50, 50, 200, 200)),
                ],
                "match_exact.jpg": [DetectedFace(target_emb, 0.99, (10, 10, 110, 110))],
                "group_with_target.jpg": [
                    DetectedFace(stranger_emb, 0.95, (0, 0, 80, 80)),
                    DetectedFace(target_emb, 0.96, (100, 10, 180, 90)),
                ],
                "borderline.jpg": [DetectedFace(borderline_emb, 0.90, (10, 10, 90, 90))],
                "stranger.jpg": [DetectedFace(stranger_emb, 0.95, (10, 10, 90, 90))],
                "landscape.jpg": [],
            }

            drive_db = out_dir / ".face_finder_state.sqlite"

            # --- Phase 1: Initial scan on Colab T4 GPU ---
            t4_rec = FakeRecognizer(face_map, device="cuda")
            cfg_t4 = FinderConfig(
                source_dir=source_dir,
                reference_path=ref_dir,
                output_dir=out_dir,
                drive_state_db=drive_db,
                local_state_db=root / "t4_ssd.sqlite",
                threshold=0.45,
                sync_every=2,
                prefetch_workers=2,
            )
            stats_t4 = FacePhotoPipeline(
                cfg_t4,
                recognizer=t4_rec,
                image_loader=_fake_loader,
                progress_factory=lambda it, total, desc: it,
            ).run()

            self.assertEqual(stats_t4.total_discovered, 5)
            self.assertEqual(stats_t4.processed_now, 5)
            self.assertEqual(stats_t4.matched, 2)
            self.assertEqual(stats_t4.copied_now, 2)
            self.assertEqual(stats_t4.no_match, 2)
            self.assertEqual(stats_t4.no_face, 1)
            self.assertIn("Профиль времени (на фото):", stats_t4.summary())
            self.assertTrue((out_dir / "match_exact.jpg").exists())
            self.assertTrue((out_dir / "group_with_target.jpg").exists())
            self.assertFalse((out_dir / "borderline.jpg").exists())
            self.assertTrue((out_dir / "matches_report.csv").exists())

            # --- Phase 2: T4 quota expires -> switch to CPU + 1 new photo arrives ---
            (source_dir / "2024" / "new_match.jpg").write_bytes(b"new-match")
            face_map["new_match.jpg"] = [DetectedFace(target_emb, 0.97, (10, 10, 100, 100))]

            cpu_rec = FakeRecognizer(face_map, device="cpu")
            cfg_cpu = FinderConfig(
                source_dir=source_dir,
                reference_path=ref_dir,
                output_dir=out_dir,
                drive_state_db=drive_db,
                local_state_db=root / "cpu_ssd.sqlite",  # Fresh local SSD simulating new Colab VM
                device="cpu",
                threshold=0.45,
                prefetch_workers=0,
            )
            stats_cpu = FacePhotoPipeline(
                cfg_cpu,
                recognizer=cpu_rec,
                image_loader=_fake_loader,
                progress_factory=lambda it, total, desc: it,
            ).run()

            self.assertEqual(stats_cpu.total_discovered, 6)
            self.assertEqual(stats_cpu.skipped_from_cache, 5)
            self.assertEqual(stats_cpu.processed_now, 1)
            self.assertEqual(stats_cpu.matched, 3)
            self.assertEqual(stats_cpu.copied_now, 1)
            self.assertEqual(stats_cpu.already_copied, 2)
            # Only ref.jpg and new_match.jpg were passed to recognizer!
            self.assertEqual(cpu_rec.calls, ["ref.jpg", "new_match.jpg"])
            self.assertTrue((out_dir / "new_match.jpg").exists())

            # --- Phase 3: Instant refilter on CPU with lower threshold (0.38) ---
            refilter_rec = FakeRecognizer(face_map, device="cpu")
            stats_refilter = FacePhotoPipeline(
                cfg_cpu,
                recognizer=refilter_rec,
                image_loader=_fake_loader,
                progress_factory=lambda it, total, desc: it,
            ).refilter_from_cache(new_threshold=0.38)

            self.assertEqual(stats_refilter.matched, 4)
            self.assertEqual(stats_refilter.copied_now, 1)
            self.assertTrue((out_dir / "borderline.jpg").exists())
            # Only ref.jpg was encoded; 0 candidate photos were re-processed!
            self.assertEqual(refilter_rec.calls, ["ref.jpg"])


class TestColabNotebookValidity(unittest.TestCase):
    def test_notebook_json_and_python_cells_valid(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "colab" / "find_photos_by_face.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook at {nb_path}")

        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 6)

        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            try:
                ast.parse(src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in Colab code cell #{idx}: {exc}")


class TestSessionProviderInspection(unittest.TestCase):
    def test_inspect_session_providers(self) -> None:
        from photo_finder.recognizer import InsightFaceRecognizer

        class _DummySession:
            def __init__(self, provs: List[str]) -> None:
                self._provs = provs

            def get_providers(self) -> List[str]:
                return self._provs

        class _DummyModel:
            def __init__(self, provs: List[str]) -> None:
                self.session = _DummySession(provs)

        class _DummyApp:
            models = {
                "detection": _DummyModel(["CUDAExecutionProvider", "CPUExecutionProvider"]),
                "recognition": _DummyModel(["CUDAExecutionProvider", "CPUExecutionProvider"]),
            }

        provs = InsightFaceRecognizer._inspect_session_providers(_DummyApp())
        self.assertEqual(provs["detection"][0], "CUDAExecutionProvider")
        self.assertEqual(provs["recognition"][0], "CUDAExecutionProvider")


if __name__ == "__main__":
    unittest.main()
