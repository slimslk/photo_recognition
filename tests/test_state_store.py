"""Tests for SQLite checkpoint StateStore, embedding serialization, and Drive sync."""

import tempfile
import unittest
from pathlib import Path

from photo_finder.state_store import (
    FileRecord,
    StateStore,
    deserialize_embeddings,
    serialize_embeddings,
)


class TestStateStore(unittest.TestCase):
    def test_embedding_roundtrip(self) -> None:
        embs = (
            (0.1, -0.25, 0.5, 0.75),
            (-0.9, 0.0, 0.33, 0.12),
        )
        blob, dim = serialize_embeddings(embs)
        self.assertEqual(dim, 4)
        self.assertIsNotNone(blob)

        restored = deserialize_embeddings(blob, dim)
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(len(restored), 2)
        for orig_vec, rest_vec in zip(embs, restored):
            for a, b in zip(orig_vec, rest_vec):
                self.assertAlmostEqual(a, b, places=5)

    def test_sync_to_drive_and_restore_in_new_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_db = root / "drive" / ".face_finder_state.sqlite"
            t4_local_db = root / "t4_local" / "state.sqlite"
            cpu_local_db = root / "cpu_local" / "state.sqlite"

            # Session 1 (T4 runtime) writes & syncs to Drive
            with StateStore(
                local_path=t4_local_db,
                model_pack="buffalo_l",
                drive_backup_path=drive_db,
            ) as store:
                store.upsert(
                    FileRecord(
                        rel_path="2024/img1.jpg",
                        file_size=1234,
                        mtime_ns=99999,
                        status="matched",
                        best_similarity=0.71,
                        num_faces=1,
                        copied_path="/out/img1.jpg",
                        embeddings=((0.6, 0.8),),
                    )
                )
                self.assertTrue(store.sync_to_drive(force=True))

            self.assertTrue(drive_db.exists())

            # Session 2 (CPU runtime) starts fresh locally and restores from Drive backup
            with StateStore(
                local_path=cpu_local_db,
                model_pack="buffalo_l",
                drive_backup_path=drive_db,
            ) as store2:
                rec = store2.get("2024/img1.jpg")
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.status, "matched")
                self.assertAlmostEqual(rec.best_similarity, 0.71, places=5)
                self.assertIsNotNone(rec.embeddings)
                assert rec.embeddings is not None
                self.assertAlmostEqual(rec.embeddings[0][0], 0.6, places=5)

    def test_mismatched_model_pack_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state.sqlite"
            with StateStore(local_path=db, model_pack="buffalo_l"):
                pass

            with self.assertRaises(ValueError):
                StateStore(local_path=db, model_pack="buffalo_s")


if __name__ == "__main__":
    unittest.main()
