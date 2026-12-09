"""Tests for FinderConfig validation and T4 GPU / CPU device detection."""

import unittest
from pathlib import Path

from photo_finder.config import FinderConfig
from photo_finder.device import detect_runtime_device


class TestFinderConfig(unittest.TestCase):
    def test_defaults_and_state_db_derivation(self) -> None:
        cfg = FinderConfig(
            source_dir=Path("/tmp/src"),
            reference_path=Path("/tmp/ref"),
            output_dir=Path("/tmp/out"),
        )
        self.assertEqual(cfg.drive_state_db, Path("/tmp/out/.face_finder_state.sqlite"))
        self.assertEqual(cfg.device, "auto")
        self.assertEqual(cfg.model_pack, "buffalo_l")
        self.assertEqual(cfg.max_image_side, 1024)
        self.assertEqual(cfg.prefetch_workers, 6)
        self.assertEqual(cfg.sync_every, 250)
        self.assertIn(".heic", cfg.extensions)

    def test_invalid_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            FinderConfig(threshold=1.2)
        with self.assertRaises(ValueError):
            FinderConfig(threshold=0.0)

    def test_invalid_device_and_model_pack_raise(self) -> None:
        with self.assertRaises(ValueError):
            FinderConfig(device="tpu")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FinderConfig(model_pack="unknown")  # type: ignore[arg-type]


class TestDeviceDetection(unittest.TestCase):
    def test_auto_selects_t4_gpu_when_available(self) -> None:
        info = detect_runtime_device(
            requested_mode="auto",
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            gpu_name="Tesla T4",
            cpu_count=2,
        )
        self.assertTrue(info.is_gpu)
        self.assertEqual(info.active_device, "cuda")
        self.assertEqual(info.ctx_id, 0)
        self.assertEqual(info.gpu_name, "Tesla T4")
        self.assertEqual(info.providers[0], "CUDAExecutionProvider")
        self.assertIsNone(info.fallback_reason)

    def test_auto_falls_back_to_cpu_when_no_gpu(self) -> None:
        info = detect_runtime_device(
            requested_mode="auto",
            available_providers=["CPUExecutionProvider"],
            gpu_name=None,
            cpu_count=4,
        )
        self.assertFalse(info.is_gpu)
        self.assertEqual(info.active_device, "cpu")
        self.assertEqual(info.ctx_id, -1)
        self.assertEqual(info.providers, ["CPUExecutionProvider"])
        self.assertIsNotNone(info.fallback_reason)

    def test_auto_falls_back_when_gpu_present_without_cuda_provider(self) -> None:
        info = detect_runtime_device(
            requested_mode="auto",
            available_providers=["CPUExecutionProvider"],
            gpu_name="Tesla T4",
            cpu_count=2,
        )
        self.assertFalse(info.is_gpu)
        self.assertIn("onnxruntime-gpu", info.fallback_reason or "")

    def test_explicit_cpu_ignores_gpu(self) -> None:
        info = detect_runtime_device(
            requested_mode="cpu",
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            gpu_name="Tesla T4",
            cpu_count=2,
        )
        self.assertFalse(info.is_gpu)
        self.assertEqual(info.providers, ["CPUExecutionProvider"])

    def test_explicit_cuda_without_gpu_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            detect_runtime_device(
                requested_mode="cuda",
                available_providers=["CPUExecutionProvider"],
                gpu_name=None,
            )


if __name__ == "__main__":
    unittest.main()
