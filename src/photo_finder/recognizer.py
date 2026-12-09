"""Face detection & embedding extraction via InsightFace (T4 GPU + CPU fallback)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Protocol, Sequence, Tuple

from .config import DeviceMode, ModelPack
from .device import RuntimeDeviceInfo, detect_runtime_device, preload_cuda_libraries

logger = logging.getLogger(__name__)

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - local stdlib-only test fallback
    _np = None


@dataclass(frozen=True)
class DetectedFace:
    """Normalized representation of a detected face and its embedding."""

    embedding: Tuple[float, ...]
    det_score: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def min_side(self) -> float:
        return min(self.width, self.height)

    @property
    def area(self) -> float:
        return self.width * self.height


class FaceRecognizer(Protocol):
    """Protocol implemented by face recognizers (real InsightFace or test mocks)."""

    @property
    def device_info(self) -> RuntimeDeviceInfo:
        ...

    def extract_faces(self, image: Any) -> List[DetectedFace]:
        ...


def normalize_embedding(values: Sequence[float]) -> Tuple[float, ...]:
    """Return an L2-normalized tuple of floats."""
    if _np is not None:
        arr = _np.asarray(values, dtype=_np.float32)
        norm = float(_np.linalg.norm(arr))
        if norm <= 1e-12:
            return tuple(0.0 for _ in range(int(arr.size)))
        return tuple((arr / norm).tolist())

    vals = [float(v) for v in values]
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vals)
    return tuple(v / norm for v in vals)


def cosine_similarity(emb_a: Sequence[float], emb_b: Sequence[float]) -> float:
    """Compute cosine similarity between two embeddings."""
    if len(emb_a) != len(emb_b) or not emb_a:
        raise ValueError(
            f"Несовпадающие размерности эмбеддингов: {len(emb_a)} vs {len(emb_b)}"
        )

    if _np is not None:
        a = _np.asarray(emb_a, dtype=_np.float32)
        b = _np.asarray(emb_b, dtype=_np.float32)
        na = float(_np.linalg.norm(a))
        nb = float(_np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(_np.dot(a, b) / (na * nb))

    dot = sum(float(x) * float(y) for x, y in zip(emb_a, emb_b))
    na = math.sqrt(sum(float(x) * float(x) for x in emb_a))
    nb = math.sqrt(sum(float(y) * float(y) for y in emb_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def best_match_similarity(
    candidate_embeddings: Sequence[Sequence[float]],
    reference_embeddings: Sequence[Sequence[float]],
) -> float:
    """Return the maximum cosine similarity across all candidate/reference face pairs."""
    if not candidate_embeddings or not reference_embeddings:
        return -1.0

    if _np is not None:
        cand = _np.asarray(candidate_embeddings, dtype=_np.float32)
        ref = _np.asarray(reference_embeddings, dtype=_np.float32)
        cand_norms = _np.linalg.norm(cand, axis=1, keepdims=True)
        ref_norms = _np.linalg.norm(ref, axis=1, keepdims=True)
        cand = _np.divide(cand, cand_norms, out=_np.zeros_like(cand), where=cand_norms > 1e-12)
        ref = _np.divide(ref, ref_norms, out=_np.zeros_like(ref), where=ref_norms > 1e-12)
        sim_matrix = cand @ ref.T
        return float(_np.max(sim_matrix))

    best = -1.0
    for c in candidate_embeddings:
        for r in reference_embeddings:
            sim = cosine_similarity(c, r)
            if sim > best:
                best = sim
    return best


class InsightFaceRecognizer:
    """InsightFace wrapper with automatic T4 GPU initialization and safe CPU fallback."""

    def __init__(
        self,
        model_pack: ModelPack = "buffalo_l",
        device: DeviceMode = "auto",
        det_size: Tuple[int, int] = (640, 640),
        model_root: Optional[Path] = None,
    ) -> None:
        self.model_pack = model_pack
        self.det_size = det_size
        self.model_root = Path(model_root) if model_root is not None else None
        self._device_info = detect_runtime_device(requested_mode=device)
        self._app = self._init_app_with_fallback(device)

    @property
    def device_info(self) -> RuntimeDeviceInfo:
        return self._device_info

    def _build_face_analysis(self, info: RuntimeDeviceInfo):
        if info.is_gpu:
            loaded_libs = preload_cuda_libraries()
            if loaded_libs:
                logger.debug("Предзагружены CUDA-библиотеки: %s", ", ".join(loaded_libs[:8]))

        from insightface.app import FaceAnalysis  # type: ignore

        kwargs: dict[str, Any] = {
            "name": self.model_pack,
            "providers": info.providers,
            # Load only detection + recognition modules (skip age/gender/landmark extras)
            "allowed_modules": ["detection", "recognition"],
        }
        if self.model_root is not None:
            self.model_root.mkdir(parents=True, exist_ok=True)
            kwargs["root"] = str(self.model_root)

        app = FaceAnalysis(**kwargs)
        app.prepare(ctx_id=info.ctx_id, det_size=self.det_size)
        return app

    @staticmethod
    def _inspect_session_providers(app: Any) -> dict[str, List[str]]:
        """Read actual active ONNX Runtime providers from every loaded InsightFace model."""
        active: dict[str, List[str]] = {}
        models = getattr(app, "models", None)
        if isinstance(models, dict):
            items = models.items()
        elif isinstance(models, (list, tuple)):
            items = [(str(idx), m) for idx, m in enumerate(models)]
        else:
            return active

        for name, model in items:
            session = getattr(model, "session", None)
            get_providers = getattr(session, "get_providers", None)
            if callable(get_providers):
                try:
                    active[str(name)] = list(get_providers())
                except Exception:
                    continue
        return active

    def _init_app_with_fallback(self, requested_mode: DeviceMode):
        try:
            app = self._build_face_analysis(self._device_info)
            if self._device_info.is_gpu:
                session_providers = self._inspect_session_providers(app)
                cuda_active = any(
                    "CUDAExecutionProvider" in provs
                    for provs in session_providers.values()
                )
                if session_providers and not cuda_active:
                    msg = (
                        "ONNX Runtime тихо откатился на CPU при создании сессий "
                        f"({session_providers}). Проверьте установку onnxruntime-gpu и cuDNN 9."
                    )
                    if requested_mode == "cuda":
                        raise RuntimeError(msg)
                    logger.warning("%s Продолжаю на CPU.", msg)
                    self._device_info = RuntimeDeviceInfo(
                        requested_mode=requested_mode,
                        active_device="cpu",
                        gpu_name=self._device_info.gpu_name,
                        providers=["CPUExecutionProvider"],
                        ctx_id=-1,
                        cpu_threads=self._device_info.cpu_threads,
                        fallback_reason="ONNX Runtime тихо откатился на CPU (проверьте onnxruntime-gpu / cuDNN)",
                    )
            logger.info("InsightFace инициализирован: %s", self._device_info.summary())
            return app
        except Exception as exc:
            if not self._device_info.is_gpu or requested_mode == "cuda":
                raise
            logger.warning(
                "Не удалось запустить InsightFace на GPU (%s). Переключаюсь на CPU...",
                exc,
            )
            self._device_info = RuntimeDeviceInfo(
                requested_mode=requested_mode,
                active_device="cpu",
                gpu_name=self._device_info.gpu_name,
                providers=["CPUExecutionProvider"],
                ctx_id=-1,
                cpu_threads=self._device_info.cpu_threads,
                fallback_reason=f"Ошибка инициализации CUDA ({type(exc).__name__}), выполнен откат на CPU",
            )
            app = self._build_face_analysis(self._device_info)
            logger.info("InsightFace инициализирован: %s", self._device_info.summary())
            return app

    def extract_faces(self, image: Any) -> List[DetectedFace]:
        raw_faces = self._app.get(image)
        detected: List[DetectedFace] = []

        for face in raw_faces:
            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = getattr(face, "embedding", None)
            if emb is None:
                continue

            bbox_raw = getattr(face, "bbox", (0.0, 0.0, 0.0, 0.0))
            bbox = (
                float(bbox_raw[0]),
                float(bbox_raw[1]),
                float(bbox_raw[2]),
                float(bbox_raw[3]),
            )
            score = float(getattr(face, "det_score", 1.0))
            detected.append(
                DetectedFace(
                    embedding=normalize_embedding(emb.tolist() if hasattr(emb, "tolist") else emb),
                    det_score=score,
                    bbox=bbox,
                )
            )
        return detected
