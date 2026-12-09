---
name: colab-face-finder
description: >-
  Guidelines, architecture rules, and operational runbook for developing and
  maintaining the Google Colab face-based photo finder project (T4 GPU with
  automatic CPU fallback, Google Drive I/O, and resumable SQLite checkpoints).
  Use this skill whenever modifying the pipeline, Colab notebook, device
  selection, checkpoint format, or updating project status.
---

# Colab Face Photo Finder — Project Skill

This skill defines the architecture, invariants, and workflow for the
`photo_recognition` project: finding and copying all photos matching a target
person's face from a Google Drive `photo` folder into a separate output folder
inside Google Colab.

## Core Invariants (Never Break These)

1. **T4 GPU First, Seamless CPU Fallback**:
   - Never hard-require CUDA. Always detect hardware at runtime (`device.py`).
   - Prefer `CUDAExecutionProvider` on T4 GPU, and automatically fall back to
     `CPUExecutionProvider` if no GPU is available or if CUDA/cuDNN initialization
     fails.
   - In Colab, install `insightface` FIRST, then `pip uninstall -y onnxruntime onnxruntime-gpu`
     and install `onnxruntime-gpu` cleanly so the CPU `onnxruntime` package never
     overwrites `onnxruntime-gpu` in `site-packages/onnxruntime/`.
   - Always preload CUDA/cuDNN libs (`preload_cuda_libraries()`) before creating
     GPU sessions and verify actual `model.session.get_providers()` after
     `FaceAnalysis.prepare()` to catch silent ONNX Runtime CPU fallback.
   - Support an explicit override (`device="auto" | "cuda" | "cpu"`) so users
     can force CPU or GPU for debugging.

2. **Resumability Across Runtime Switches (T4 -> CPU)**:
   - Free Colab T4 sessions disconnect when quota expires. Users will switch the
     runtime to CPU and re-run the notebook.
   - Persist progress in an SQLite checkpoint (`state_store.py`) backed up to
     Google Drive.
   - **Never run SQLite WAL directly on Google Drive FUSE** (`/content/drive/...`).
     When `drive_backup_path` is used, operate on a fast local SQLite file
     (e.g., `/content/face_finder_state.sqlite`) and atomically sync it to
     Google Drive every `sync_every` files and on shutdown / `KeyboardInterrupt`.
   - Record `(rel_path, file_size, mtime_ns, model_pack)` so unchanged, already
     processed files are skipped on resume.
   - Store normalized face embeddings (`float32` blobs) per scanned image so
     threshold tuning or re-filtering (`refilter`) works in seconds on CPU
     without re-running face detection.

3. **Safe Google Drive Photo Handling**:
   - Support `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.heic`,
     `.heif` (case-insensitive).
   - Always apply EXIF orientation (`ImageOps.exif_transpose`) before face
     detection so rotated phone photos are upright.
   - Downscale oversized images *in memory only* (`max_image_side`, default 1600)
     for detection speed and RAM safety; always copy the original untouched file.
   - Automatically exclude `output_dir`, `reference_path`, and hidden/system
     folders (`.Trash`, `.ipynb_checkpoints`) from scanning to prevent recursive
     self-copying.
   - Never overwrite unrelated files with identical basenames from different
     subfolders: append a deterministic short hash of `rel_path` on collision
     (or preserve directory hierarchy when `preserve_structure=True`).

4. **Model Consistency**:
   - Default model pack: InsightFace `buffalo_l` (high accuracy; works well on
     both T4 and CPU). Optional `buffalo_s` for faster pure-CPU runs.
   - Never mix embeddings from different `model_pack`s in the same checkpoint.
     Validate `meta.model_pack` on load and fail with a clear error message if
     the user switches model packs on an existing checkpoint.

## Project Layout

- `STATUS.md` — Living tracker of milestones, tasks, and verification results.
  **Update `STATUS.md` at the end of every meaningful work session.**
- `src/photo_finder/config.py` — Typed configuration (`FinderConfig`) and validation.
- `src/photo_finder/device.py` — Runtime GPU/CPU detection and ONNX Runtime provider selection.
- `src/photo_finder/image_io.py` — Recursive photo discovery, exclusion rules, EXIF/HEIC loading, resize.
- `src/photo_finder/recognizer.py` — `FaceRecognizer` protocol + `InsightFaceRecognizer` implementation.
- `src/photo_finder/state_store.py` — SQLite checkpoint, embedding cache, atomic Drive sync.
- `src/photo_finder/copier.py` — Collision-safe copying and CSV report generation.
- `src/photo_finder/pipeline.py` — End-to-end scan/resume/match/copy + fast `refilter_from_cache`.
- `src/photo_finder/cli.py` — CLI wrapper (`python -m photo_finder`).
- `colab/find_photos_by_face.ipynb` — Ready-to-run Google Colab notebook.
- `tests/` — Unit and integration tests runnable locally via `python3 -m unittest discover -s tests -v`.

## Standard Development Workflow

1. Read `STATUS.md` before starting a new task to see current progress and open items.
2. Make focused, modular edits inside `src/photo_finder/` and mirror user-facing
   option changes in `colab/find_photos_by_face.ipynb` and `README.md`.
3. Validate changes locally:
   - Run unit tests: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
   - Validate notebook JSON & Python syntax of every code cell.
4. Update `STATUS.md` with completed work, test results, and next steps.
