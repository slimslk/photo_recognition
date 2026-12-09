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

3. **Safe Google Drive Photo Handling & Performance**:
   - Support `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.heic`,
     `.heif` (case-insensitive, including iPhone HEIC via `pillow-heif`; note
     Live Photo `.MOV` clips and ProRAW `.DNG` files are skipped by default).
   - Always apply EXIF orientation (`ImageOps.exif_transpose`) before face
     detection so rotated phone photos are upright.
   - Use fast JPEG DCT downscaling (`Image.draft("RGB", (max_image_side, max_image_side))`)
     plus `BILINEAR` resampling *in memory only* (`max_image_side`, default `1024`)
     for speed and RAM safety; always copy the original untouched file byte-for-byte
     (`shutil.copy2` + atomic `os.replace`).
   - Keep large-archive Colab defaults tuned for 15k+ photo libraries:
     `prefetch_workers=6`, `prefetch_queue_size=32`, `sync_every=250`, and
     expose `det_size` (`640`/`480`/`320`) + per-stage timing breakdown
     (I/O wait vs inference vs copy vs DB sync).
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

5. **Chronological Post-Scan Renaming (`renamer.py`)**:
   - Target format: `YYYY_MM_DD_<prefix>_0001.<ext>` (default `prefix="photo"`,
     global chronological numbering with `max(min_digits, len(str(total)))`
     digits, lowercased extension).
   - Strict date resolution priority:
     1. EXIF capture date (`DateTimeOriginal` / `DateTimeDigitized` / `DateTime`,
        including iPhone `.heic`/`.heif` via `pillow-heif`);
     2. Original folder name (from checkpoint `rel_path` parent folders, deepest
        first; supports full dates and partial `YYYY-MM` / `YYYY` fallbacks);
     3. Original filename (full date only — never treat camera frame counters
        like `IMG_1998` as years);
     4. File modification time (`mtime`).
   - Always execute renames in **two phases** (`src -> unique tmp -> dst`) so
     re-ordering or shifting counters never overwrites existing files.
   - Keep `dry_run=True` completely read-only (never write to SQLite on Drive
     FUSE); on real runs, update `copied_path` in the SQLite checkpoint via
     local SSD + atomic Drive sync and regenerate `matches_report.csv` so
     subsequent pipeline runs remain duplicate-free.

## Repository

- GitHub remote: `git@github.com:slimslk/photo_recognition.git` (branch `main`).

## Project Layout

- `STATUS.md` — Living tracker of milestones, tasks, and verification results.
  **Update `STATUS.md` at the end of every meaningful work session.**
- `src/photo_finder/config.py` — Typed configuration (`FinderConfig`) and validation.
- `src/photo_finder/device.py` — Runtime GPU/CPU detection and ONNX Runtime provider selection.
- `src/photo_finder/image_io.py` — Recursive photo discovery, exclusion rules, EXIF/HEIC loading, resize.
- `src/photo_finder/recognizer.py` — `FaceRecognizer` protocol + `InsightFaceRecognizer` implementation.
- `src/photo_finder/state_store.py` — SQLite checkpoint, embedding cache, atomic Drive sync.
- `src/photo_finder/copier.py` — Collision-safe copying and CSV report generation.
- `src/photo_finder/renamer.py` — Chronological renaming (`YYYY_MM_DD_photo_0001.ext`) with date priority EXIF -> original folder -> original filename -> mtime, two-phase atomic rename, and FUSE-safe SQLite checkpoint + CSV update.
- `src/photo_finder/pipeline.py` — End-to-end scan/resume/match/copy + fast `refilter_from_cache` + `rename_copied_photos`.
- `src/photo_finder/cli.py` — CLI wrapper (`python -m photo_finder`).
- `colab/find_photos_by_face.ipynb` — Ready-to-run Google Colab notebook.
- `tests/` — Unit and integration tests runnable locally via `python3 -m unittest discover -s tests -v`.

## Known Colab Troubleshooting

- **GPU detected (`Tesla T4`), but `providers=['CPUExecutionProvider']`**:
  Caused by CPU `onnxruntime` overwriting `onnxruntime-gpu` in `site-packages/onnxruntime/`
  or an already-imported `onnxruntime` module in memory. Fix: run Step 2 (which
  uninstalls both `onnxruntime` and `onnxruntime-gpu` and cleanly installs
  `onnxruntime-gpu` after `insightface`), then **Restart session** in Colab and
  run Steps 1, 3, 4, 5.
- **Silent CPU fallback during `FaceAnalysis.prepare()`**:
  `InsightFaceRecognizer._inspect_session_providers()` verifies every loaded
  model's actual `session.get_providers()`. Ensure `preload_cuda_libraries()` runs
  before GPU session creation.

## Standard Development Workflow

1. Read `STATUS.md` before starting a new task to see current progress and open items.
2. Make focused, modular edits inside `src/photo_finder/` and mirror user-facing
   option changes in `colab/find_photos_by_face.ipynb` and `README.md`.
3. Validate changes locally:
   - Run unit tests: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
   - Validate notebook JSON & Python syntax of every code cell.
4. Update `STATUS.md` with completed work, test results, and next steps.
