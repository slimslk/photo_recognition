# Статус проекта: Photo Finder по лицу (Google Colab T4 / CPU)

> Последнее обновление: 2026-12-09
> Текущая фаза: Базовая версия готова к запуску в Google Colab

## Цель проекта

Создать надёжный и удобный скрипт/проект для **Google Colab**, который:
1. Подключается к Google Диску и рекурсивно сканирует папку `photo`.
2. Находит все фотографии с нужным человеком (по 1 или нескольким эталонным фото).
3. Безопасно копирует найденные оригиналы в отдельную папку на Google Диске.
4. Работает на **GPU T4** для максимальной скорости и **автоматически переключается на CPU** при исчерпании бесплатных лимитов Colab, продолжая работу с места остановки благодаря чекпоинту на Google Диске.

## Прогресс по этапам

| # | Этап | Статус | Комментарий |
| - | ---- | ------ | ----------- |
| 1 | Создание файла скилла (`.agents/skills/colab-face-finder/SKILL.md`) | ✅ Готово | Зафиксированы инварианты T4/CPU, чекпоинт, Drive I/O |
| 2 | Создание файла статуса (`STATUS.md`) | ✅ Готово | Актуализирован после реализации и тестирования |
| 3 | Базовая структура проекта (`requirements.txt`, `.gitignore`, `src/photo_finder/`) | ✅ Готово | Конфигурация `FinderConfig` с валидацией параметров |
| 4 | Модуль автоопределения устройства (`device.py` — T4 GPU / CPU fallback) | ✅ Готово | `CUDAExecutionProvider` на T4 + автоматический откат на CPU |
| 5 | Модуль работы с изображениями (`image_io.py`) | ✅ Готово | Рекурсивный поиск, автоисключение output/reference, EXIF, HEIC, resize |
| 6 | Модуль распознавания лиц (`recognizer.py`) | ✅ Готово | `InsightFaceRecognizer` (`buffalo_l` / `buffalo_s`), fallback при ошибке CUDA |
| 7 | Модуль чекпоинтов и кэша эмбеддингов (`state_store.py`) | ✅ Готово | Локальный SQLite + атомарная синхронизация на Google Drive + проверка модели |
| 8 | Модуль копирования и отчётов (`copier.py`) | ✅ Готово | Копирование без коллизий (`__<hash>`), атомарная запись, CSV-отчёт |
| 9 | Основной пайплайн и CLI (`pipeline.py`, `cli.py`, `__main__.py`) | ✅ Готово | Prefetch, resume, `dry_run`, быстрый пересчёт по порогу (`refilter_from_cache`) |
| 10 | Ноутбук для Google Colab (`colab/find_photos_by_face.ipynb`) и `README.md` | ✅ Готово | 7 шагов с формами `#@param`, визуализацией пограничных фото и refilter |
| 11 | Автотесты и локальная верификация (`tests/`) | ✅ Готово | 18/18 тестов пройдено, проверен синтаксис всех ячеек ноутбука и CLI |
| 12 | Фикс запуска `onnxruntime-gpu` на Colab T4 + ускорение I/O | ✅ Готово | Чистая переустановка `onnxruntime-gpu`, `preload_cuda_libraries`, проверка `session.get_providers()`, `JPEG draft()` + `BILINEAR`, профилирование I/O vs нейросеть |

## Результаты проверки

- `PYTHONPATH=src python3 -m unittest discover -s tests -v` — **18 из 18 тестов пройдено (`OK`)**:
  - `test_config_and_device.py`: валидация `FinderConfig`, автовыбор T4 GPU, откат на CPU без GPU / без `onnxruntime-gpu`, ручные режимы `cpu` и `cuda`.
  - `test_state_store.py`: сериализация/десериализация float32-эмбеддингов, синхронизация локального SQLite -> Google Drive -> восстановление в новой среде (T4 -> CPU), защита от смешивания `buffalo_l` и `buffalo_s`.
  - `test_image_io_and_copier.py`: рекурсивный поиск с исключениями (`.Trash`, вложенные `output`/`reference`), разрешение коллизий имён файлов, сохранение структуры, CSV-отчёт.
  - `test_pipeline.py`: сквозной сценарий **T4 запуск -> смена среды на CPU с дозагрузкой нового фото -> мгновенный `refilter_from_cache` по новому порогу**, а также валидация JSON и Python AST всех ячеек `colab/find_photos_by_face.ipynb`.
- `PYTHONPATH=src python3 -m photo_finder --help` — успешно.

## Следующие шаги (для запуска в Google Colab)

- [ ] Загрузить папку `photo_recognition` на Google Диск (или в GitHub-репозиторий).
- [ ] Поместить 1–5 эталонных фотографий человека в `/content/drive/MyDrive/photo_reference`.
- [ ] Открыть `colab/find_photos_by_face.ipynb` в Google Colab (среда T4 GPU) и выполнить тестовый прогон (можно сначала с `DRY_RUN = True`).
- [ ] При необходимости скорректировать `THRESHOLD` через Шаги 6 и 7 ноутбука.

## Журнал работы

- **2026-12-09**: Создан файл скилла `.agents/skills/colab-face-finder/SKILL.md`, инициализирован `STATUS.md`, реализован пакет `src/photo_finder`, ноутбук `colab/find_photos_by_face.ipynb`, `README.md` и набор автотестов `tests/` (17/17 passed).
- **2026-12-09 (оптимизация T4 GPU и I/O)**: Устранён конфликт `onnxruntime` vs `onnxruntime-gpu` в Colab-ноутбуке, добавлены `preload_cuda_libraries()` и проверка реальных `session.get_providers()`, ускорено декодирование JPEG (`Image.draft()` + `BILINEAR`), обновлены дефолты (`MAX_IMAGE_SIDE=1024`, `PREFETCH_WORKERS=6`, `SYNC_EVERY=250`, добавлен `DET_SIZE`) и профилирование времени I/O vs нейросеть (18/18 passed).
