# Cambodian Freshwater Fish Species Recognition

A machine-learning system for recognizing five Cambodian freshwater fish species
from images, with a FastAPI backend, a static web frontend, and an evaluation /
explainability (XAI) pipeline.

> **Project status:** the dataset, training/evaluation scripts, FastAPI service,
> and bilingual static frontend are in place. The dataset currently contains no
> images and no trained checkpoints are present, so prediction requests honestly
> return an untrained-model response until a model is trained.

## Species

The single source of truth for class IDs, scientific names, and taxonomy is
[`dataset/metadata/class_map.json`](dataset/metadata/class_map.json).

| Class ID | Class name | Scientific name |
| --- | --- | --- |
| 0 | `anabas_testudineus` | *Anabas testudineus* |
| 1 | `barbonymus_gonionotus` | *Barbonymus gonionotus* |
| 2 | `channa_micropeltes` | *Channa micropeltes* |
| 3 | `channa_striata` | *Channa striata* |
| 4 | `pangasianodon_hypophthalmus` | *Pangasianodon hypophthalmus* |

Khmer names are intentionally left `null` (unverified) in the class map until a
verifiable source is recorded.

## Folder structure

```
.
├── backend/        FastAPI application (app/api, app/ml, app/services, app/utils)
├── frontend/       Static UI (index.html, css/styles.css, js/app.js)
├── training/       Training scripts, configs, and logs
├── dataset/        raw/ processed/ splits/ metadata/ (images are gitignored)
├── models/         Per-model checkpoints (mobilenetv2, yolov8, yolo26)
├── results/        metrics, graphs, confusion_matrices, xai
├── database/       Excel database + backups (not committed)
├── storage/        Uploaded user images (not committed)
├── docs/           Stage documents and research plans
├── tests/          pytest suite
├── logs/           Application logs
├── requirements.txt            Core backend dependencies
├── requirements-training.txt   Training / evaluation dependencies
└── .env.example                Environment template
```

## Environment setup

1. **Copy the environment template and adjust values:**

   ```powershell
   copy .env.example .env
   ```

   `.env` is gitignored — never commit real credentials.

2. **Create the backend virtual environment:**

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

3. **Create the training virtual environment (separate, optional for backend work):**

   ```powershell
   python -m venv .venv_training
   .venv_training\Scripts\activate
   python -m pip install -r requirements-training.txt   # also installs requirements.txt
   ```

   PyTorch is installed explicitly with the CUDA 12.4 wheel index for the
   RTX 2050 (4 GB VRAM):

   ```powershell
   .venv_training\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
   ```

   Verify the GPU is visible:

   ```powershell
   .venv_training\Scripts\python -c "import torch; print(torch.cuda.is_available())"
   ```

   See `requirements-training.txt` for VRAM notes (AMP, batch size, allocator).

Virtual environments (`.venv/`, `.venv_training/`, and any `.venv*/`) are
gitignored and must never be committed.

## Running locally

### Backend (Uvicorn)

On Windows, start the backend from the project root with the environment
launcher; it prefers `.venv_training` when it contains both FastAPI and
PyTorch, then falls back to `.venv`:

```powershell
.\start_backend.bat
```

Or run the backend from the project root with the backend environment activated:

```powershell
.venv\Scripts\activate
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The host/port and allowed CORS origins come from `.env` (`HOST`, `PORT`,
`CORS_ORIGINS`; the frontend dev origin is `http://127.0.0.1:5500` or
`http://localhost:5500`).

### Frontend (static)

The frontend is plain HTML/CSS/JS and needs no build step. Serve it on port 5500
so it matches `CORS_ORIGINS`:

```powershell
.\start_frontend.bat
```

Alternatively, run:

```powershell
cd frontend
python -m http.server 5500
```

Then open <http://127.0.0.1:5500>.
The frontend defaults to the API at `http://127.0.0.1:8000`; override it by
setting `window.FISH_API_BASE_URL` before the frontend scripts load. English and
Khmer are available in the language selector, and the choice is stored locally
in the browser. The frontend calls the FastAPI endpoints only; it never accesses
Google Sheets directly.

## Running tests

```powershell
.venv\Scripts\activate
pytest
```

Run a single file with `pytest tests/test_api.py` or an individual test with
`pytest tests/test_api.py::test_health`.
