"""Settings, read once from the environment. Every model name and key lives here, never in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """KEY=VALUE lines from backend/.env, without overriding the real environment."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.split(" #", 1)[0].strip().strip('"').strip("'"))


_load_dotenv(REPO / "backend" / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _opt_int(name: str) -> int | None:
    v = _env(name)
    if not v:
        return None
    try:
        return int(v)
    except ValueError as ex:
        raise ValueError(f"Environment variable {name} must be an integer, got {v!r}") from ex


def _flag(name: str, default: bool) -> bool:
    v = _env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


# Engine weights for ROVER voting. Tuning on the IAM cache shows crnn=0.59 with LEXICON_BONUS=2.0
# drops unilateral CRNN hallucinations even at live CTC peak confidence 1.0 (0.59 < 0.600 Paddle
# null vote) while still letting lexicon-backed 4+ char CRNN words beat Paddle typos
# (0.59 * 0.85 * 2.0 = 1.003 > 0.95 at DEFAULT_CONF=0.7; 1.121 > 0.95 at conf=0.90).
# Tesseract (41% CER) and EasyOCR (44.6% CER) get 0 weight on handwriting and are skipped by default
# unless explicitly enabled.
DEFAULT_WEIGHTS = {"paddle": 1.0, "crnn": 0.59, "tesseract": 0.0, "easyocr": 0.0}

# Model-capability-aware defaults for line-level, case-aware HTR v3/v4 models (Conformer-CTC).
# Locked strictly by grid search on IAM dev-50 (Phase 1 M1.2; held-out IAM-50 never tuned on).
V3_DEFAULT_WEIGHTS = {"paddle": 0.5, "crnn": 0.9, "tesseract": 0.0, "easyocr": 0.0}


def resolve_default_weights(crnn_engine=None) -> dict[str, float]:
    """Select legacy v1 defaults or v3/v4 line-mode defaults based on CRNN capabilities."""
    if (
        crnn_engine is not None
        and bool(getattr(crnn_engine, "case_aware", False))
        and getattr(crnn_engine, "granularity", "word") == "line"
    ):
        return dict(V3_DEFAULT_WEIGHTS)
    return dict(DEFAULT_WEIGHTS)


def effective_weights(weights: dict[str, float] | None, crnn_engine=None) -> dict[str, float]:
    """The caller's weights over the defaults for the loaded CRNN. Load the CRNN before calling."""
    return {**resolve_default_weights(crnn_engine), **(weights or {})}


@dataclass(frozen=True)
class Settings:
    runs_dir: Path = field(default_factory=lambda: Path(_env("RUNS_DIR") or REPO / "backend" / ".runs"))
    samples_dir: Path = REPO / "data"
    ground_truth_dir: Path = REPO / "eval" / "ground_truth"
    lexicon_path: Path = REPO / "data" / "words_alpha.txt"
    client_dist: Path = REPO / "client" / "dist"

    engines: tuple[str, ...] = field(default_factory=lambda: tuple(
        e.strip() for e in (_env("ENGINES") or "paddle,crnn,tesseract,easyocr").split(",") if e.strip()))
    paddle_det_model: str = field(default_factory=lambda: _env("PADDLE_DET_MODEL", "PP-OCRv6_medium_det"))
    paddle_rec_model: str = field(default_factory=lambda: _env("PADDLE_REC_MODEL", "PP-OCRv6_medium_rec"))
    paddle_det_limit_side_len: int | None = field(
        default_factory=lambda: _opt_int("PADDLE_DET_LIMIT_SIDE_LEN")
    )
    paddle_det_limit_type: str = field(default_factory=lambda: _env("PADDLE_DET_LIMIT_TYPE").lower())
    paddle_cpu_threads: int | None = field(
        default_factory=lambda: _opt_int("PADDLE_CPU_THREADS")
    )
    onnx_det_model_path: str = field(default_factory=lambda: _env("ONNX_DET_MODEL_PATH"))
    onnx_det_max_side_len: int = field(
        default_factory=lambda: max(1600, min(2048, _opt_int("ONNX_DET_MAX_SIDE_LEN") or 2048))
    )
    fast_detector: str = field(default_factory=lambda: (_env("FAST_DETECTOR", "auto") or "auto").lower())
    beam_lexicon_rescore: bool = field(default_factory=lambda: _flag("BEAM_LEXICON_RESCORE", True))
    beam_lexicon_margin: float = field(default_factory=lambda: float(_env("BEAM_LEXICON_MARGIN", "4.0")))
    beam_lexicon_penalty: float = field(default_factory=lambda: float(_env("BEAM_LEXICON_PENALTY", "5.0")))
    crnn_batch_size: int = field(default_factory=lambda: max(1, int(_env("CRNN_BATCH_SIZE", "8"))))
    crnn_line_workers: int = field(default_factory=lambda: max(0, int(_env("CRNN_LINE_WORKERS", "0"))))
    tesseract_cmd: str = field(default_factory=lambda: _env("TESSERACT_CMD"))
    trocr_model: str = field(default_factory=lambda: _env("TROCR_MODEL", "microsoft/trocr-base-handwritten"))
    trocr_max_new_tokens: int = field(default_factory=lambda: int(_env("TROCR_MAX_NEW_TOKENS", "64")))
    warm_up: bool = field(default_factory=lambda: _flag("WARM_UP", True))

    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))  # gemini | openai
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    # Any OpenAI-compatible server: Ollama (default), LM Studio, vLLM. Runs fully offline.
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "60")))

    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "25")))
    max_batch_files: int = field(default_factory=lambda: max(1, int(_env("MAX_BATCH_FILES", "20"))))
    max_batch_mb: int = field(default_factory=lambda: max(1, int(_env("MAX_BATCH_MB", "100"))))
    max_pdf_pages: int = field(default_factory=lambda: int(_env("MAX_PDF_PAGES", "10")))
    max_side_px: int = field(default_factory=lambda: int(_env("MAX_SIDE_PX", "3600")))
    max_image_pixels: int = field(default_factory=lambda: int(_env("MAX_IMAGE_PIXELS", "40000000")))
    max_image_dimension: int = field(default_factory=lambda: int(_env("MAX_IMAGE_DIMENSION", "16000")))
    max_ocr_workers: int = field(default_factory=lambda: max(1, int(_env("MAX_OCR_WORKERS", "2"))))
    page_workers: int = field(default_factory=lambda: max(1, int(_env("PAGE_WORKERS", "1"))))
    use_gpu: bool = field(default_factory=lambda: _flag("DOCDIGITIZE_USE_GPU", False))
    require_cloud_consent: bool = field(default_factory=lambda: _flag("REQUIRE_CLOUD_CONSENT", False))
    run_retention_days: float = field(default_factory=lambda: float(_env("RUN_RETENTION_DAYS", "0")))

    crnn_kenlm_path: str = field(default_factory=lambda: _env("CRNN_KENLM_PATH"))
    crnn_kenlm_alpha: float = field(default_factory=lambda: float(_env("CRNN_KENLM_ALPHA", "0.5")))
    crnn_kenlm_beta: float = field(default_factory=lambda: float(_env("CRNN_KENLM_BETA", "1.0")))
    coherence_mlm_onnx_path: str = field(default_factory=lambda: _env("COHERENCE_MLM_ONNX_PATH"))

    ocr_cache_enabled: bool = field(default_factory=lambda: _flag("OCR_CACHE_ENABLED", True))
    ocr_cache_dir: Path = field(default_factory=lambda: Path(_env("OCR_CACHE_DIR") or REPO / "backend" / ".cache"))
    ocr_cache_max_mb: int = field(default_factory=lambda: max(0, int(_env("OCR_CACHE_MAX_MB", "512"))))
    ocr_cache_ttl_days: int = field(default_factory=lambda: max(0, int(_env("OCR_CACHE_TTL_DAYS", "30"))))


settings = Settings()
