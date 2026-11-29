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


def _flag(name: str, default: bool) -> bool:
    v = _env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


# Engine weights for ROVER voting, from a grid search (with rover.LEXICON_BONUS = 1.5) on the first 50
# lines of the IAM subset; eval/RESULTS.md scores them on the other 50. The CRNN earns nearly a full
# vote: weak alone (no lower case, no punctuation) but its spelling errors differ from PP-OCRv6's.
# EasyOCR gets none: on these lines it only added noise. It still reads, so the studio shows it.
DEFAULT_WEIGHTS = {"paddle": 1.0, "crnn": 0.9, "tesseract": 0.7, "easyocr": 0.0}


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
    tesseract_cmd: str = field(default_factory=lambda: _env("TESSERACT_CMD"))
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
    max_pdf_pages: int = field(default_factory=lambda: int(_env("MAX_PDF_PAGES", "10")))
    max_side_px: int = field(default_factory=lambda: int(_env("MAX_SIDE_PX", "3600")))


settings = Settings()
