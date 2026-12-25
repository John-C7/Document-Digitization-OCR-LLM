"""The data that flows through the pipeline. Plain dataclasses; api.py serialises them with asdict()."""
from __future__ import annotations

from dataclasses import dataclass, field

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in page pixels


@dataclass
class Token:
    text: str
    conf: float | None = None   # 0..1 from the engine, None when the engine gives none
    box: Box | None = None


@dataclass
class Line:
    """One physical text line, found once by the detector and then read by every engine."""
    id: int
    box: Box
    quad: list[list[float]]               # 4 points of the minimum-area rectangle around the line
    segments: list[dict] = field(default_factory=list)   # detector pieces merged into this line
    crop_box: Box | None = None
    flags: list[str] = field(default_factory=list)
    region_id: str | None = None
    reading_order: int | None = None


@dataclass
class Hypothesis:
    engine: str
    text: str
    conf: float | None = None
    tokens: list[Token] = field(default_factory=list)
    ms: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    beam_margin: float | None = None
    beam_margin_scale: str | None = None  # "acoustic" (also with a language model) | None


@dataclass
class CoherenceEdit:
    line_id: int
    word_idx: int
    original: str
    replacement: str
    candidates_scored: int
    ocr_score: float
    lm_score: float
    margin: float
    backend: str
    reason: str


@dataclass
class Word:
    """One consensus word: what won, how sure the vote was, and what each engine said."""
    text: str
    conf: float
    votes: dict[str, str | None]   # engine -> its token in this slot, None = it saw no word here
    support: list[str]             # engines whose token won
    box: Box | None = None
    flagged: bool = False          # low confidence: the only words constrained correction may change
    raw_confs: dict[str, float | None] = field(default_factory=dict)
    agreement: float | None = None
    calibrated_conf: float | None = None
    flag_reasons: list[str] = field(default_factory=list)
    risk_score: float = 0.0


@dataclass
class ConsensusLine:
    id: int
    box: Box
    quad: list[list[float]]
    hypotheses: dict[str, Hypothesis]
    words: list[Word]
    text: str
    conf: float
    region_id: str | None = None
    reading_order: int | None = None
