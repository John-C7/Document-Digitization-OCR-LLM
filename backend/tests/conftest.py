import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline")]
os.environ.setdefault("WARM_UP", "false")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from docdigitize import api, engines, pipeline, runs  # noqa: E402
from docdigitize.engines.base import Engine  # noqa: E402
from docdigitize.layout import group_lines  # noqa: E402
from docdigitize.model import Hypothesis, Token  # noqa: E402


class FakeEngine(Engine):
    case_aware = True

    def __init__(self, name, texts, case_aware=True, conf=0.9):
        super().__init__()
        self.name, self.label, self._texts = name, name.title(), texts
        self.case_aware, self._conf = case_aware, conf

    def _load(self):
        self.version, self.model = "test", "fake"

    def _read(self, prep, lines):
        return [Hypothesis(self.name, t, self._conf, [Token(w, self._conf) for w in t.split()])
                for t in self._texts[:len(lines)]]


@pytest.fixture(autouse=True)
def _isolate_ocr_cache(tmp_path, monkeypatch):
    import dataclasses

    from docdigitize import cache as cache_mod
    from docdigitize import config as config_mod
    monkeypatch.setattr(
        config_mod,
        "settings",
        dataclasses.replace(config_mod.settings, ocr_cache_dir=tmp_path / "ocr_cache"),
    )
    cache_mod.reset_default_cache()
    yield
    cache_mod.reset_default_cache()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import dataclasses

    from docdigitize import cache as cache_mod
    from docdigitize import config as config_mod
    s = dataclasses.replace(
        api.settings,
        runs_dir=tmp_path / "runs",
        client_dist=tmp_path / "nodist",
        ocr_cache_dir=tmp_path / "cache",
    )
    for mod in (config_mod, api, runs):
        monkeypatch.setattr(mod, "settings", s)
    cache_mod.reset_default_cache()
    fakes = {"paddle": FakeEngine("paddle", ["The doorman turned his attentian"]),
             "crnn": FakeEngine("crnn", ["THE DOORMAN TURNED HIS ATTENTION"], case_aware=False, conf=None),
             "tesseract": FakeEngine("tesseract", ["The doorman burned his attention"])}
    monkeypatch.setattr(engines, "REGISTRY", fakes)

    def detect(prep):
        h, w = prep.color.shape[:2]
        seg = {"box": (10, 10, w - 10, h - 10), "quad": [[10, 10], [w - 10, 10], [w - 10, h - 10], [10, h - 10]],
               "text": "", "score": 0.9, "words": []}
        return group_lines([seg]), "fake det"
    monkeypatch.setattr(pipeline, "detect_lines", detect)
    return TestClient(api.app)
