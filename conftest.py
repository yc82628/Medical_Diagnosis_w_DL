"""Shared test setup."""
import pytest

import lesion_model
import quality_model


@pytest.fixture(autouse=True)
def _classical_quality_gate_by_default(tmp_path, monkeypatch):
    """
    A trained quality model in checkpoints/ must not change what the suite
    measures: tests see the classical gate unless they inject a learned one.
    """
    monkeypatch.setenv("DR_QUALITY_CHECKPOINT", str(tmp_path / "no_quality_model.pt"))
    monkeypatch.setenv("DR_QUALITY_EXPLAINER", str(tmp_path / "no_quality_explainer.pt"))
    quality_model.reset_default_quality_gate()
    # Same for the lesion finder.
    monkeypatch.setenv("DR_LESION_CHECKPOINT", str(tmp_path / "no_lesion_model.pt"))
    lesion_model.reset_default_lesions()
    yield
    quality_model.reset_default_quality_gate()
    lesion_model.reset_default_lesions()
