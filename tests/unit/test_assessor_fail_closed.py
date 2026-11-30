"""Scripted assessor requires an explicit allow flag."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from vikingrag.application.assessment import (
    ScriptedEvidenceAssessor,
    build_assessor_from_settings,
)
from vikingrag.domain.errors import NotImplementedCapabilityError
from vikingrag.settings.config import Settings, clear_settings_cache


def test_scripted_assessor_refused_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "false")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ASSESSOR_PROVIDER", "scripted")
    clear_settings_cache()
    settings = Settings()
    with pytest.raises(NotImplementedCapabilityError, match="evidence_assessor"):
        build_assessor_from_settings(settings, llm=MagicMock())


def test_scripted_assessor_allowed_when_flag_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "true")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ASSESSOR_PROVIDER", "scripted")
    clear_settings_cache()
    settings = Settings()
    assessor = build_assessor_from_settings(settings, llm=None)
    assert isinstance(assessor, ScriptedEvidenceAssessor)


def test_fake_llm_fallback_also_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    from vikingrag.providers.llm.fake import FakeLLMProvider

    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "false")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ASSESSOR_PROVIDER", "openai_compatible")
    clear_settings_cache()
    settings = Settings()
    with pytest.raises(NotImplementedCapabilityError, match="evidence_assessor"):
        build_assessor_from_settings(settings, llm=FakeLLMProvider())
