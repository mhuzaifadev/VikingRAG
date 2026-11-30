"""Stable public package surface (ADR 0006)."""

from __future__ import annotations

import vikingrag as vr


def test_public_exports_importable() -> None:
    assert vr.VikingRAGClient is not None
    assert vr.DocumentRef is not None
    assert vr.ExecutionMode.VIKINGRAG.value == "vikingrag"
    assert vr.LearningPolicy.FROZEN.value == "frozen"
    assert vr.AnswerRequest is not None
    assert vr.AnswerResponse is not None
    assert vr.AnswerStatus is not None
    assert vr.DocumentId is not None
    assert vr.ExplainResult is not None
    assert vr.IndexResult is not None
    assert vr.Settings is not None
    assert callable(vr.get_settings)
    assert vr.NotImplementedCapabilityError is not None
    assert vr.DocumentNotFound is not None
    assert vr.ScopeDeniedError is not None
    assert vr.BudgetExhaustedError is not None
    for name in vr.__all__:
        assert hasattr(vr, name)
