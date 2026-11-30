"""VikingRAG: production hierarchical retrieval platform."""

from vikingrag.application.answer.stream import StreamEvent, StreamEventType
from vikingrag.application.experience.explain import ExplainResult
from vikingrag.application.indexing import IndexResult
from vikingrag.client import DocumentRef, VikingRAGClient
from vikingrag.domain.errors import (
    BudgetExhaustedError,
    DocumentNotFound,
    NotImplementedCapabilityError,
    ScopeDeniedError,
)
from vikingrag.domain.models.answer import (
    AnswerRequest,
    AnswerResponse,
    AnswerStatus,
    ExecutionMode,
)
from vikingrag.domain.models.document import DocumentId
from vikingrag.domain.models.experience import LearningPolicy
from vikingrag.settings.config import Settings, get_settings

__version__ = "0.6.0"

__all__ = [
    "AnswerRequest",
    "AnswerResponse",
    "AnswerStatus",
    "BudgetExhaustedError",
    "DocumentId",
    "DocumentNotFound",
    "DocumentRef",
    "ExecutionMode",
    "ExplainResult",
    "IndexResult",
    "LearningPolicy",
    "NotImplementedCapabilityError",
    "ScopeDeniedError",
    "Settings",
    "StreamEvent",
    "StreamEventType",
    "VikingRAGClient",
    "__version__",
    "get_settings",
]
