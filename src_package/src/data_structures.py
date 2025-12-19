from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Union
from enum import Enum
import numpy as np


class ModalityType(Enum):
    """Types of modalities"""
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    CHART = "chart"


class OperationType(Enum):
    """Types of operations in queries"""
    COMPARE = "compare"
    ANALYZE = "analyze"
    SUMMARIZE = "summarize"
    EXTRACT = "extract"
    COUNT = "count"
    CALCULATE = "calculate"


@dataclass
class IRI:
    """Information Requirement Intent - structured query representation"""
    entities: List[str]
    attributes: List[str]
    operations: List[str]
    temporal_context: Optional[str] = None
    required_modalities: List[str] = None
    constraints: Dict[str, Any] = None

    def __post_init__(self):
        if self.required_modalities is None:
            self.required_modalities = ["text"]
        if self.constraints is None:
            self.constraints = {}

    def to_dict(self) -> Dict:
        return {
            "entities": self.entities,
            "attributes": self.attributes,
            "operations": self.operations,
            "temporal_context": self.temporal_context,
            "required_modalities": self.required_modalities,
            "constraints": self.constraints
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "IRI":
        return cls(**data)


@dataclass
class Document:
    """Document representation for retrieval"""
    doc_id: str
    content: Union[str, np.ndarray]  # text or image array
    modality: ModalityType
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    relevance_score: Optional[float] = None

    def __hash__(self):
        return hash(self.doc_id)

    def __eq__(self, other):
        if isinstance(other, Document):
            return self.doc_id == other.doc_id
        return False

    def get_token_count(self) -> int:
        """Estimate token count for the document"""
        if self.modality == ModalityType.TEXT:
            return len(self.content.split()) * 1.3
        elif self.modality == ModalityType.IMAGE:
            return 85  # Approximate tokens for CLIP encoding
        else:
            return 50

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "content": self.content if isinstance(self.content, str) else "image_array",
            "modality": self.modality.value,
            "metadata": self.metadata,
            "relevance_score": self.relevance_score
        }


@dataclass
class ConversationTurn:
    """Single turn in a multi-turn conversation"""
    turn_id: int
    query: str
    response: str
    retrieved_documents: List[Document]
    iri: Optional[IRI] = None
    timestamp: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "turn_id": self.turn_id,
            "query": self.query,
            "response": self.response,
            "retrieved_documents": [doc.to_dict() for doc in self.retrieved_documents],
            "iri": self.iri.to_dict() if self.iri else None,
            "timestamp": self.timestamp
        }


@dataclass
class Conversation:
    """Complete multi-turn conversation"""
    conversation_id: str
    turns: List[ConversationTurn]
    metadata: Dict[str, Any]

    def get_history(self, max_turns: int = 5) -> List[ConversationTurn]:
        """Get recent conversation history"""
        return self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns

    def get_all_retrieved_docs(self) -> List[Document]:
        """Get all documents retrieved in the conversation"""
        docs = []
        for turn in self.turns:
            docs.extend(turn.retrieved_documents)
        return docs

    def to_dict(self) -> Dict:
        return {
            "conversation_id": self.conversation_id,
            "turns": [turn.to_dict() for turn in self.turns],
            "metadata": self.metadata
        }


@dataclass
class EvaluationResult:
    """Results from evaluation"""
    metric_name: str
    value: float
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SetSelectionResult:
    """Result of set selection optimization"""
    selected_documents: List[Document]
    objective_score: float
    component_scores: Dict[str, float]
    optimization_method: str
    time_taken: float
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}