"""
Information Coverage Metrics for Set Selection
Measures how well selected documents cover required information without redundancy
"""

import numpy as np
from typing import List, Set, Dict, Any
from collections import defaultdict
from loguru import logger

from .data_structures import Document, IRI


class InformationCoverageTracker:
    """
    Track information coverage during document selection

    Key insight from SETR paper:
    - Traditional reranking: 19.33% information coverage
    - SETR: 36.49% information coverage
    - Goal: Maximize NEW information, minimize redundancy
    """

    def __init__(self, iri: IRI):
        """
        Initialize coverage tracker

        Args:
            iri: Information requirements to track
        """
        self.iri = iri

        # Track which requirements are covered
        self.entity_coverage = defaultdict(set)  # entity -> set of doc_ids covering it
        self.attribute_coverage = defaultdict(set)
        self.operation_coverage = defaultdict(set)

        # Track unique information per document
        self.doc_unique_info = {}  # doc_id -> set of unique info pieces

        # Track coverage evolution
        self.coverage_history = []

    def compute_document_value(
        self,
        doc: Document,
        already_selected: Set[str]
    ) -> Dict[str, Any]:
        """
        Compute how much NEW information this document provides

        Returns dict with:
        - new_entity_coverage: # of new entities covered
        - new_attribute_coverage: # of new attributes covered
        - redundancy_penalty: amount of duplicate info
        - net_information_gain: final value
        """
        # Check what this document covers
        doc_entities = self._get_covered_entities(doc)
        doc_attributes = self._get_covered_attributes(doc)

        # Calculate NEW coverage (not already in selected docs)
        new_entities = set()
        for entity in doc_entities:
            if not self.entity_coverage[entity] or \
               not any(doc_id in already_selected for doc_id in self.entity_coverage[entity]):
                new_entities.add(entity)

        new_attributes = set()
        for attr in doc_attributes:
            if not self.attribute_coverage[attr] or \
               not any(doc_id in already_selected for doc_id in self.attribute_coverage[attr]):
                new_attributes.add(attr)

        # Calculate redundancy
        redundancy = 0.0
        if already_selected:
            # Check overlap with already selected documents
            for selected_id in already_selected:
                if selected_id in self.doc_unique_info:
                    selected_info = self.doc_unique_info[selected_id]
                    current_info = doc_entities.union(doc_attributes)
                    overlap = len(selected_info.intersection(current_info))
                    redundancy += overlap / max(len(selected_info), 1)

            redundancy = redundancy / len(already_selected)

        # Net information gain (following SETR paper's approach)
        new_entity_value = len(new_entities) * 1.0  # Entities are most important
        new_attribute_value = len(new_attributes) * 0.7  # Attributes add detail
        redundancy_penalty = redundancy * 0.5  # Penalty for duplicate info

        net_gain = new_entity_value + new_attribute_value - redundancy_penalty

        return {
            "new_entity_coverage": len(new_entities),
            "new_attribute_coverage": len(new_attributes),
            "redundancy_penalty": redundancy,
            "net_information_gain": net_gain,
            "covered_entities": list(new_entities),
            "covered_attributes": list(new_attributes)
        }

    def update_coverage(self, doc: Document):
        """
        Update coverage after selecting a document
        """
        doc_entities = self._get_covered_entities(doc)
        doc_attributes = self._get_covered_attributes(doc)

        # Update coverage tracking
        for entity in doc_entities:
            self.entity_coverage[entity].add(doc.doc_id)

        for attr in doc_attributes:
            self.attribute_coverage[attr].add(doc.doc_id)

        # Store unique info for this document
        self.doc_unique_info[doc.doc_id] = doc_entities.union(doc_attributes)

        # Track coverage evolution
        self.coverage_history.append({
            "doc_id": doc.doc_id,
            "total_entities_covered": len(self.entity_coverage),
            "total_attributes_covered": len(self.attribute_coverage),
            "coverage_ratio": self.get_coverage_ratio()
        })

    def _get_covered_entities(self, doc: Document) -> Set[str]:
        """
        Check which required entities this document covers
        """
        if doc.modality.value != "text":
            return set()

        content_lower = doc.content.lower()
        covered = set()

        for entity in self.iri.entities:
            # Exact match or partial match for multi-word entities
            entity_lower = entity.lower()
            if entity_lower in content_lower:
                covered.add(entity)
            elif len(entity.split()) > 1:
                # Multi-word entity - check if all words present
                words = entity.split()
                if all(word.lower() in content_lower for word in words):
                    covered.add(entity)

        return covered

    def _get_covered_attributes(self, doc: Document) -> Set[str]:
        """
        Check which required attributes this document covers
        """
        if doc.modality.value != "text":
            return set()

        content_lower = doc.content.lower()
        covered = set()

        for attr in self.iri.attributes:
            attr_lower = attr.lower()
            if attr_lower in content_lower:
                covered.add(attr)

        return covered

    def get_coverage_ratio(self) -> float:
        """
        Get current coverage ratio (0 to 1)

        Returns ratio of requirements covered
        """
        total_requirements = len(self.iri.entities) + len(self.iri.attributes)
        if total_requirements == 0:
            return 1.0

        covered_requirements = len(self.entity_coverage) + len(self.attribute_coverage)
        return min(1.0, covered_requirements / total_requirements)

    def get_uncovered_requirements(self) -> Dict[str, List[str]]:
        """
        Get requirements that are not yet covered
        """
        uncovered_entities = [e for e in self.iri.entities if e not in self.entity_coverage]
        uncovered_attributes = [a for a in self.iri.attributes if a not in self.attribute_coverage]

        return {
            "entities": uncovered_entities,
            "attributes": uncovered_attributes
        }

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get overall coverage statistics
        """
        return {
            "entity_coverage_ratio": len(self.entity_coverage) / max(len(self.iri.entities), 1),
            "attribute_coverage_ratio": len(self.attribute_coverage) / max(len(self.iri.attributes), 1),
            "overall_coverage": self.get_coverage_ratio(),
            "num_documents_used": len(self.doc_unique_info),
            "coverage_history": self.coverage_history,
            "avg_redundancy": self._calculate_avg_redundancy()
        }

    def _calculate_avg_redundancy(self) -> float:
        """
        Calculate average redundancy across selected documents
        """
        if len(self.doc_unique_info) < 2:
            return 0.0

        total_overlap = 0.0
        comparisons = 0

        doc_ids = list(self.doc_unique_info.keys())
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                info1 = self.doc_unique_info[doc_ids[i]]
                info2 = self.doc_unique_info[doc_ids[j]]

                overlap = len(info1.intersection(info2))
                total_overlap += overlap / max(len(info1), len(info2), 1)
                comparisons += 1

        return total_overlap / comparisons if comparisons > 0 else 0.0


def test_information_coverage():
    """Test information coverage tracking"""
    from .data_structures import ModalityType

    # Create test IRI
    iri = IRI(
        entities=["machine learning", "deep learning", "neural networks"],
        attributes=["accuracy", "training", "performance"],
        operations=["compare", "analyze"]
    )

    # Create test documents
    docs = [
        Document(
            doc_id="doc1",
            content="Machine learning uses algorithms to learn from data and improve accuracy.",
            modality=ModalityType.TEXT,
            relevance_score=0.9
        ),
        Document(
            doc_id="doc2",
            content="Deep learning is based on neural networks with multiple layers for training.",
            modality=ModalityType.TEXT,
            relevance_score=0.85
        ),
        Document(
            doc_id="doc3",
            content="Machine learning and deep learning both aim to improve model performance.",
            modality=ModalityType.TEXT,
            relevance_score=0.8
        ),
    ]

    # Initialize tracker
    tracker = InformationCoverageTracker(iri)

    print("=" * 60)
    print("INFORMATION COVERAGE TEST")
    print("=" * 60)

    print(f"\nRequired entities: {iri.entities}")
    print(f"Required attributes: {iri.attributes}")

    # Simulate document selection
    selected_ids = set()

    for i, doc in enumerate(docs, 1):
        print(f"\n--- Document {i}: {doc.doc_id} ---")
        print(f"Content: {doc.content[:80]}...")

        # Compute value
        value = tracker.compute_document_value(doc, selected_ids)
        print(f"  New entities covered: {value['covered_entities']}")
        print(f"  New attributes covered: {value['covered_attributes']}")
        print(f"  Redundancy penalty: {value['redundancy_penalty']:.3f}")
        print(f"  Net information gain: {value['net_information_gain']:.3f}")

        # Update coverage
        tracker.update_coverage(doc)
        selected_ids.add(doc.doc_id)

        print(f"  Overall coverage: {tracker.get_coverage_ratio():.2%}")

    # Final statistics
    print("\n" + "=" * 60)
    print("FINAL STATISTICS")
    print("=" * 60)
    stats = tracker.get_statistics()
    print(f"Entity coverage: {stats['entity_coverage_ratio']:.2%}")
    print(f"Attribute coverage: {stats['attribute_coverage_ratio']:.2%}")
    print(f"Overall coverage: {stats['overall_coverage']:.2%}")
    print(f"Average redundancy: {stats['avg_redundancy']:.3f}")

    uncovered = tracker.get_uncovered_requirements()
    if uncovered['entities'] or uncovered['attributes']:
        print(f"\nUncovered requirements:")
        if uncovered['entities']:
            print(f"  Entities: {uncovered['entities']}")
        if uncovered['attributes']:
            print(f"  Attributes: {uncovered['attributes']}")
    else:
        print("\n✅ All requirements covered!")


if __name__ == "__main__":
    test_information_coverage()
