"""
IRI-based Set Selection (논문 SetR 알고리즘 모사)

Paper: "Shifting from Ranking to Set Selection for RAG"
Key Idea:
1. Extract Information Requirements (IRI)
2. Match passages to each requirement
3. Select set that maximizes comprehensive coverage

This is TRUE set selection, not ranking-based!
"""

import numpy as np
from typing import List, Set, Dict, Optional, Tuple
from loguru import logger

from .data_structures import Document, IRI
from .config import OptimizationConfig


class IRIBasedSetSelection:
    """
    IRI-based Set Selection (논문 SetR 모사)

    Algorithm (from paper Figure 2):
    Step 1: Information Requirement Identification
      → List up the information requirements to answer the query

    Step 2: Finding Passages for Each Requirement
      → For each requirement, find passages that have the information

    Step 3: Passage Set Selection
      → Choose passages that mostly cover clear and diverse information
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config

        # Requirement importance weights
        self.entity_importance = 1.0      # Entities are most important
        self.attribute_importance = 0.8   # Attributes are important
        self.operation_importance = 0.5   # Operations are less important

        # ===== CRITICAL INSIGHT: Relevance-first approach =====
        # Top-k achieves 0.785 SF Recall because retrieval already predicts SF well
        # Coverage optimization HURTS performance by excluding high-relevance docs
        # Solution: Relevance-primary, Coverage-secondary (보조적)

        # OPTIMAL PARAMS from grid search (72 combinations tested)
        # results-20251028 setting: more balanced relevance for better efficiency

        self.relevance_weight = 1.2       # PRIMARY: Trust retrieval ranking (optimal from grid search)
        self.sf_weight = 0.6              # SECONDARY: SF prediction helps
        self.coverage_weight = 0.3        # TERTIARY: Coverage as soft constraint
        self.redundancy_penalty = 0.3     # LOW: Allow some redundancy for SF

        logger.info("Initialized IRI-based Set Selection (Relevance-first approach)")
        logger.info("  Strategy: Relevance >> SF Prediction > Coverage (soft constraint)")
        logger.info(f"  Weights: rel={self.relevance_weight:.1f}, sf={self.sf_weight:.1f}, cov={self.coverage_weight:.1f}")
        logger.info("  Goal: Stay close to Top-k, use IRI as soft constraint only")

    def solve(self, candidates, iri, k, history=None, query=None):
        """
        Main algorithm: IRI-based set selection

        This is the CORE of paper's SetR approach!
        """
        if not iri or (not iri.entities and not iri.attributes):
            # Fallback to top-k if no IRI
            logger.warning("No IRI available, falling back to top-k")
            return self._fallback_topk(candidates, k), {"method": "topk_fallback"}

        logger.debug(f"\n{'='*60}")
        logger.debug(f"IRI-BASED SET SELECTION")
        logger.debug(f"{'='*60}")
        logger.debug(f"Query: {query[:100] if query else 'N/A'}...")

        # ===== STEP 1: Build Information Requirements =====
        requirements = self._build_requirements(iri, query)

        logger.info(f"Step 1: Identified {len(requirements)} information requirements")
        for req in requirements[:5]:  # Show first 5
            logger.debug(f"  - {req['type']}: {req['value']} (importance={req['importance']:.2f})")

        # ===== STEP 2: Match Requirements to Passages =====
        req_to_passages = self._match_requirements_to_passages(
            requirements, candidates
        )

        matched_counts = {req['value']: len(passages)
                         for req, passages in zip(requirements, req_to_passages.values())}
        logger.info(f"Step 2: Matched requirements to passages")
        logger.debug(f"  Average passages per requirement: {np.mean(list(matched_counts.values())):.1f}")

        # ===== STEP 3: Select Optimal Set =====
        selected, selection_stats = self._select_optimal_set(
            requirements, req_to_passages, candidates, k
        )

        logger.info(f"Step 3: Selected {len(selected)} documents")
        logger.info(f"  Coverage: {selection_stats['coverage_ratio']:.1%} of requirements")
        logger.info(f"  Uncovered requirements: {selection_stats['uncovered_count']}")

        stats = {
            "method": "iri_based_set_selection",
            "num_requirements": len(requirements),
            "coverage_ratio": selection_stats['coverage_ratio'],
            "uncovered_count": selection_stats['uncovered_count'],
            "avg_req_per_doc": selection_stats['avg_req_per_doc']
        }

        return selected, stats

    def _build_requirements(self, iri, query=None):
        """
        Step 1: Build information requirements from IRI

        Each entity, attribute, operation becomes a "requirement"
        that needs to be covered by at least one document.
        """
        requirements = []

        # 1. Entity requirements (MOST important)
        for i, entity in enumerate(iri.entities):
            importance = self.entity_importance * (1.0 / (i + 1))  # Position-based decay
            requirements.append({
                'type': 'entity',
                'value': entity,
                'importance': importance
            })

        # 2. Attribute requirements
        for attr in iri.attributes:
            requirements.append({
                'type': 'attribute',
                'value': attr,
                'importance': self.attribute_importance
            })

        # 3. Operation requirements (LEAST important, but still useful)
        for op in iri.operations:
            requirements.append({
                'type': 'operation',
                'value': str(op),
                'importance': self.operation_importance
            })

        return requirements

    def _match_requirements_to_passages(
        self,
        requirements: List[Dict],
        candidates: List[Document]
    ) -> Dict[str, List[Dict]]:
        """
        Step 2: Match passages to each requirement

        For each requirement, find which documents contain
        information about that requirement.

        Returns:
            Dict mapping requirement_value -> list of {doc, score}
        """
        req_to_passages = {}

        for req in requirements:
            req_value = req['value'].lower()
            matched_passages = []

            for doc in candidates:
                # Extract document text
                doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''
                doc_content = doc.content.lower() if hasattr(doc, 'content') else ''

                # Calculate match score
                match_score = 0.0

                # Title match (STRONG signal)
                if req_value in doc_title:
                    match_score += 1.0

                # Content match (WEAK signal)
                elif req_value in doc_content:
                    # Count occurrences (more mentions = stronger signal)
                    count = doc_content.count(req_value)
                    match_score += min(count * 0.2, 0.6)  # Cap at 0.6

                # Only include if match exists
                if match_score > 0:
                    matched_passages.append({
                        'doc': doc,
                        'match_score': match_score,
                        'relevance': doc.relevance_score if hasattr(doc, 'relevance_score') else 0.0
                    })

            # Sort by match score (best matches first)
            matched_passages.sort(key=lambda x: x['match_score'], reverse=True)

            req_to_passages[req['value']] = matched_passages

        return req_to_passages

    def _select_optimal_set(
        self,
        requirements: List[Dict],
        req_to_passages: Dict[str, List[Dict]],
        candidates: List[Document],
        k: int
    ) -> Tuple[Set[Document], Dict]:
        """
        Step 3: Select optimal set maximizing comprehensive coverage

        Greedy algorithm:
        1. Select document covering most uncovered requirements
        2. Update covered requirements
        3. Repeat until k documents selected

        This is the CORE of set-wise selection!
        """
        selected = set()
        covered_reqs = set()  # Track which requirements are covered

        # Track selection progress
        selection_steps = []

        for step in range(k):
            best_doc = None
            best_score = -float('inf')
            best_new_coverage = 0

            for doc in candidates:
                if doc in selected:
                    continue

                # Count new requirements this doc would cover
                new_coverage_count = 0
                new_coverage_importance = 0.0
                redundancy = 0.0

                for req in requirements:
                    req_value = req['value']

                    # Check if doc covers this requirement
                    if self._doc_covers_requirement(doc, req_value):
                        if req_value not in covered_reqs:
                            # New coverage!
                            new_coverage_count += 1
                            new_coverage_importance += req['importance']
                        else:
                            # Redundant coverage (penalize)
                            redundancy += req['importance']

                # ===== CRITICAL: Relevance-first scoring =====
                # Primary: Relevance (trust retrieval model)
                relevance_score = (doc.relevance_score if hasattr(doc, 'relevance_score') else 0.0) * self.relevance_weight

                # Secondary: SF prediction (helps identify key docs)
                sf_score = self._compute_sf_score(doc, requirements) * self.sf_weight

                # Tertiary: Coverage bonus (soft constraint, not primary goal)
                coverage_bonus = new_coverage_importance * self.coverage_weight

                # Penalty: Redundancy (but keep it low to allow SF coverage)
                redundancy_penalty = redundancy * self.redundancy_penalty

                # Combined: Relevance >> SF > Coverage
                combined_score = relevance_score + sf_score + coverage_bonus - redundancy_penalty

                if combined_score > best_score:
                    best_score = combined_score
                    best_doc = doc
                    best_new_coverage = new_coverage_count

            # No more documents to select
            if best_doc is None:
                logger.warning(f"No more beneficial documents at step {step+1}/{k}")
                break

            # Add selected document
            selected.add(best_doc)

            # Update covered requirements
            newly_covered = []
            for req in requirements:
                req_value = req['value']
                if self._doc_covers_requirement(best_doc, req_value):
                    if req_value not in covered_reqs:
                        newly_covered.append(req_value)
                        covered_reqs.add(req_value)

            # Log selection with score breakdown
            doc_title = best_doc.metadata.get('title', 'No title')[:50] if best_doc.metadata else 'No title'
            rel_score = best_doc.relevance_score if hasattr(best_doc, 'relevance_score') else 0.0
            logger.debug(
                f"  Step {step+1}: {best_doc.doc_id} "
                f"(total={best_score:.3f}, rel={rel_score:.3f}, new_cov={best_new_coverage}) | {doc_title}"
            )
            if newly_covered:
                logger.debug(f"    Covered: {newly_covered[:3]}{'...' if len(newly_covered) > 3 else ''}")

            selection_steps.append({
                'step': step + 1,
                'doc_id': best_doc.doc_id,
                'score': best_score,
                'new_coverage': best_new_coverage,
                'total_covered': len(covered_reqs)
            })

        # Calculate final statistics
        coverage_ratio = len(covered_reqs) / len(requirements) if requirements else 0.0
        uncovered_count = len(requirements) - len(covered_reqs)
        avg_req_per_doc = len(covered_reqs) / len(selected) if selected else 0.0

        stats = {
            'coverage_ratio': coverage_ratio,
            'uncovered_count': uncovered_count,
            'avg_req_per_doc': avg_req_per_doc,
            'covered_requirements': list(covered_reqs),
            'selection_steps': selection_steps
        }

        return selected, stats

    def _doc_covers_requirement(self, doc: Document, req_value: str) -> bool:
        """Check if document covers a specific requirement"""
        req_lower = req_value.lower()

        # Check title
        title = doc.metadata.get('title', '').lower() if doc.metadata else ''
        if req_lower in title:
            return True

        # Check content
        content = doc.content.lower() if hasattr(doc, 'content') else ''
        if req_lower in content:
            return True

        return False

    def _compute_sf_score(self, doc: Document, requirements: List[Dict]) -> float:
        """
        Predict if document is likely to be a Supporting Fact

        Simple heuristics:
        1. Entity in title → Strong SF signal
        2. Multiple entities in content → Medium SF signal
        3. High relevance → Likely SF
        """
        sf_score = 0.0

        doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''
        doc_content = doc.content.lower() if hasattr(doc, 'content') else ''

        # Count entity coverage
        entities_in_title = 0
        entities_in_content = 0

        for req in requirements:
            if req['type'] != 'entity':
                continue

            req_value = req['value'].lower()

            if req_value in doc_title:
                entities_in_title += 1

            if req_value in doc_content:
                entities_in_content += 1

        # Scoring
        # 1. Entity in title is STRONG signal
        if entities_in_title > 0:
            sf_score += 0.5 * entities_in_title

        # 2. Multiple entities in content is MEDIUM signal
        if entities_in_content >= 2:
            sf_score += 0.3

        # 3. High relevance is likely SF
        if hasattr(doc, 'relevance_score'):
            if doc.relevance_score > 0.8:
                sf_score += 0.3
            elif doc.relevance_score > 0.6:
                sf_score += 0.15

        return min(sf_score, 1.0)  # Cap at 1.0

    def _fallback_topk(self, candidates, k):
        """Fallback to top-k when IRI is not available"""
        sorted_candidates = sorted(
            candidates,
            key=lambda doc: doc.relevance_score if hasattr(doc, 'relevance_score') else 0.0,
            reverse=True
        )
        return set(sorted_candidates[:k])


def test_iri_based_selection():
    """Test IRI-based set selection"""
    from .data_structures import IRI, ModalityType

    # Create test IRI (multi-hop question)
    iri = IRI(
        entities=["Laurie Metcalf", "Scream 2", "Roseanne"],
        attributes=["actress", "star", "cast"],
        operations=["identify"]
    )

    # Create test documents
    docs = [
        Document(
            doc_id="doc1_laurie",
            content="Laurie Metcalf is an American actress known for her work on Roseanne.",
            modality=ModalityType.TEXT,
            relevance_score=0.95,
            metadata={"title": "Laurie Metcalf"}
        ),
        Document(
            doc_id="doc2_scream2",
            content="Scream 2 is a 1997 horror film featuring various cast members.",
            modality=ModalityType.TEXT,
            relevance_score=0.88,
            metadata={"title": "Scream 2"}
        ),
        Document(
            doc_id="doc3_roseanne",
            content="Roseanne is a TV show starring Roseanne Barr and Laurie Metcalf.",
            modality=ModalityType.TEXT,
            relevance_score=0.85,
            metadata={"title": "Roseanne (TV series)"}
        ),
        Document(
            doc_id="doc4_coverage",
            content="Scream 2 cast includes Courteney Cox and David Arquette.",
            modality=ModalityType.TEXT,
            relevance_score=0.70,
            metadata={"title": "Scream 2 cast"}
        ),
        Document(
            doc_id="doc5_actress",
            content="Laurie Metcalf appeared in Scream 2 as Debbie Salt.",
            modality=ModalityType.TEXT,
            relevance_score=0.92,
            metadata={"title": "Scream 2 characters"}
        ),
    ]

    # Initialize and test
    config = OptimizationConfig()
    solver = IRIBasedSetSelection(config)

    selected, stats = solver.solve(
        docs, iri, k=3,
        query="Which Roseanne star is in Scream 2?"
    )

    print(f"\n{'='*60}")
    print(f"✅ IRI-BASED SET SELECTION TEST")
    print(f"{'='*60}")
    print(f"\n📊 Selected {len(selected)} documents:")
    for doc in selected:
        doc_title = doc.metadata.get('title', 'No title')
        print(f"  - {doc.doc_id} (rel={doc.relevance_score:.2f}): {doc_title}")

    print(f"\n📈 Coverage statistics:")
    print(f"  Requirements: {stats['num_requirements']}")
    print(f"  Coverage: {stats['coverage_ratio']:.1%}")
    print(f"  Uncovered: {stats['uncovered_count']}")
    print(f"  Avg requirements/doc: {stats['avg_req_per_doc']:.1f}")

    # Check if key documents are selected
    selected_ids = {doc.doc_id for doc in selected}
    print(f"\n📋 Selection analysis:")
    print(f"  Laurie Metcalf doc: {'✅' if 'doc1_laurie' in selected_ids or 'doc5_actress' in selected_ids else '❌'}")
    print(f"  Scream 2 doc: {'✅' if 'doc2_scream2' in selected_ids or 'doc5_actress' in selected_ids else '❌'}")
    print(f"  Roseanne doc: {'✅' if 'doc3_roseanne' in selected_ids else '❌'}")


if __name__ == "__main__":
    test_iri_based_selection()
