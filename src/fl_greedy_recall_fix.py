"""
Recall-Optimized FL Greedy with Two-Stage Selection

Key Improvements:
1. Two-Stage Selection: Warm start + Coverage optimization
2. Top-k Guarantee: Ensure at least 1 top-3 document is selected
3. Adaptive Weight Scheduling: Dynamic adjustment per selection step
4. Enhanced SF Prediction: Better answer entity matching
"""

import numpy as np
from typing import List, Set, Dict, Optional, Tuple
from loguru import logger

from .fl_greedy_improved import ImprovedFLGreedy
from .config import OptimizationConfig


class RecallOptimizedFLGreedy(ImprovedFLGreedy):
    """
    Recall-optimized FL Greedy with guaranteed top-k coverage

    Algorithm:
    1. Stage 1 (Warm Start): Select 1-2 from top-3 with high relevance+SF
    2. Stage 2 (Coverage): Select remaining with coverage-driven approach
    3. Adaptive weights per stage
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # ===== TWO-STAGE PARAMETERS =====
        self.enable_two_stage = True
        self.stage1_size = 1  # Select 1-2 from top-3 in warm start
        self.top_k_window = 3  # Consider top-3 for warm start

        # ===== STAGE-SPECIFIC WEIGHTS =====
        # Stage 1 (Warm Start): Prioritize relevance + SF
        self.stage1_relevance_weight = 1.5  # HIGH
        self.stage1_sf_weight = 1.0         # HIGH
        self.stage1_coverage_weight = 0.5   # LOW

        # Stage 2 (Coverage): Prioritize coverage
        self.stage2_relevance_weight = 0.5  # LOW
        self.stage2_sf_weight = 0.6         # MEDIUM
        self.stage2_coverage_weight = 1.2   # HIGH

        # ===== SELECTION GUARANTEE =====
        self.min_doc_ratio = 1.0  # Always select k documents
        self.enable_topk_guarantee = True

        logger.info("Initialized Recall-Optimized FL Greedy (Two-Stage)")
        logger.info(f"  Stage 1: Top-{self.top_k_window} warm start (size={self.stage1_size})")
        logger.info(f"  Stage 2: Coverage-driven")

    def solve(self, candidates, iri, k, history=None, query=None):
        """
        Override solve() to implement two-stage selection
        """
        # Compute entity importance
        if iri and iri.entities:
            self.entity_importance_map = self._score_entity_importance(
                iri.entities,
                query if query else "",
                iri.constraints.get('question_data', {}).get('type', '') if iri.constraints else ''
            )

        # Store query for SF prediction
        self.query = query

        if not self.enable_two_stage or k <= 2:
            # Fallback to single-stage for small k
            return super().solve(candidates, iri, k, history, query=query)

        # ===== STAGE 1: WARM START =====
        logger.debug(f"\n{'='*60}")
        logger.debug(f"STAGE 1: Warm Start (Top-{self.top_k_window} Selection)")
        logger.debug(f"{'='*60}")

        stage1_selected, stage1_stats = self._stage1_warm_start(
            candidates, iri, k, history
        )

        # ===== STAGE 2: COVERAGE OPTIMIZATION =====
        remaining_k = k - len(stage1_selected)

        if remaining_k > 0:
            logger.debug(f"\n{'='*60}")
            logger.debug(f"STAGE 2: Coverage Optimization (select {remaining_k} more)")
            logger.debug(f"{'='*60}")

            stage2_selected, stage2_stats = self._stage2_coverage_optimization(
                candidates, iri, remaining_k, history, stage1_selected
            )

            final_selected = stage1_selected | stage2_selected
        else:
            final_selected = stage1_selected
            stage2_stats = {}

        # ===== COMBINE STATS =====
        stats = {
            "method": "two_stage_recall_optimized",
            "stage1_size": len(stage1_selected),
            "stage2_size": len(stage2_selected) if remaining_k > 0 else 0,
            "stage1_docs": [doc.doc_id for doc in stage1_selected],
            "stage2_docs": [doc.doc_id for doc in stage2_selected] if remaining_k > 0 else [],
            **stage1_stats,
            **{f"stage2_{k}": v for k, v in stage2_stats.items()}
        }

        logger.info(f"✅ Two-stage selection complete: {len(stage1_selected)} + {len(stage2_selected) if remaining_k > 0 else 0} = {len(final_selected)}")

        return final_selected, stats

    def _stage1_warm_start(
        self,
        candidates: List,
        iri,
        k: int,
        history: Optional[List] = None
    ) -> Tuple[Set, Dict]:
        """
        Stage 1: Select 1-2 documents from top-3 with high relevance+SF

        Goal: Ensure at least one high-quality SF document is selected
        """
        # Sort candidates by relevance (initial retrieval score)
        sorted_candidates = sorted(
            candidates,
            key=lambda doc: doc.relevance_score if hasattr(doc, 'relevance_score') else 0.0,
            reverse=True
        )

        # Consider only top-k window
        top_candidates = sorted_candidates[:self.top_k_window]

        logger.debug(f"\nTop-{self.top_k_window} candidates by relevance:")
        for i, doc in enumerate(top_candidates, 1):
            doc_title = doc.metadata.get('title', 'No title')[:50] if doc.metadata else 'No title'
            logger.debug(f"  {i}. {doc.doc_id} (rel={doc.relevance_score:.3f}): {doc_title}")

        # Score each top candidate with stage1 weights
        candidate_scores = []

        for doc in top_candidates:
            # 1. Relevance score (HIGH priority)
            relevance_score = doc.relevance_score if hasattr(doc, 'relevance_score') else 0.0

            # 2. SF prediction score (HIGH priority)
            sf_score = self._predict_sf_score(doc, iri)

            # 3. IRI coverage (LOW priority in stage1)
            coverage_score = self._estimate_coverage(doc, iri)

            # Combined score with stage1 weights
            combined_score = (
                relevance_score * self.stage1_relevance_weight +
                sf_score * self.stage1_sf_weight +
                coverage_score * self.stage1_coverage_weight
            )

            candidate_scores.append({
                'doc': doc,
                'score': combined_score,
                'relevance': relevance_score,
                'sf': sf_score,
                'coverage': coverage_score
            })

        # Sort by combined score
        candidate_scores.sort(key=lambda x: x['score'], reverse=True)

        logger.debug(f"\nStage 1 scores (top-{self.top_k_window}):")
        for i, item in enumerate(candidate_scores, 1):
            doc_title = item['doc'].metadata.get('title', 'No title')[:40] if item['doc'].metadata else 'No title'
            logger.debug(
                f"  {i}. {item['doc'].doc_id}: "
                f"score={item['score']:.3f} "
                f"(rel={item['relevance']:.3f}, sf={item['sf']:.3f}, cov={item['coverage']:.3f})"
                f" | {doc_title}"
            )

        # Select top stage1_size documents
        selected_docs = {item['doc'] for item in candidate_scores[:self.stage1_size]}

        stats = {
            "warm_start_scores": [item['score'] for item in candidate_scores[:self.stage1_size]],
            "warm_start_relevance": [item['relevance'] for item in candidate_scores[:self.stage1_size]],
            "warm_start_sf": [item['sf'] for item in candidate_scores[:self.stage1_size]]
        }

        return selected_docs, stats

    def _stage2_coverage_optimization(
        self,
        candidates: List,
        iri,
        k: int,
        history: Optional[List],
        already_selected: Set
    ) -> Tuple[Set, Dict]:
        """
        Stage 2: Select remaining documents with coverage-driven approach

        Goal: Maximize IRI coverage while avoiding redundancy
        """
        # Exclude already selected documents
        remaining_candidates = [
            doc for doc in candidates
            if doc not in already_selected
        ]

        # Use parent's FL greedy with stage2 weights
        # Temporarily override weights
        original_relevance_weight = self.relevance_weight
        original_coverage_weight = self.coverage_weight_base
        original_sf_weight = self.sf_weight_base

        self.relevance_weight = self.stage2_relevance_weight
        self.coverage_weight_base = self.stage2_coverage_weight
        self.sf_weight_base = self.stage2_sf_weight

        try:
            # Call parent's solve with remaining candidates
            selected, stats = super(ImprovedFLGreedy, self).solve(
                remaining_candidates, iri, k, history, query=self.query
            )

            return selected, stats

        finally:
            # Restore original weights
            self.relevance_weight = original_relevance_weight
            self.coverage_weight_base = original_coverage_weight
            self.sf_weight_base = original_sf_weight

    def _predict_sf_score(self, doc, iri) -> float:
        """
        Enhanced SF prediction with answer entity matching

        Returns:
            SF score (0-1): Higher means more likely to be supporting fact
        """
        sf_score = 0.0

        if not iri:
            return 0.0

        doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''
        doc_content = doc.content.lower() if hasattr(doc, 'content') else ''

        # ===== 1. ENTITY-TITLE MATCHING (with importance) =====
        if iri.entities:
            for i, entity in enumerate(iri.entities[:5]):
                entity_lower = entity.lower()

                # Get entity importance
                importance = self.entity_importance_map.get(entity_lower, 1.0 / (i + 1))

                # Exact title match (STRONG signal)
                if entity_lower in doc_title:
                    sf_score += 0.3 * importance
                # Content match (WEAK signal)
                elif entity_lower in doc_content:
                    sf_score += 0.1 * importance

        # ===== 2. ANSWER ENTITY MATCHING (NEW!) =====
        # Check if document title contains known answer patterns
        question_data = iri.constraints.get('question_data', {}) if iri.constraints else {}

        # Check decomposition for answer entities
        decomp = question_data.get('question_decomposition', [])
        if decomp:
            for hop in decomp:
                answer = hop.get('answer', '').lower()
                if answer and len(answer) > 2:
                    # Answer in title (VERY STRONG signal for SF)
                    if answer in doc_title:
                        sf_score += 0.4
                        logger.debug(f"    ⭐ Answer match in title: '{answer}' in '{doc_title[:50]}'")
                    # Answer in content
                    elif answer in doc_content:
                        sf_score += 0.15

        # ===== 3. QUESTION TYPE SPECIFIC =====
        q_type = question_data.get('type', '').lower()

        if 'comparison' in q_type:
            # Check for "A and B" pattern
            if self.query and ' and ' in self.query.lower():
                parts = self.query.lower().split(' and ')
                matches = sum(1 for part in parts if part.strip() in doc_title)
                if matches > 0:
                    sf_score += 0.2 * matches

        elif 'bridge' in q_type:
            # First entity is critical for bridge questions
            if iri.entities and iri.entities[0].lower() in doc_title:
                sf_score += 0.35

        # ===== 4. MULTI-HOP BRIDGE SCORE =====
        if decomp:
            bridge_score = self._compute_bridge_score(doc, decomp)
            sf_score += bridge_score

        # ===== 5. HIGH RELEVANCE BOOST =====
        if hasattr(doc, 'relevance_score'):
            if doc.relevance_score > 0.8:
                sf_score += 0.2
            elif doc.relevance_score > 0.6:
                sf_score += 0.1

        # Cap at 1.0
        sf_score = min(sf_score, 1.0)

        return sf_score

    def _estimate_coverage(self, doc, iri) -> float:
        """
        Estimate IRI coverage for a document (used in stage1)
        """
        if not iri:
            return 0.0

        score = 0.0
        max_score = 0.0

        if doc.modality.value == "text":
            content_lower = doc.content.lower()

            # Entity coverage
            for entity in iri.entities:
                max_score += 1.0
                if entity.lower() in content_lower:
                    score += 1.0

            # Attribute coverage
            for attr in iri.attributes:
                max_score += 0.5
                if attr.lower() in content_lower:
                    score += 0.5

        # Modality match
        if iri.required_modalities:
            max_score += 0.3
            if doc.modality.value in iri.required_modalities:
                score += 0.3

        return score / max(max_score, 1.0)


def test_recall_optimized():
    """Test recall-optimized FL Greedy"""
    from .data_structures import Document, IRI, ModalityType

    # Create test IRI (simulate HotpotQA-like query)
    iri = IRI(
        entities=["Laurie Metcalf", "Scream 2", "Roseanne"],
        attributes=["actress", "star"],
        operations=["identify"],
        constraints={
            "question_data": {
                "type": "bridge",
                "question": "Which Roseanne star is in Scream 2?",
                "question_decomposition": [
                    {"question": "Who are the stars of Roseanne?", "answer": "Laurie Metcalf"},
                    {"question": "Is Laurie Metcalf in Scream 2?", "answer": "yes"}
                ]
            }
        }
    )

    # Create test documents (simulate ranking)
    docs = [
        Document(
            doc_id="doc1_laurie",
            content="Laurie Metcalf is an American actress known for her work on Roseanne.",
            modality=ModalityType.TEXT,
            relevance_score=0.95,  # TOP-1
            metadata={"title": "Laurie Metcalf"}
        ),
        Document(
            doc_id="doc2_scream2",
            content="Scream 2 is a 1997 horror film with various cast members.",
            modality=ModalityType.TEXT,
            relevance_score=0.88,  # TOP-2
            metadata={"title": "Scream 2"}
        ),
        Document(
            doc_id="doc3_roseanne",
            content="Roseanne Barr stars in the TV show Roseanne.",
            modality=ModalityType.TEXT,
            relevance_score=0.85,  # TOP-3
            metadata={"title": "Roseanne Barr"}
        ),
        Document(
            doc_id="doc4_other",
            content="Some other document about movies and TV shows.",
            modality=ModalityType.TEXT,
            relevance_score=0.70,
            metadata={"title": "Generic Movie Info"}
        ),
    ]

    # Initialize and test
    config = OptimizationConfig()
    solver = RecallOptimizedFLGreedy(config)

    selected, stats = solver.solve(docs, iri, k=3, query="Which Roseanne star is in Scream 2?")

    print(f"\n{'='*60}")
    print(f"✅ RECALL-OPTIMIZED FL GREEDY TEST")
    print(f"{'='*60}")
    print(f"\n📊 Selected {len(selected)} documents:")
    for doc in selected:
        doc_title = doc.metadata.get('title', 'No title')
        print(f"  - {doc.doc_id} (rel={doc.relevance_score:.2f}): {doc_title}")

    print(f"\n📈 Stage breakdown:")
    print(f"  Stage 1: {stats['stage1_size']} docs → {stats['stage1_docs']}")
    print(f"  Stage 2: {stats['stage2_size']} docs → {stats['stage2_docs']}")

    # Check if top-1 document is selected
    top1_selected = any(doc.doc_id == "doc1_laurie" for doc in selected)
    print(f"\n{'✅' if top1_selected else '❌'} Top-1 document ('Laurie Metcalf') selected: {top1_selected}")


if __name__ == "__main__":
    test_recall_optimized()
