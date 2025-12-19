"""
Improved Facility Location Greedy with Coverage-Driven Selection
Following SETR paper's insights on information coverage
"""

import numpy as np
from typing import List, Set, Dict, Optional, Tuple, Any
from loguru import logger

from .fl_greedy import FacilityLocationGreedy
from .config import OptimizationConfig


class ImprovedFLGreedy(FacilityLocationGreedy):
    """
    Improved FL Greedy with:
    1. Coverage-driven objective (higher weight)
    2. Enhanced SF prediction
    3. Better redundancy control
    4. Adaptive early stopping
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # ===== IMPROVED WEIGHTS =====
        # Based on SETR paper's finding: 36.49% info coverage vs 19.33% baseline
        #
        # OLD (current code):
        # self.relevance_weight = 1.2  # PRIMARY
        # coverage_weight = 0.3         # SECONDARY
        # sf_weight = 0.3               # SECONDARY
        #
        # NEW (coverage-driven):
        self.relevance_weight = 0.6    # SECONDARY: Initial ranking signal
        self.coverage_weight_base = 1.2  # PRIMARY: IRI coverage
        self.sf_weight_base = 0.6       # IMPORTANT: SF prediction
        self.redundancy_weight = 0.5    # Penalty for duplicate info

        # ===== IMPROVED THRESHOLDS =====
        self.min_doc_ratio = 0.8  # Increased: k=5→min=4, k=10→min=8 (better SF recall)
        self.coverage_saturation = 0.92  # Stop when 92% covered

        # ===== INFORMATION COVERAGE TRACKING =====
        self.enable_info_tracking = True

        # ===== ENTITY IMPORTANCE SCORING =====
        self.entity_importance_map = {}  # Will be populated in solve()

        logger.info("Initialized Improved FL Greedy (Coverage-Driven)")
        logger.info(f"  Coverage weight: {self.coverage_weight_base}")
        logger.info(f"  SF weight: {self.sf_weight_base}")
        logger.info(f"  Relevance weight: {self.relevance_weight}")
        logger.info(f"  Min doc ratio: {self.min_doc_ratio}")

    def solve(self, candidates, iri, k, history=None, query=None):
        """
        Override solve() to compute entity importance before optimization
        """
        # Compute entity importance scores
        if iri and iri.entities:
            self.entity_importance_map = self._score_entity_importance(
                iri.entities,
                query if query else "",
                iri.constraints.get('question_data', {}).get('type', '') if iri.constraints else ''
            )
            logger.debug(f"Entity importance scores: {self.entity_importance_map}")

        # Call parent's solve()
        return super().solve(candidates, iri, k, history, params=None, query=query)

    def _score_entity_importance(
        self,
        entities: List[str],
        query: str,
        question_type: str
    ) -> Dict[str, float]:
        """
        Score importance of each entity

        Criteria:
        1. Position: Earlier entities are more important
        2. Query mention count: Frequently mentioned entities are key
        3. Question type: Bridge/comparison have different priorities
        4. Entity length: Longer = more specific = more important

        Args:
            entities: List of IRI entities
            query: Original query text
            question_type: 'bridge', 'comparison', etc.

        Returns:
            Dict mapping entity to importance score (0.5-2.0)
        """
        importance_map = {}
        query_lower = query.lower()
        q_type_lower = question_type.lower()

        for i, entity in enumerate(entities):
            importance = 1.0

            # 1. Position-based (PRIMARY - LLM sorts by importance)
            # First entity: 1.0, second: 0.75, third: 0.6, fourth: 0.5, ...
            position_factor = 1.0 / (1 + i * 0.4)
            importance *= position_factor

            # 2. Query mention count (IMPORTANT)
            mention_count = query_lower.count(entity.lower())
            if mention_count > 0:
                # Boost for entities explicitly in query
                importance *= (1.0 + 0.2 * mention_count)
            else:
                # Slight penalty for inferred entities
                importance *= 0.85

            # 3. Question type specific
            if 'bridge' in q_type_lower:
                # Bridge: first entity is starting point (most important)
                if i == 0:
                    importance *= 1.4
            elif 'comparison' in q_type_lower:
                # Comparison: first 2 entities are being compared (equally important)
                if i < 2:
                    importance *= 1.3

            # 4. Entity length (longer = more specific)
            if len(entity) > 15:
                importance *= 1.3  # Very specific entity
            elif len(entity) > 10:
                importance *= 1.2  # Specific entity
            elif len(entity) < 4:
                importance *= 0.8  # Generic entity (e.g., "2016", "USA")

            # Clamp to reasonable range [0.5, 2.0]
            importance = max(0.5, min(2.0, importance))

            importance_map[entity.lower()] = importance

        return importance_map

    def _compute_marginal_gain(
        self,
        facility_idx: int,
        S: Set[int],
        B: np.ndarray,
        current_coverage: np.ndarray,
        opening_cost: float,
        relevance_weight: float = 0.6,
        diversity_weight: float = 0.3,
        threshold_base: float = 0.02
    ) -> float:
        """
        IMPROVED: Coverage-driven marginal gain calculation

        Key changes:
        1. Coverage is PRIMARY objective (weight 1.2)
        2. SF prediction is IMPORTANT (weight 0.6)
        3. Relevance is SECONDARY (weight 0.6)
        4. Redundancy penalty is enforced (weight 0.5)
        """
        if facility_idx in S:
            return 0.0

        facility = self.facilities[facility_idx] if hasattr(self, 'facilities') else None

        # ===== 1. IRI COVERAGE GAIN (PRIMARY) with ENTITY IMPORTANCE =====
        coverage_gain = 0.0
        for j in range(len(current_coverage)):
            improvement = max(0, B[facility_idx, j] - current_coverage[j])

            # Apply entity importance if client corresponds to entity
            # Each client has importance based on corresponding IRI aspect
            if hasattr(self, 'clients') and j < len(self.clients):
                client = self.clients[j]
                # Get client's entity name and look up importance
                client_entity = getattr(client, 'name', '').lower()
                entity_importance = self.entity_importance_map.get(client_entity, 1.0)
                improvement *= entity_importance

            coverage_gain += improvement

        # Apply adaptive weight based on current coverage
        current_coverage_ratio = np.mean(current_coverage > 0)
        if current_coverage_ratio < 0.5:
            # Early stage: prioritize coverage even more
            coverage_weight = self.coverage_weight_base * 1.3
        elif current_coverage_ratio < 0.8:
            coverage_weight = self.coverage_weight_base
        else:
            # Late stage: coverage is mostly done, focus on quality
            coverage_weight = self.coverage_weight_base * 0.7

        # ===== 2. SUPPORTING FACT PREDICTION (IMPORTANT) =====
        sf_score = 0.0
        if facility:
            doc = facility.doc
            doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''

            # 2.1 Entity-title matching with IMPORTANCE SCORING
            if hasattr(self, 'iri') and self.iri:
                # Use entity importance scores
                for i, entity in enumerate(self.iri.entities[:5]):
                    if entity.lower() in doc_title:
                        # Get importance from map (default to position-based if not found)
                        importance = self.entity_importance_map.get(
                            entity.lower(),
                            1.0 / (i + 1)  # Fallback to position-based
                        )
                        sf_score += 0.25 * importance

            # 2.2 Question type specific boost
            question_data = self.iri.constraints.get('question_data', {}) if hasattr(self, 'iri') and self.iri and self.iri.constraints else {}
            q_type = question_data.get('type', '').lower() if question_data else ''

            if 'comparison' in q_type:
                # Comparison: needs "A and B" pattern
                if hasattr(self, 'query') and self.query:
                    query_lower = self.query.lower()
                    if ' and ' in query_lower:
                        parts = query_lower.split(' and ')
                        for part in parts:
                            # Extract last word (likely entity name)
                            words = part.strip().split()
                            if words:
                                key_word = words[-1]
                                if key_word in doc_title:
                                    sf_score += 0.2

            elif 'bridge' in q_type:
                # Bridge: prioritize first entity
                if hasattr(self, 'iri') and self.iri and self.iri.entities:
                    first_entity = self.iri.entities[0].lower()
                    if first_entity in doc_title:
                        sf_score += 0.3  # Strong signal for bridge

            # 2.3 Multi-hop bridge detection (IMPROVED)
            if hasattr(self, 'iri') and self.iri and self.iri.constraints:
                question_data = self.iri.constraints.get('question_data', {})
                decomp = question_data.get('question_decomposition', []) if question_data else []

                if decomp:
                    # IMPROVED: Extract entities from each hop and check coverage
                    bridge_score = self._compute_bridge_score(doc, decomp)
                    sf_score += bridge_score

            # 2.4 High relevance boost (confidence signal)
            if doc.relevance_score > 0.7:
                sf_score += 0.15
            elif doc.relevance_score > 0.5:
                sf_score += 0.08

            sf_score = min(sf_score, 1.0)  # Cap at 1.0

        sf_weight = self.sf_weight_base
        sf_boost = sf_score * sf_weight

        # ===== 3. RELEVANCE (SECONDARY) =====
        relevance_boost = 0.0
        if facility and hasattr(facility.doc, 'relevance_score'):
            # Relevance as secondary signal (not dominant)
            relevance_boost = facility.doc.relevance_score * relevance_weight

        # ===== 4. REDUNDANCY PENALTY (IMPORTANT) =====
        # IMPROVED: More aggressive redundancy control
        redundancy_penalty = 0.0
        new_info_penalty = 0.0

        if len(S) > 0:
            # 4.1 Coverage pattern similarity (existing)
            for selected_idx in S:
                sim = self._compute_facility_similarity(facility_idx, selected_idx, B)
                if sim > 0.7:
                    redundancy_penalty += sim * diversity_weight

            # 4.2 IMPROVED: Content-level redundancy (entity + keyword overlap)
            if facility and hasattr(self, 'facilities'):
                # Check entity overlap with already selected docs
                current_entities = self._get_doc_entities(facility.doc)
                current_keywords = self._extract_top_keywords(facility.doc.content, top_n=20)

                for selected_idx in S:
                    selected_doc = self.facilities[selected_idx].doc
                    selected_entities = self._get_doc_entities(selected_doc)
                    selected_keywords = self._extract_top_keywords(selected_doc.content, top_n=20)

                    # Entity overlap ratio
                    entity_overlap_ratio = 0.0
                    if current_entities and selected_entities:
                        overlap = len(current_entities & selected_entities)
                        total = len(current_entities | selected_entities)
                        entity_overlap_ratio = overlap / max(total, 1)

                    # Keyword overlap ratio
                    keyword_overlap_ratio = 0.0
                    if current_keywords and selected_keywords:
                        overlap = len(current_keywords & selected_keywords)
                        total = len(current_keywords | selected_keywords)
                        keyword_overlap_ratio = overlap / max(total, 1)

                    # Combined redundancy score
                    # Entity overlap is more important than keyword overlap
                    combined_redundancy = (
                        0.6 * entity_overlap_ratio +
                        0.4 * keyword_overlap_ratio
                    )

                    # Heavy penalty for high overlap
                    if combined_redundancy > 0.5:
                        new_info_penalty += combined_redundancy * self.redundancy_weight
                    elif combined_redundancy > 0.3:
                        # Moderate penalty for medium overlap
                        new_info_penalty += combined_redundancy * self.redundancy_weight * 0.6

        # ===== 5. FINAL GAIN CALCULATION =====
        # Formula aligned with paper:
        # L(S) = α·Coverage(S,IRI) + β·SF(S) + γ·Relevance(S) - δ·Redundancy(S) - η·Cost(S)

        marginal_gain = (
            coverage_gain * coverage_weight +     # PRIMARY
            sf_boost +                             # IMPORTANT
            relevance_boost -                      # SECONDARY
            redundancy_penalty -                   # Diversity penalty
            new_info_penalty -                     # Content redundancy
            opening_cost * 0.01                    # Cost
        )

        # ===== 6. ADAPTIVE BOOSTING =====
        # Early selection boost for high-SF documents
        if len(S) < 3:
            if sf_score > 0.6:
                # Strong SF signal in early selection → boost!
                marginal_gain = max(marginal_gain, 0.15)
            elif sf_score > 0.4:
                marginal_gain = max(marginal_gain, 0.08)

        # Late selection penalty for low-SF documents
        if len(S) >= 3:
            if sf_score < 0.15 and coverage_gain < 0.1:
                # Weak contribution in late selection → penalize
                marginal_gain *= 0.5

        return marginal_gain

    def _get_doc_entities(self, doc) -> Set[str]:
        """
        Extract entities from document for redundancy checking
        """
        if not hasattr(self, 'iri') or not self.iri:
            return set()

        doc_entities = set()
        if doc.modality.value == "text":
            content_lower = doc.content.lower()

            # Check IRI entities
            for entity in self.iri.entities:
                entity_lower = entity.lower()
                if entity_lower in content_lower:
                    doc_entities.add(entity)

                # Multi-word entities
                if len(entity.split()) > 1:
                    words = entity.split()
                    if all(w.lower() in content_lower for w in words):
                        doc_entities.add(entity)

        return doc_entities

    def _compute_bridge_score(self, doc, decomposition: List[Dict]) -> float:
        """
        IMPROVED Multi-hop Bridge Document Detection

        A bridge document is one that connects multiple reasoning hops by
        mentioning entities from different hops.

        Args:
            doc: Document to evaluate
            decomposition: List of question decomposition hops

        Returns:
            bridge_score (0-1): Higher for documents covering multiple hops
        """
        if not decomposition:
            return 0.0

        doc_content_lower = doc.content.lower()
        doc_title_lower = doc.metadata.get('title', '').lower() if doc.metadata else ''

        # Extract entities from each hop
        hop_entities_list = []
        for hop in decomposition:
            hop_entities = set()

            # Get entities from hop question
            hop_question = hop.get('question', '')
            if hop_question:
                # Simple entity extraction: words in title case or proper nouns
                words = hop_question.split()
                for word in words:
                    if word and len(word) > 2 and not word.islower():
                        hop_entities.add(word.lower())

            # Get answer as entity (most important!)
            hop_answer = hop.get('answer', '')
            if hop_answer:
                hop_entities.add(hop_answer.lower())

            # Also check if IRI entities appear in this hop
            if hasattr(self, 'iri') and self.iri:
                for iri_entity in self.iri.entities[:5]:  # Top 5 IRI entities
                    if iri_entity.lower() in hop_question.lower():
                        hop_entities.add(iri_entity.lower())

            if hop_entities:
                hop_entities_list.append(hop_entities)

        if not hop_entities_list:
            return 0.0

        # Count how many hops this document covers
        covered_hops = 0
        hop_coverage_details = []

        for i, hop_entities in enumerate(hop_entities_list):
            # Check if ANY entity from this hop appears in doc (title or content)
            hop_covered = False
            matched_entities = []

            for entity in hop_entities:
                # Prioritize title match (stronger signal)
                if entity in doc_title_lower:
                    hop_covered = True
                    matched_entities.append((entity, 'title'))
                elif entity in doc_content_lower:
                    hop_covered = True
                    matched_entities.append((entity, 'content'))

            if hop_covered:
                covered_hops += 1
                hop_coverage_details.append({
                    'hop_idx': i,
                    'matched_entities': matched_entities
                })

        # Compute bridge score based on coverage
        num_hops = len(hop_entities_list)

        if covered_hops == 0:
            # No hop coverage
            bridge_score = 0.0

        elif covered_hops == 1:
            # Single hop coverage (standard document)
            # Check if it's a title match (stronger signal)
            title_match = any(
                match[1] == 'title'
                for detail in hop_coverage_details
                for match in detail['matched_entities']
            )
            bridge_score = 0.20 if title_match else 0.15

        elif covered_hops == 2:
            # Bridge document! Covers 2 hops
            # This is the KEY insight: bridge documents connect reasoning chains
            bridge_score = 0.50

            # Extra boost if both are title matches
            title_matches = sum(
                1 for detail in hop_coverage_details
                if any(m[1] == 'title' for m in detail['matched_entities'])
            )
            if title_matches >= 2:
                bridge_score = 0.60  # Very strong signal!

        else:  # covered_hops >= 3
            # Extremely rare: covers 3+ hops (super bridge!)
            bridge_score = 0.70

        return bridge_score

    def _extract_top_keywords(self, text: str, top_n: int = 20) -> Set[str]:
        """
        Extract top N keywords from text using simple TF

        Args:
            text: Document text
            top_n: Number of keywords to extract

        Returns:
            Set of top keywords
        """
        from collections import Counter

        # Tokenize and filter (minimum length only)
        words = text.lower().split()
        words = [
            w.strip('.,!?;:()[]{}\"\'')
            for w in words
            if len(w) > 3  # Filter only by length
        ]

        # Get top N frequent words
        counter = Counter(words)
        return {word for word, _ in counter.most_common(top_n)}


def test_improved_fl():
    """Test improved FL Greedy"""
    from .data_structures import Document, IRI, ModalityType

    # Create test IRI
    iri = IRI(
        entities=["machine learning", "deep learning", "neural networks"],
        attributes=["accuracy", "training"],
        operations=["compare"]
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
            content="Machine learning and deep learning both aim to improve model accuracy through training.",
            modality=ModalityType.TEXT,
            relevance_score=0.8
        ),
    ]

    # Initialize and test
    config = OptimizationConfig()
    solver = ImprovedFLGreedy(config)

    selected, stats = solver.solve(docs, iri, k=2)

    print(f"\n✅ Selected {len(selected)} documents:")
    for doc in selected:
        print(f"  - {doc.doc_id}: {doc.content[:60]}...")

    print(f"\n📊 Stats: {stats}")


if __name__ == "__main__":
    test_improved_fl()
