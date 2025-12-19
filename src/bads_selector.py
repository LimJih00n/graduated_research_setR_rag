"""
BADS: Bridge-Aware Document Selection

A novel document selection algorithm for Multi-hop QA that exploits
the key insight: Gold Supporting Facts are connected via "bridge entities".

Key Insight:
- Multi-hop questions require reasoning chains: Doc1 → Doc2 → Answer
- Gold SFs share "bridge entities" that connect them
- Distractors are relevant but NOT part of the reasoning chain

Example:
Q: "Sam Bankman-Fried가 설립한 회사의 파산 시기는?"
Gold SF 1: "Sam Bankman-Fried founded FTX..."
     ↓ (bridge entity: FTX)
Gold SF 2: "FTX filed for bankruptcy in November 2022..."
Distractor: "Sam Bankman-Fried was a crypto trader..." (no bridge)

Algorithm:
1. Extract entities from query and all documents (noun phrases, no LLM)
2. Build Entity-Document bipartite graph
3. Calculate bridge scores (document connectivity)
4. Combine: relevance + bridge_score + chain_score
5. Greedy selection maximizing information gain
"""

import re
import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI, ModalityType
from .config import OptimizationConfig


@dataclass
class BADSConfig:
    """Configuration for BADS algorithm"""
    # Weight parameters
    relevance_weight: float = 0.4   # α: relevance from reranker
    bridge_weight: float = 0.4      # β: bridge connectivity score
    chain_weight: float = 0.2       # γ: query→doc chain score

    # Entity extraction settings
    min_entity_length: int = 2      # Minimum entity word length
    max_entity_words: int = 4       # Maximum words in an entity

    # Bridge detection settings
    min_bridge_overlap: int = 1     # Minimum shared entities to consider bridge
    bridge_decay: float = 0.8       # Decay for indirect bridges

    # Selection settings
    min_relevance: float = 0.1      # Minimum relevance threshold
    diversity_penalty: float = 0.3  # Penalty for selecting similar docs


class BridgeAwareDocumentSelector:
    """
    Bridge-Aware Document Selection for Multi-hop QA.

    Core Idea: Gold SFs form "chains" through shared entities.
    Documents connected via bridge entities are more likely to be Gold SFs.
    """

    def __init__(self, config: OptimizationConfig, bads_config: Optional[BADSConfig] = None):
        self.config = config
        self.bads_config = bads_config or BADSConfig()

        # Stopwords for entity extraction
        self.stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'shall', 'can', 'need', 'dare',
            'of', 'in', 'to', 'for', 'with', 'on', 'at', 'by', 'from', 'as',
            'into', 'through', 'during', 'before', 'after', 'above', 'below',
            'between', 'under', 'again', 'further', 'then', 'once', 'here',
            'there', 'when', 'where', 'why', 'how', 'all', 'each', 'few',
            'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just',
            'and', 'but', 'if', 'or', 'because', 'until', 'while', 'what',
            'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am',
            'both', 'also', 'did', 'does', 'its', 'it', 'he', 'she', 'they',
            'their', 'his', 'her', 'him', 'them', 'my', 'your', 'our'
        }

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """
        Select k documents using bridge-aware selection.

        Args:
            documents: Candidate documents (should have relevance scores)
            iri: Information requirements
            query: Query string
            k: Number of documents to select
            token_budget: Optional token limit

        Returns:
            Selected documents forming reasoning chains
        """
        if not documents:
            return []

        if len(documents) <= k:
            return documents

        # Step 1: Extract entities from query and documents
        query_entities = self._extract_entities(query)
        doc_entities = {doc.doc_id: self._extract_entities(doc.content) for doc in documents}

        # Add IRI entities
        for entity in iri.entities:
            query_entities.add(entity.lower())
            for word in entity.lower().split():
                if len(word) > self.bads_config.min_entity_length:
                    query_entities.add(word)

        # Step 2: Build entity-document graph
        entity_to_docs, doc_to_entities = self._build_entity_graph(documents, doc_entities)

        # Step 3: Calculate scores for each document
        doc_scores = self._calculate_document_scores(
            documents=documents,
            query_entities=query_entities,
            doc_entities=doc_entities,
            entity_to_docs=entity_to_docs
        )

        # Step 4: Greedy selection with chain awareness
        selected = self._greedy_chain_select(
            documents=documents,
            doc_scores=doc_scores,
            doc_entities=doc_entities,
            entity_to_docs=entity_to_docs,
            query_entities=query_entities,
            k=k,
            token_budget=token_budget
        )

        return selected

    def _extract_entities(self, text: str) -> Set[str]:
        """
        Extract entities from text using pattern matching.
        No LLM - uses noun phrase patterns and capitalization.
        """
        entities = set()

        # Normalize text
        text_lower = text.lower()

        # Pattern 1: Capitalized phrases (proper nouns)
        cap_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        for match in re.finditer(cap_pattern, text):
            entity = match.group(1).lower()
            if entity not in self.stopwords and len(entity) > self.bads_config.min_entity_length:
                entities.add(entity)

        # Pattern 2: All-caps acronyms
        acronym_pattern = r'\b([A-Z]{2,})\b'
        for match in re.finditer(acronym_pattern, text):
            entities.add(match.group(1).lower())

        # Pattern 3: Numbers with context (years, dates, quantities)
        number_pattern = r'\b(\d{4})\b'  # Years
        for match in re.finditer(number_pattern, text):
            entities.add(match.group(1))

        # Pattern 4: Quoted phrases
        quote_pattern = r'"([^"]+)"'
        for match in re.finditer(quote_pattern, text):
            entity = match.group(1).lower()
            if len(entity.split()) <= self.bads_config.max_entity_words:
                entities.add(entity)

        # Pattern 5: Key noun phrases (simple chunking)
        words = re.findall(r'\b\w+\b', text_lower)
        for i, word in enumerate(words):
            if word not in self.stopwords and len(word) > self.bads_config.min_entity_length:
                entities.add(word)
                # Bigrams
                if i < len(words) - 1:
                    next_word = words[i + 1]
                    if next_word not in self.stopwords and len(next_word) > 2:
                        bigram = f"{word} {next_word}"
                        entities.add(bigram)

        return entities

    def _build_entity_graph(
        self,
        documents: List[Document],
        doc_entities: Dict[str, Set[str]]
    ) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
        """
        Build entity-document bipartite graph.

        Returns:
            entity_to_docs: Entity → Set of doc_ids containing it
            doc_to_entities: Doc_id → Set of entities in it
        """
        entity_to_docs = defaultdict(set)
        doc_to_entities = {}

        for doc in documents:
            entities = doc_entities.get(doc.doc_id, set())
            doc_to_entities[doc.doc_id] = entities

            for entity in entities:
                entity_to_docs[entity].add(doc.doc_id)

        return dict(entity_to_docs), doc_to_entities

    def _calculate_document_scores(
        self,
        documents: List[Document],
        query_entities: Set[str],
        doc_entities: Dict[str, Set[str]],
        entity_to_docs: Dict[str, Set[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate relevance, bridge, and chain scores for each document.
        """
        scores = {}

        for doc in documents:
            doc_id = doc.doc_id
            entities = doc_entities.get(doc_id, set())

            # 1. Relevance score (from reranker, normalized)
            relevance = doc.relevance_score if doc.relevance_score else 0.5

            # 2. Query overlap score (entities shared with query)
            query_overlap = len(entities & query_entities)
            query_score = query_overlap / max(len(query_entities), 1)

            # 3. Bridge score (connectivity to other documents)
            bridge_score = self._calculate_bridge_score(
                doc_id=doc_id,
                entities=entities,
                entity_to_docs=entity_to_docs,
                all_doc_ids={d.doc_id for d in documents}
            )

            # 4. Chain score (part of query → answer path)
            chain_score = self._calculate_chain_score(
                doc_id=doc_id,
                entities=entities,
                query_entities=query_entities,
                entity_to_docs=entity_to_docs,
                all_doc_ids={d.doc_id for d in documents}
            )

            scores[doc_id] = {
                'relevance': relevance,
                'query_score': query_score,
                'bridge_score': bridge_score,
                'chain_score': chain_score,
                'total': self._compute_total_score(relevance, bridge_score, chain_score)
            }

        return scores

    def _calculate_bridge_score(
        self,
        doc_id: str,
        entities: Set[str],
        entity_to_docs: Dict[str, Set[str]],
        all_doc_ids: Set[str]
    ) -> float:
        """
        Calculate bridge score: how well this document connects to others.

        Bridge score = number of unique documents connected through shared entities
        """
        connected_docs = set()

        for entity in entities:
            docs_with_entity = entity_to_docs.get(entity, set())
            # Don't count self
            other_docs = docs_with_entity - {doc_id}
            connected_docs.update(other_docs)

        # Normalize by total possible connections
        max_connections = len(all_doc_ids) - 1
        if max_connections <= 0:
            return 0.0

        bridge_score = len(connected_docs) / max_connections

        return min(bridge_score, 1.0)

    def _calculate_chain_score(
        self,
        doc_id: str,
        entities: Set[str],
        query_entities: Set[str],
        entity_to_docs: Dict[str, Set[str]],
        all_doc_ids: Set[str]
    ) -> float:
        """
        Calculate chain score: likelihood of being part of query→answer reasoning chain.

        A document is valuable in a chain if:
        1. It has query entities (hop 1)
        2. AND connects to other documents with different entities (hop 2)

        OR:
        1. It doesn't have query entities directly
        2. BUT is connected to documents that do (intermediate hop)
        """
        # Direct query overlap
        query_overlap = entities & query_entities
        has_query_entities = len(query_overlap) > 0

        # Entities NOT in query (potential answer/bridge entities)
        non_query_entities = entities - query_entities

        # Find documents connected through non-query entities
        connected_through_new = set()
        for entity in non_query_entities:
            docs_with_entity = entity_to_docs.get(entity, set())
            connected_through_new.update(docs_with_entity - {doc_id})

        # Calculate chain score
        if has_query_entities and len(connected_through_new) > 0:
            # Best case: has query entities AND connects to others via new entities
            # This is likely a "bridge" document in the reasoning chain
            chain_score = 1.0
        elif has_query_entities:
            # Has query entities but doesn't connect strongly
            # Could be first hop or distractor
            chain_score = 0.5
        elif len(connected_through_new) > 0:
            # Doesn't have query entities but connects to relevant docs
            # Could be second hop
            chain_score = 0.6
        else:
            # Neither query entities nor good connections
            chain_score = 0.2

        return chain_score

    def _compute_total_score(
        self,
        relevance: float,
        bridge_score: float,
        chain_score: float
    ) -> float:
        """Compute weighted total score"""
        alpha = self.bads_config.relevance_weight
        beta = self.bads_config.bridge_weight
        gamma = self.bads_config.chain_weight

        return alpha * relevance + beta * bridge_score + gamma * chain_score

    def _greedy_chain_select(
        self,
        documents: List[Document],
        doc_scores: Dict[str, Dict[str, float]],
        doc_entities: Dict[str, Set[str]],
        entity_to_docs: Dict[str, Set[str]],
        query_entities: Set[str],
        k: int,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """
        Greedy selection that prioritizes forming complete reasoning chains.

        Algorithm:
        1. Start with highest-scoring document with query entities
        2. Add documents that CONNECT to selected docs via bridge entities
        3. Prioritize documents that add NEW information (entities)
        """
        selected = []
        selected_ids = set()
        covered_entities = set()
        current_tokens = 0

        # Create doc lookup
        doc_lookup = {doc.doc_id: doc for doc in documents}

        # Filter candidates by minimum relevance
        candidates = [
            doc for doc in documents
            if doc_scores.get(doc.doc_id, {}).get('relevance', 0) >= self.bads_config.min_relevance
        ]

        # Sort by total score initially
        candidates.sort(key=lambda d: doc_scores.get(d.doc_id, {}).get('total', 0), reverse=True)

        while len(selected) < k and candidates:
            best_doc = None
            best_gain = -float('inf')

            for doc in candidates:
                if doc.doc_id in selected_ids:
                    continue

                # Check token budget
                if token_budget:
                    doc_tokens = doc.get_token_count() if hasattr(doc, 'get_token_count') else len(doc.content.split())
                    if current_tokens + doc_tokens > token_budget and selected:
                        continue

                # Calculate marginal gain
                gain = self._calculate_marginal_gain(
                    doc=doc,
                    doc_scores=doc_scores,
                    doc_entities=doc_entities,
                    selected_ids=selected_ids,
                    covered_entities=covered_entities,
                    entity_to_docs=entity_to_docs,
                    query_entities=query_entities
                )

                if gain > best_gain:
                    best_gain = gain
                    best_doc = doc

            if best_doc is None:
                break

            # Add to selection
            selected.append(best_doc)
            selected_ids.add(best_doc.doc_id)
            covered_entities.update(doc_entities.get(best_doc.doc_id, set()))

            if token_budget:
                doc_tokens = best_doc.get_token_count() if hasattr(best_doc, 'get_token_count') else len(best_doc.content.split())
                current_tokens += doc_tokens

            # Remove from candidates
            candidates = [d for d in candidates if d.doc_id != best_doc.doc_id]

        logger.debug(f"BADS: selected {len(selected)} docs, "
                    f"covered {len(covered_entities)} entities")

        return selected

    def _calculate_marginal_gain(
        self,
        doc: Document,
        doc_scores: Dict[str, Dict[str, float]],
        doc_entities: Dict[str, Set[str]],
        selected_ids: Set[str],
        covered_entities: Set[str],
        entity_to_docs: Dict[str, Set[str]],
        query_entities: Set[str]
    ) -> float:
        """
        Calculate marginal gain of adding this document.

        Gain = base_score + chain_bonus + new_info_bonus - redundancy_penalty
        """
        doc_id = doc.doc_id
        scores = doc_scores.get(doc_id, {})
        entities = doc_entities.get(doc_id, set())

        # Base score
        base_score = scores.get('total', 0)

        # Chain bonus: bonus if connects to already selected documents
        chain_bonus = 0
        if selected_ids:
            connections = 0
            for entity in entities:
                docs_with_entity = entity_to_docs.get(entity, set())
                connected_selected = docs_with_entity & selected_ids
                connections += len(connected_selected)

            # Normalize
            chain_bonus = min(connections / len(selected_ids), 1.0) * 0.3

        # New information bonus: entities NOT already covered
        new_entities = entities - covered_entities
        new_query_entities = new_entities & query_entities

        if query_entities:
            new_info_bonus = len(new_query_entities) / len(query_entities) * 0.2
        else:
            new_info_bonus = len(new_entities) / max(len(entities), 1) * 0.1

        # Redundancy penalty: high overlap with covered entities
        if entities:
            overlap_ratio = len(entities & covered_entities) / len(entities)
            redundancy_penalty = overlap_ratio * self.bads_config.diversity_penalty
        else:
            redundancy_penalty = 0

        total_gain = base_score + chain_bonus + new_info_bonus - redundancy_penalty

        return total_gain


# ============================================================
# Enhanced BADS with Query Type Awareness
# ============================================================

class BADSEnhancedSelector(BridgeAwareDocumentSelector):
    """
    Enhanced BADS with query-type specific optimization.

    Different query types have different optimal bridge detection strategies:
    - Comparison: Both entities should be covered, look for comparing bridges
    - Bridge: Sequential chain detection is critical
    - Factoid: Single strong path is sufficient
    """

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """Enhanced selection with query-type awareness"""

        # Adjust weights based on query type
        query_type = iri.constraints.get('query_type', 'unknown') if iri.constraints else 'unknown'

        if 'comparison' in query_type:
            # Comparison queries: need docs covering BOTH entities
            # Bridge weight higher to find connecting documents
            self.bads_config.relevance_weight = 0.3
            self.bads_config.bridge_weight = 0.4
            self.bads_config.chain_weight = 0.3
        elif 'bridge' in query_type:
            # Bridge queries: sequential reasoning chain
            # Chain weight is most important
            self.bads_config.relevance_weight = 0.3
            self.bads_config.bridge_weight = 0.3
            self.bads_config.chain_weight = 0.4
        else:
            # Default: balanced
            self.bads_config.relevance_weight = 0.4
            self.bads_config.bridge_weight = 0.4
            self.bads_config.chain_weight = 0.2

        return super().select(documents, iri, query, k, token_budget)


# ============================================================
# Helper Functions for Integration
# ============================================================

def run_bads(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str,
    enhanced: bool = False
) -> List[Document]:
    """
    Run BADS document selection.

    Args:
        documents: Candidate documents
        iri: Information requirements
        k: Number of documents to select
        config: Configuration
        query: Query string
        enhanced: Use enhanced version with query-type awareness

    Returns:
        Selected documents forming reasoning chains
    """
    bads_config = BADSConfig()

    if enhanced:
        selector = BADSEnhancedSelector(config, bads_config)
    else:
        selector = BridgeAwareDocumentSelector(config, bads_config)

    return selector.select(
        documents=documents,
        iri=iri,
        query=query,
        k=k
    )


def run_bads_enhanced(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run enhanced BADS with query-type awareness"""
    return run_bads(documents, iri, k, config, query, enhanced=True)
