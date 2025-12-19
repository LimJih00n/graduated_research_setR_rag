"""
IRI to Search Query Builder
Converts structured Information Requirements Intent to effective search queries
"""

from typing import List, Dict, Set, Optional, Tuple
import re
from loguru import logger

from .data_structures import IRI, ModalityType


class IRIQueryBuilder:
    """
    Converts IRI (Information Requirement Intent) into optimized search queries

    Key strategies:
    1. Entity expansion with synonyms
    2. Attribute-aware query construction
    3. Modality-specific keyword injection
    4. Temporal context integration
    """

    def __init__(self):
        # Modality keywords for better retrieval
        self.modality_keywords = {
            "text": ["article", "document", "report", "news", "information"],
            "chart": ["chart", "graph", "visualization", "diagram", "plot", "figure"],
            "table": ["table", "data", "statistics", "numbers", "spreadsheet"],
            "image": ["image", "picture", "photo", "visual", "illustration"]
        }

        # Domain-specific synonyms
        self.entity_synonyms = {
            # Companies
            "tesla": ["tesla", "tesla motors", "tsla", "electric vehicle company"],
            "apple": ["apple", "apple inc", "aapl", "iphone maker"],
            "samsung": ["samsung", "samsung electronics", "korean tech giant"],

            # Financial terms
            "주가": ["stock price", "share price", "market price", "trading price"],
            "매출": ["revenue", "sales", "earnings", "income"],
            "성장률": ["growth rate", "growth", "increase rate", "expansion"],

            # General terms
            "분석": ["analysis", "analyze", "study", "examination"],
            "비교": ["comparison", "compare", "versus", "contrast"],
        }

        logger.info("IRI Query Builder initialized")

    def build_search_query(self, iri: IRI, max_length: int = 100) -> str:
        """
        Build primary search query from IRI

        Args:
            iri: Information Requirements Intent
            max_length: Maximum query length

        Returns:
            Optimized search query string
        """
        query_parts = []

        # 1. Core entities (highest priority)
        if iri.entities:
            # Expand entities with synonyms
            expanded_entities = self._expand_entities(iri.entities[:3])  # Limit to top 3
            query_parts.extend(expanded_entities)

        # 2. Key attributes
        if iri.attributes:
            # Select most important attributes
            key_attributes = self._select_key_attributes(iri.attributes, iri.entities)
            query_parts.extend(key_attributes[:2])  # Limit to top 2

        # 3. Temporal context
        if iri.temporal_context:
            temporal = self._normalize_temporal(iri.temporal_context)
            if temporal:
                query_parts.append(temporal)

        # 4. Modality keywords (for better modality matching)
        if iri.required_modalities:
            modality_keywords = self._get_modality_keywords(iri.required_modalities)
            if modality_keywords:
                query_parts.extend(modality_keywords[:1])  # Add one modality keyword

        # Combine and clean
        query = " ".join(query_parts)
        query = self._clean_query(query)

        # Truncate if too long
        if len(query) > max_length:
            query = query[:max_length].rsplit(' ', 1)[0]  # Cut at word boundary

        logger.debug(f"Built query: '{query}' from IRI entities: {iri.entities}")
        return query

    def build_multiple_queries(self, iri: IRI, num_variants: int = 3) -> List[str]:
        """
        Build multiple query variants for comprehensive retrieval

        Args:
            iri: Information Requirements Intent
            num_variants: Number of query variants to generate

        Returns:
            List of query variants with different focus
        """
        variants = []

        # Variant 1: Entity-focused
        entity_query = self._build_entity_focused_query(iri)
        if entity_query:
            variants.append(entity_query)

        # Variant 2: Attribute-focused
        if len(variants) < num_variants and iri.attributes:
            attr_query = self._build_attribute_focused_query(iri)
            if attr_query and attr_query not in variants:
                variants.append(attr_query)

        # Variant 3: Operation-focused
        if len(variants) < num_variants and iri.operations:
            op_query = self._build_operation_focused_query(iri)
            if op_query and op_query not in variants:
                variants.append(op_query)

        # Fill remaining with main query if needed
        while len(variants) < num_variants:
            main_query = self.build_search_query(iri)
            if main_query not in variants:
                variants.append(main_query)
            else:
                break

        return variants[:num_variants]

    def _expand_entities(self, entities: List[str]) -> List[str]:
        """Expand entities with synonyms and variations"""
        expanded = []

        for entity in entities:
            entity_lower = entity.lower().strip()
            expanded.append(entity)  # Original form

            # Add synonyms if available
            if entity_lower in self.entity_synonyms:
                synonyms = self.entity_synonyms[entity_lower]
                # Add the most relevant synonym
                if synonyms and len(synonyms) > 1:
                    expanded.append(synonyms[1])  # Skip first (usually same as original)

        return expanded

    def _select_key_attributes(self, attributes: List[str], entities: List[str]) -> List[str]:
        """Select most relevant attributes based on context"""
        if not attributes:
            return []

        # Priority-based selection
        financial_terms = ["주가", "매출", "수익", "성장률", "stock", "revenue", "growth"]
        performance_terms = ["분석", "성능", "결과", "analysis", "performance"]

        key_attrs = []

        # Prioritize financial terms for company entities
        company_entities = any(
            company in " ".join(entities).lower()
            for company in ["tesla", "apple", "samsung", "google", "microsoft"]
        )

        if company_entities:
            for attr in attributes:
                if any(term in attr.lower() for term in financial_terms):
                    key_attrs.append(attr)
                    if len(key_attrs) >= 2:
                        break

        # Add remaining attributes
        for attr in attributes:
            if attr not in key_attrs:
                key_attrs.append(attr)
                if len(key_attrs) >= 3:
                    break

        return key_attrs

    def _normalize_temporal(self, temporal: str) -> Optional[str]:
        """Normalize temporal expressions"""
        if not temporal:
            return None

        temporal = temporal.strip().lower()

        # Common temporal patterns
        temporal_patterns = {
            "2024": "2024",
            "2023": "2023",
            "지난 5년": "last 5 years",
            "최근": "recent",
            "q1": "Q1",
            "q2": "Q2",
            "q3": "Q3",
            "q4": "Q4",
            "분기": "quarter"
        }

        for pattern, normalized in temporal_patterns.items():
            if pattern in temporal:
                return normalized

        # Return original if no pattern matches but looks like temporal
        if any(term in temporal for term in ["년", "월", "quarter", "year", "2020", "2021", "2022", "2023", "2024"]):
            return temporal

        return None

    def _get_modality_keywords(self, modalities: List[str]) -> List[str]:
        """Get keywords that help retrieve specific modalities"""
        keywords = []

        for modality in modalities:
            modality_lower = modality.lower()
            if modality_lower in self.modality_keywords:
                # Get the most specific keyword
                modal_keywords = self.modality_keywords[modality_lower]
                if modal_keywords:
                    keywords.append(modal_keywords[0])  # Take most specific

        return keywords

    def _build_entity_focused_query(self, iri: IRI) -> str:
        """Build query focused on entities"""
        if not iri.entities:
            return ""

        query_parts = []
        query_parts.extend(iri.entities[:2])  # Top 2 entities

        # Add most relevant attribute
        if iri.attributes:
            query_parts.append(iri.attributes[0])

        return " ".join(query_parts)

    def _build_attribute_focused_query(self, iri: IRI) -> str:
        """Build query focused on attributes"""
        if not iri.attributes:
            return ""

        query_parts = []

        # Add primary attribute
        query_parts.append(iri.attributes[0])

        # Add main entity for context
        if iri.entities:
            query_parts.append(iri.entities[0])

        # Add temporal if relevant
        if iri.temporal_context:
            query_parts.append(iri.temporal_context)

        return " ".join(query_parts)

    def _build_operation_focused_query(self, iri: IRI) -> str:
        """Build query focused on operations"""
        if not iri.operations:
            return ""

        query_parts = []

        # Add operation
        operation = iri.operations[0]
        if operation in ["compare", "비교"]:
            query_parts.append("comparison")
        elif operation in ["analyze", "분석"]:
            query_parts.append("analysis")
        else:
            query_parts.append(operation)

        # Add entities for context
        if iri.entities:
            query_parts.extend(iri.entities[:2])

        return " ".join(query_parts)

    def _clean_query(self, query: str) -> str:
        """Clean and optimize query string"""
        # Remove extra spaces
        query = re.sub(r'\s+', ' ', query).strip()

        # Remove special characters that might interfere
        query = re.sub(r'[^\w\s가-힣]', ' ', query)
        query = re.sub(r'\s+', ' ', query).strip()

        return query

    def explain_query_construction(self, iri: IRI, query: str) -> Dict[str, any]:
        """Explain how the query was constructed (for debugging)"""
        return {
            "original_iri": {
                "entities": iri.entities,
                "attributes": iri.attributes,
                "operations": iri.operations,
                "temporal_context": iri.temporal_context,
                "required_modalities": iri.required_modalities
            },
            "constructed_query": query,
            "query_components": {
                "entities_used": [e for e in iri.entities if e.lower() in query.lower()][:3],
                "attributes_used": [a for a in iri.attributes if a.lower() in query.lower()][:2],
                "temporal_used": iri.temporal_context if iri.temporal_context and iri.temporal_context.lower() in query.lower() else None,
                "modality_keywords": [k for modality in (iri.required_modalities or [])
                                    for k in self.modality_keywords.get(modality.lower(), [])
                                    if k in query.lower()]
            }
        }