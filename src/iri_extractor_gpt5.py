"""
GPT-5 Nano-based IRI Extractor
Enhanced IRI extraction using OpenAI's GPT-5 nano API
100% compatible with existing IRI structure
"""

import json
import os
from typing import List, Optional, Dict, Any, Union
from functools import lru_cache
from loguru import logger

# Import existing IRI structure (NO CHANGES)
from .data_structures import IRI

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not installed. Run: pip install openai")


class GPT5NanoIRIExtractor:
    """
    Enhanced IRI Extractor using GPT-5 nano API

    Key improvements over local models:
    1. Better entity extraction with importance scores
    2. Query type classification
    3. Reasoning chain decomposition
    4. Adaptive compression/diversity preferences

    100% backward compatible - returns standard IRI objects
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-5-nano",  # GPT-5 nano for best IRI extraction
        cache_size: int = 500
    ):
        """
        Initialize GPT-5 nano IRI extractor

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Model name (gpt-4o-mini recommended for speed/cost)
            cache_size: Number of queries to cache
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package required. Run: pip install openai")

        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key")

        self.client = OpenAI(api_key=self.api_key)

        # Cache for repeated queries
        self._cache = {}
        self.cache_size = cache_size

        logger.info(f"Initialized GPT-5 Nano IRI Extractor with {model}")

    def extract(
        self,
        query: str,
        history: Optional[Union[List[str], Dict[str, Any]]] = None
    ) -> IRI:
        """
        Extract IRI from query using GPT-5 nano

        Args:
            query: User query
            history: Optional conversation history

        Returns:
            IRI object (compatible with existing code)
        """
        # Check cache
        cache_key = self._get_cache_key(query, history)
        if cache_key in self._cache:
            logger.debug(f"Cache hit for query: {query[:50]}...")
            return self._cache[cache_key]

        # Extract with GPT-5 nano
        try:
            iri_data = self._extract_with_gpt5(query, history)
            iri = self._convert_to_iri(iri_data)

            # Cache result
            self._cache[cache_key] = iri
            if len(self._cache) > self.cache_size:
                # Remove oldest entry
                self._cache.pop(next(iter(self._cache)))

            logger.info(f"Extracted IRI: {len(iri.entities)} entities, "
                       f"type={iri.constraints.get('query_type', 'unknown')}")

            return iri

        except Exception as e:
            logger.error(f"GPT-5 extraction failed: {e}")
            # Fallback to basic extraction
            return self._fallback_extraction(query)

    def _extract_with_gpt5(
        self,
        query: str,
        history: Optional[Union[List[str], Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Use GPT-5 nano to extract IRI with structured output
        """
        # Build context
        context = self._build_context(history)

        # Create prompt
        prompt = self._create_extraction_prompt(query, context)

        # Call GPT-5 nano with retry logic
        # Note: gpt-5-nano only supports default temperature and no response_format
        import time

        max_retries = 3
        content = None

        for attempt in range(max_retries):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_completion_tokens=3000  # GPT-5 nano needs more tokens for internal reasoning
            )

            content = response.choices[0].message.content
            if content:
                break

            logger.warning(f"Empty response on attempt {attempt + 1}, retrying...")
            time.sleep(1)

        if not content:
            raise ValueError("Empty response from model after retries")

        # Try to extract JSON from response
        import re

        # First try to parse the whole content
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # Try to find JSON block in content
            # Look for ```json ... ``` or just { ... }
            json_block = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_block:
                result = json.loads(json_block.group(1))
            else:
                # Find the first { and last } to extract JSON
                start = content.find('{')
                end = content.rfind('}')
                if start != -1 and end != -1:
                    result = json.loads(content[start:end+1])
                else:
                    raise ValueError(f"No JSON found in response: {content[:200]}")

        return result

    def _get_system_prompt(self) -> str:
        """
        System prompt for IRI extraction
        """
        return """You are an expert at extracting information requirements from questions.

CRITICAL RULES:
1. Extract ONLY proper nouns and specific named entities that appear IN the question
2. Named entities include: person names, place names, organization names, movie/book titles, product names
3. NEVER extract abstract concepts like "question", "information", "analysis", "requirements"
4. NEVER extract generic words - only specific names mentioned in the question

BRIDGE QUESTION HANDLING (VERY IMPORTANT):
- Bridge questions have pattern: "What is Y of [the person/thing who/that X]?"
- Example: "What position was held by the woman who portrayed Corliss Archer?"
  - First hop: Find WHO portrayed Corliss Archer (need to search for Corliss Archer)
  - Second hop: Find what position THAT PERSON held (need to search for that person's name)
- For bridge questions, you MUST provide "bridge_hints" - keywords to find the intermediate entity
- bridge_hints should describe WHAT to look for in documents (e.g., "actress", "director", "founder")

Output JSON:
{
  "entities": ["Entity1", "Entity2"],  // Named entities from the question (max 5)
  "entity_importance": [0.9, 0.8],     // Importance 0-1 for each
  "attributes": ["attr1", "attr2"],    // What info is needed about entities
  "operations": ["compare"|"extract"|"find"],
  "query_type": "bridge|comparison|factoid|compositional|temporal|inference",
  "reasoning_hops": 1-4,
  "bridge_hints": ["hint1", "hint2"],  // For bridge: keywords to find intermediate entity
  "temporal_context": null,
  "expected_answer_type": "text|number|date|boolean|list",
  "compression_preference": 0.3-0.7,
  "diversity_preference": 0.3-0.7,
  "recommended_algorithm": "bads|fl_greedy|simple_icas|top_k_rerank"
}

Algorithm selection guide (실험 결과 기반 - 2024.11.30 업데이트):
- bridge (2-hop): "fl_greedy" - 52.8% EM (bads 44.4%보다 높음)
- comparison: "simple_icas" - 71.4% EM, 토큰 효율적
- compositional (3+ hops): "fl_greedy" - 복잡한 multi-hop 최적화
- factoid (1 hop): "top_k_rerank" - 단순하고 안정적
- temporal: "top_k_rerank" - 날짜/시간 관련은 안정적 방법
- inference: "fl_greedy" - 추론 필요시 다양한 문서 필요

Query types:
- factoid: Simple fact lookup (1 hop)
- bridge: Find X, then use X to find Y (2 hops) - MUST include bridge_hints!
- comparison: Compare two entities
- compositional: Multiple conditions/constraints"""

    def _create_extraction_prompt(self, query: str, context: str) -> str:
        """
        Create extraction prompt with examples
        """
        examples = self._get_few_shot_examples()

        prompt = f"""Analyze this question and extract information requirements.

{context}

Question: "{query}"

{examples}

Now analyze the question above and output JSON:"""

        return prompt

    def _get_few_shot_examples(self) -> str:
        """
        Few-shot examples for better extraction - HotpotQA style
        Bridge questions MUST include bridge_hints to find intermediate entity
        """
        return """Examples:

Q: "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?"
{
  "entities": ["Corliss Archer", "Kiss and Tell"],
  "entity_importance": [1.0, 0.9],
  "attributes": ["actress", "government_position"],
  "operations": ["find", "extract"],
  "query_type": "bridge",
  "reasoning_hops": 2,
  "bridge_hints": ["portrayed", "actress", "woman", "played", "starred"],
  "temporal_context": null,
  "expected_answer_type": "text",
  "compression_preference": 0.4,
  "diversity_preference": 0.5,
  "recommended_algorithm": "fl_greedy"
}

Q: "The arena where the Lewiston Maineiacs played their home games can seat how many people?"
{
  "entities": ["Lewiston Maineiacs"],
  "entity_importance": [1.0],
  "attributes": ["arena", "seating_capacity"],
  "operations": ["find", "extract"],
  "query_type": "bridge",
  "reasoning_hops": 2,
  "bridge_hints": ["arena", "home games", "played", "stadium", "coliseum"],
  "temporal_context": null,
  "expected_answer_type": "number",
  "compression_preference": 0.4,
  "diversity_preference": 0.5,
  "recommended_algorithm": "fl_greedy"
}

Q: "Were Scott Derrickson and Ed Wood of the same nationality?"
{
  "entities": ["Scott Derrickson", "Ed Wood"],
  "entity_importance": [1.0, 1.0],
  "attributes": ["nationality"],
  "operations": ["compare"],
  "query_type": "comparison",
  "reasoning_hops": 2,
  "bridge_hints": [],
  "temporal_context": null,
  "expected_answer_type": "boolean",
  "compression_preference": 0.5,
  "diversity_preference": 0.7,
  "recommended_algorithm": "simple_icas"
}

Q: "What is the capital of France?"
{
  "entities": ["France"],
  "entity_importance": [1.0],
  "attributes": ["capital_city"],
  "operations": ["extract"],
  "query_type": "factoid",
  "reasoning_hops": 1,
  "bridge_hints": [],
  "temporal_context": null,
  "expected_answer_type": "text",
  "compression_preference": 0.7,
  "diversity_preference": 0.3,
  "recommended_algorithm": "top_k_rerank"
}

Q: "When did the first iPhone release and what were its main features?"
{
  "entities": ["iPhone"],
  "entity_importance": [1.0],
  "attributes": ["release_date", "features"],
  "operations": ["find", "extract"],
  "query_type": "temporal",
  "reasoning_hops": 1,
  "bridge_hints": [],
  "temporal_context": "first",
  "expected_answer_type": "text",
  "compression_preference": 0.5,
  "diversity_preference": 0.4,
  "recommended_algorithm": "top_k_rerank"
}

Q: "Who founded Apple and Microsoft, and how did their paths cross?"
{
  "entities": ["Apple", "Microsoft"],
  "entity_importance": [1.0, 1.0],
  "attributes": ["founder", "history", "relationship"],
  "operations": ["find", "compare", "extract"],
  "query_type": "compositional",
  "reasoning_hops": 3,
  "bridge_hints": ["founder", "CEO", "started", "created"],
  "temporal_context": null,
  "expected_answer_type": "text",
  "compression_preference": 0.3,
  "diversity_preference": 0.6,
  "recommended_algorithm": "fl_greedy"
}
"""

    def _build_context(self, history: Optional[Union[List[str], Dict[str, Any]]]) -> str:
        """
        Build context string from history
        """
        if not history:
            return ""

        if isinstance(history, list):
            context = "Conversation history:\n"
            for i, turn in enumerate(history[-3:], 1):  # Last 3 turns
                context += f"{i}. {turn}\n"
            return context

        elif isinstance(history, dict):
            # Handle dict format (e.g., from datasets)
            context = "Context:\n"
            for key, value in history.items():
                if key not in ['question', 'query']:
                    context += f"{key}: {value}\n"
            return context

        return ""

    def _convert_to_iri(self, gpt_output: Dict[str, Any]) -> IRI:
        """
        Convert GPT-5 output to standard IRI object

        Stores enhanced information in constraints dict for backward compatibility
        """
        # Extract basic fields (required by IRI)
        entities = gpt_output.get("entities", [])
        attributes = gpt_output.get("attributes", [])
        operations = gpt_output.get("operations", [])
        temporal_context = gpt_output.get("temporal_context")

        # Store enhanced fields in constraints
        constraints = {
            # Enhanced information (NEW)
            "query_type": gpt_output.get("query_type", "unknown"),
            "reasoning_hops": gpt_output.get("reasoning_hops", 1),
            "entity_importance": gpt_output.get("entity_importance", []),
            "expected_answer_type": gpt_output.get("expected_answer_type", "text"),
            "compression_preference": gpt_output.get("compression_preference", 0.5),
            "diversity_preference": gpt_output.get("diversity_preference", 0.5),

            # Bridge hints for multi-hop reasoning (NEW)
            "bridge_hints": gpt_output.get("bridge_hints", []),

            # Algorithm recommendation (NEW - based on experiments)
            "recommended_algorithm": gpt_output.get("recommended_algorithm", "top_k_rerank"),

            # Compatibility fields
            "extractor": "gpt5_nano",
            "model": self.model
        }

        # Create standard IRI object
        iri = IRI(
            entities=entities,
            attributes=attributes,
            operations=operations,
            temporal_context=temporal_context,
            required_modalities=["text"],  # Default
            constraints=constraints
        )

        return iri

    def _fallback_extraction(self, query: str) -> IRI:
        """
        Fallback to basic keyword extraction if GPT-5 fails
        Extract proper nouns (capitalized words) from query
        """
        logger.warning("Using fallback extraction")

        import re

        # Extract capitalized words/phrases (proper nouns)
        # Pattern: Words starting with capital letter, not at sentence start
        words = query.split()
        entities = []

        # Skip common question words
        skip_words = {'what', 'who', 'where', 'when', 'which', 'how', 'why',
                      'is', 'are', 'was', 'were', 'the', 'a', 'an', 'and', 'or'}

        for i, word in enumerate(words):
            # Clean punctuation
            clean_word = re.sub(r'[^\w\s]', '', word)
            if not clean_word:
                continue

            # Check if capitalized (and not first word or after punctuation)
            if clean_word[0].isupper() and clean_word.lower() not in skip_words:
                # Check if previous word also capitalized (multi-word entity)
                if entities and i > 0 and words[i-1][0].isupper():
                    # Merge with previous entity
                    entities[-1] = entities[-1] + " " + clean_word
                else:
                    entities.append(clean_word)

        # Limit to top 5 entities
        entities = entities[:5]

        # If no capitalized words found, fall back to long words
        if not entities:
            entities = [w for w in words if len(w) > 5 and w.lower() not in skip_words][:3]

        return IRI(
            entities=entities,
            attributes=[],
            operations=["extract"],
            temporal_context=None,
            required_modalities=["text"],
            constraints={"extractor": "fallback"}
        )

    def _get_cache_key(
        self,
        query: str,
        history: Optional[Union[List[str], Dict[str, Any]]]
    ) -> str:
        """
        Generate cache key
        """
        import hashlib

        key_str = query
        if history:
            key_str += str(history)

        return hashlib.md5(key_str.encode()).hexdigest()

    # Helper methods for enhanced functionality

    def get_query_type(self, iri: IRI) -> str:
        """Get query type from IRI"""
        return iri.constraints.get("query_type", "unknown")

    def get_reasoning_hops(self, iri: IRI) -> int:
        """Get estimated reasoning hops"""
        return iri.constraints.get("reasoning_hops", 1)

    def get_entity_importance(self, iri: IRI) -> List[float]:
        """Get entity importance scores"""
        return iri.constraints.get("entity_importance", [])

    def get_compression_preference(self, iri: IRI) -> float:
        """Get recommended compression ratio"""
        return iri.constraints.get("compression_preference", 0.5)

    def get_diversity_preference(self, iri: IRI) -> float:
        """Get recommended diversity preference"""
        return iri.constraints.get("diversity_preference", 0.5)

    def is_multi_hop(self, iri: IRI) -> bool:
        """Check if query requires multi-hop reasoning"""
        hops = self.get_reasoning_hops(iri)
        query_type = self.get_query_type(iri)

        return hops > 1 or query_type in ["bridge", "comparison", "compositional"]
