import os
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
import torch
from PIL import Image
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not available")

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("Warning: rank_bm25 not available")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("Warning: chromadb not available")

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

import hashlib

from .data_structures import Document, ModalityType, IRI
from .config import RetrieverConfig
from .iri_query_builder import IRIQueryBuilder
from .embedding_models import SequentialEmbeddingManager


class HybridRetriever:
    """
    Advanced Multi-modal retriever combining BM25, Dense Retrieval (ModernBERT), and Cross-modal (SigLIP)
    Optimized for memory-constrained environments with sequential model loading
    """

    def __init__(self, config: RetrieverConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Initializing Advanced Hybrid Multi-modal Retriever on {self.device}")

        # Initialize sequential embedding manager (2025 upgrade)
        self.embedding_manager = SequentialEmbeddingManager(
            max_memory_gb=config.max_memory_gb,
            device=self.device
        )

        # Legacy sentence transformer support (fallback)
        self.text_encoder = None
        if config.use_dense and SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.text_encoder = SentenceTransformer(config.text_encoder)
                self.text_encoder.to(self.device)
                logger.info(f"Loaded fallback text encoder: {config.text_encoder}")
            except Exception as e:
                logger.warning(f"Failed to load sentence transformer: {e}")

        # Initialize BM25
        self.bm25 = None
        self.bm25_corpus = []
        self.bm25_doc_ids = []

        # Initialize vector database
        self.vector_db = None
        if config.vector_db == "chromadb" and CHROMADB_AVAILABLE:
            self.client = chromadb.Client(Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory="./chroma_db"
            ))

            # Create separate collections for text and images
            self.text_collection = self.client.get_or_create_collection(
                name="text_documents",
                metadata={"hnsw:space": "cosine"}
            )
            self.image_collection = self.client.get_or_create_collection(
                name="image_documents",
                metadata={"hnsw:space": "cosine"}
            )

        self.documents = {}  # Store documents by ID

        # Initialize IRI Query Builder
        self.query_builder = IRIQueryBuilder()

        logger.info("Hybrid Retriever initialized successfully")

    def index_documents(self, documents: List[Document]):
        """
        Index documents for retrieval

        Args:
            documents: List of Document objects to index
        """
        logger.info(f"Indexing {len(documents)} documents")

        text_docs = []
        image_docs = []

        for doc in documents:
            self.documents[doc.doc_id] = doc

            if doc.modality == ModalityType.TEXT:
                text_docs.append(doc)
            elif doc.modality == ModalityType.IMAGE:
                image_docs.append(doc)

        # Index text documents
        if text_docs:
            self._index_text_documents(text_docs)

        # Index image documents
        if image_docs:
            self._index_image_documents(image_docs)

        logger.info(f"Indexed {len(text_docs)} text and {len(image_docs)} image documents")

    def _index_text_documents(self, documents: List[Document]):
        """Index text documents for BM25 and dense retrieval"""

        # Prepare for BM25
        if self.config.use_bm25:
            tokenized_corpus = [doc.content.lower().split() for doc in documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.bm25_corpus = documents

        # Prepare for dense retrieval
        if self.config.use_dense:
            texts = [doc.content for doc in documents]
            embeddings = self.text_encoder.encode(texts, convert_to_numpy=True)

            # Store in vector database
            ids = [doc.doc_id for doc in documents]
            metadatas = [{"modality": "text", "doc_id": doc.doc_id} for doc in documents]

            self.text_collection.add(
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )

            # Store embeddings in documents
            for doc, embedding in zip(documents, embeddings):
                doc.embedding = embedding

    def _index_image_documents(self, documents: List[Document]):
        """Index image documents using SigLIP"""

        if not self.config.use_clip:
            logger.warning("Vision model not enabled, skipping image indexing")
            return

        embeddings = []
        ids = []
        metadatas = []

        for doc in documents:
            # Process image with SigLIP
            if isinstance(doc.content, str):
                # If content is path to image
                image = Image.open(doc.content)
            else:
                # If content is image array
                image = Image.fromarray(doc.content)

            inputs = self.vision_processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                # SigLIP has dedicated methods for features
                image_features = self.vision_model.get_image_features(**inputs)
                embedding = image_features.cpu().numpy().squeeze()

            embeddings.append(embedding)
            ids.append(doc.doc_id)
            metadatas.append({"modality": "image", "doc_id": doc.doc_id})

            doc.embedding = embedding

        # Store in vector database
        if embeddings:
            self.image_collection.add(
                embeddings=[e.tolist() for e in embeddings],
                metadatas=metadatas,
                ids=ids
            )

    def retrieve_multimodal(
        self,
        query: str,
        k: int = None,
        modality_filter: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Retrieve documents using multi-modal hybrid search

        Args:
            query: Search query
            k: Number of documents to retrieve
            modality_filter: List of modalities to include (e.g., ["text", "image"])

        Returns:
            List of retrieved documents with relevance scores
        """
        if k is None:
            k = self.config.initial_retrieve_k

        results = []

        # Retrieve text documents
        if modality_filter is None or "text" in modality_filter:
            text_results = self._retrieve_text(query, k)
            results.extend(text_results)

        # Retrieve image documents
        if modality_filter is None or "image" in modality_filter:
            if self.config.use_clip:
                image_results = self._retrieve_images(query, k // 2)  # Retrieve fewer images
                results.extend(image_results)

        # Combine and re-rank results
        results = self._rerank_results(results, query, k)

        return results

    def _retrieve_text(self, query: str, k: int) -> List[Document]:
        """Retrieve text documents using BM25 and dense retrieval"""

        scores = {}

        # BM25 retrieval
        if self.config.use_bm25 and self.bm25:
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)

            for doc, score in zip(self.bm25_corpus, bm25_scores):
                scores[doc.doc_id] = {"bm25": score, "doc": doc}

        # Dense retrieval
        if self.config.use_dense:
            query_embedding = self.text_encoder.encode([query], convert_to_numpy=True)

            results = self.text_collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=k
            )

            for i, doc_id in enumerate(results["ids"][0]):
                if doc_id in scores:
                    scores[doc_id]["dense"] = 1.0 / (i + 1)  # Use rank as score
                else:
                    doc = self.documents.get(doc_id)
                    if doc:
                        scores[doc_id] = {"dense": 1.0 / (i + 1), "doc": doc}

        # Combine scores
        final_results = []
        for doc_id, score_dict in scores.items():
            doc = score_dict["doc"]

            # Hybrid score combining BM25 and dense
            combined_score = 0.0
            if "bm25" in score_dict:
                combined_score += 0.5 * score_dict["bm25"]
            if "dense" in score_dict:
                combined_score += 0.5 * score_dict["dense"]

            doc.relevance_score = combined_score
            final_results.append(doc)

        # Sort by combined score
        final_results.sort(key=lambda x: x.relevance_score, reverse=True)

        return final_results[:k]

    def _retrieve_images(self, query: str, k: int) -> List[Document]:
        """Retrieve images using SigLIP"""

        # Encode query text with SigLIP
        inputs = self.vision_processor(text=query, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            # SigLIP text embeddings
            text_features = self.vision_model.get_text_features(**inputs)
            query_embedding = text_features.cpu().numpy().squeeze()

        # Search in image collection
        results = self.image_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k
        )

        retrieved_docs = []
        for i, doc_id in enumerate(results["ids"][0]):
            doc = self.documents.get(doc_id)
            if doc:
                # Use cosine similarity as relevance score
                doc.relevance_score = results["distances"][0][i]
                retrieved_docs.append(doc)

        return retrieved_docs

    def _rerank_results(
        self,
        results: List[Document],
        query: str,
        k: int
    ) -> List[Document]:
        """
        Re-rank results considering both relevance and diversity

        Args:
            results: Initial retrieval results
            query: Search query
            k: Final number of documents

        Returns:
            Re-ranked documents
        """
        if len(results) <= k:
            return results

        # Simple re-ranking based on relevance scores
        # In a full implementation, this would use MMR or other diversity methods
        results.sort(key=lambda x: x.relevance_score, reverse=True)

        return results[:k]

    def encode_cross_modal(self, item: Union[str, Image.Image]) -> np.ndarray:
        """
        Encode text or image using SigLIP for cross-modal comparison

        Args:
            item: Text string or PIL Image

        Returns:
            Normalized embedding vector
        """
        if not self.config.use_clip:
            raise ValueError("Vision model not enabled in configuration")

        if isinstance(item, str):
            # Encode text
            inputs = self.vision_processor(text=item, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                features = self.vision_model.get_text_features(**inputs)
        else:
            # Encode image
            inputs = self.vision_processor(images=item, return_tensors="pt").to(self.device)
            with torch.no_grad():
                features = self.vision_model.get_image_features(**inputs)

        # Normalize
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().squeeze()

    def clear_index(self):
        """Clear all indexed documents"""
        self.documents = {}
        self.bm25 = None
        self.bm25_corpus = []

        # Clear vector database collections
        if hasattr(self, 'text_collection'):
            self.client.delete_collection("text_documents")
            self.text_collection = self.client.create_collection(
                name="text_documents",
                metadata={"hnsw:space": "cosine"}
            )

        if hasattr(self, 'image_collection'):
            self.client.delete_collection("image_documents")
            self.image_collection = self.client.create_collection(
                name="image_documents",
                metadata={"hnsw:space": "cosine"}
            )

    def retrieve_with_iri(
        self,
        iri: IRI,
        k: int = None,
        use_multiple_queries: bool = True
    ) -> List[Document]:
        """
        Retrieve documents using IRI (Information Requirement Intent)

        Args:
            iri: Information Requirements Intent
            k: Number of documents to retrieve
            use_multiple_queries: Whether to use multiple query variants

        Returns:
            List of retrieved documents with relevance scores
        """
        if k is None:
            k = self.config.initial_retrieve_k

        logger.info(f"Retrieving with IRI: entities={iri.entities[:3]}, modalities={iri.required_modalities}")

        all_results = {}  # Use dict to deduplicate by doc_id

        if use_multiple_queries:
            # Generate multiple query variants for comprehensive retrieval
            queries = self.query_builder.build_multiple_queries(iri, num_variants=3)
            logger.debug(f"Generated {len(queries)} query variants")
        else:
            # Use single optimized query
            main_query = self.query_builder.build_search_query(iri)
            queries = [main_query]

        # Execute searches with each query variant
        for i, query in enumerate(queries):
            logger.debug(f"Searching with query {i+1}: '{query}'")

            # Retrieve with this query
            results = self.retrieve_multimodal(
                query=query,
                k=k // len(queries) + 20,  # Slightly more per query to ensure coverage
                modality_filter=iri.required_modalities
            )

            # Add to combined results with boosting for primary query
            query_boost = 1.0 if i == 0 else 0.7  # Boost primary query results

            for doc in results:
                doc_id = doc.doc_id
                if doc_id in all_results:
                    # Combine scores for documents found by multiple queries
                    existing_score = all_results[doc_id].relevance_score or 0.0
                    new_score = (doc.relevance_score or 0.0) * query_boost
                    all_results[doc_id].relevance_score = max(existing_score, new_score) + 0.1 * new_score
                else:
                    # First time seeing this document
                    doc.relevance_score = (doc.relevance_score or 0.0) * query_boost
                    all_results[doc_id] = doc

        # Convert back to list and sort by relevance
        final_results = list(all_results.values())
        final_results.sort(key=lambda x: x.relevance_score or 0.0, reverse=True)

        # Apply IRI-specific post-filtering and boosting
        final_results = self._apply_iri_post_processing(final_results, iri)

        logger.info(f"Retrieved {len(final_results)} unique documents from {len(queries)} query variants")
        return final_results[:k]

    def _apply_iri_post_processing(
        self,
        documents: List[Document],
        iri: IRI
    ) -> List[Document]:
        """
        Apply IRI-specific post-processing to improve retrieval quality

        Args:
            documents: Retrieved documents
            iri: Information Requirements Intent

        Returns:
            Post-processed documents with updated relevance scores
        """
        if not documents:
            return documents

        processed_docs = []

        for doc in documents:
            # Calculate IRI-specific boosting factors
            boost_factor = 1.0

            # Entity matching boost
            if doc.modality == ModalityType.TEXT and iri.entities:
                content_lower = doc.content.lower()
                entity_matches = sum(
                    1 for entity in iri.entities
                    if entity.lower() in content_lower
                )
                if entity_matches > 0:
                    boost_factor += 0.2 * entity_matches  # Boost per entity match

            # Attribute matching boost
            if doc.modality == ModalityType.TEXT and iri.attributes:
                content_lower = doc.content.lower()
                attr_matches = sum(
                    1 for attr in iri.attributes
                    if attr.lower() in content_lower
                )
                if attr_matches > 0:
                    boost_factor += 0.15 * attr_matches  # Boost per attribute match

            # Modality preference boost
            if iri.required_modalities:
                if doc.modality.value in iri.required_modalities:
                    boost_factor += 0.1  # Small boost for preferred modality

            # Temporal relevance boost (if we can detect temporal info)
            if iri.temporal_context and doc.modality == ModalityType.TEXT:
                if any(
                    term in doc.content.lower()
                    for term in ["2024", "2023", "recent", "latest", "current"]
                ):
                    boost_factor += 0.1

            # Apply boost to relevance score
            if doc.relevance_score is not None:
                doc.relevance_score = doc.relevance_score * boost_factor
            else:
                doc.relevance_score = boost_factor

            processed_docs.append(doc)

        # Re-sort after boosting
        processed_docs.sort(key=lambda x: x.relevance_score or 0.0, reverse=True)

        return processed_docs

    def explain_iri_retrieval(self, iri: IRI, results: List[Document]) -> Dict[str, Any]:
        """
        Explain how IRI-based retrieval was performed (for debugging/analysis)

        Args:
            iri: Information Requirements Intent used
            results: Retrieved documents

        Returns:
            Explanation dictionary
        """
        # Get query construction explanation
        main_query = self.query_builder.build_search_query(iri)
        query_explanation = self.query_builder.explain_query_construction(iri, main_query)

        # Analyze results
        modality_distribution = {}
        entity_coverage = {}
        avg_relevance = 0.0

        for doc in results:
            # Modality distribution
            modality = doc.modality.value
            modality_distribution[modality] = modality_distribution.get(modality, 0) + 1

            # Entity coverage analysis
            if doc.modality == ModalityType.TEXT:
                content_lower = doc.content.lower()
                for entity in iri.entities:
                    if entity.lower() in content_lower:
                        entity_coverage[entity] = entity_coverage.get(entity, 0) + 1

            # Average relevance
            if doc.relevance_score:
                avg_relevance += doc.relevance_score

        avg_relevance = avg_relevance / len(results) if results else 0.0

        return {
            "iri_used": {
                "entities": iri.entities,
                "attributes": iri.attributes,
                "required_modalities": iri.required_modalities,
                "temporal_context": iri.temporal_context
            },
            "query_construction": query_explanation,
            "results_analysis": {
                "total_documents": len(results),
                "modality_distribution": modality_distribution,
                "entity_coverage": entity_coverage,
                "average_relevance_score": avg_relevance,
                "top_3_scores": [doc.relevance_score for doc in results[:3] if doc.relevance_score]
            }
        }