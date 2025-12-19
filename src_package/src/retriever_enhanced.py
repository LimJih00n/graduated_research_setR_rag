"""
Enhanced Hybrid Multi-modal Retriever (2025)
Combines BM25, Dense Retrieval (ModernBERT), and Cross-modal (SigLIP)
Optimized for memory-constrained environments with sequential model loading
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
import torch
from PIL import Image
import json

# Optional imports with graceful fallbacks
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
    print("Warning: rank_bm25 not available - using mock BM25")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("Warning: chromadb not available - using in-memory storage")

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


class MockBM25:
    """Mock BM25 for testing when rank_bm25 is not available"""

    def __init__(self, corpus):
        self.corpus = corpus
        self.doc_freqs = []
        for doc in corpus:
            self.doc_freqs.append({word: 1 for word in doc})

    def get_scores(self, query):
        scores = []
        query_words = set(query)
        for doc in self.corpus:
            doc_words = set(doc)
            score = len(query_words & doc_words) / max(len(doc_words), 1)
            scores.append(score)
        return np.array(scores)


class EnhancedHybridRetriever:
    """
    Advanced Multi-modal retriever combining BM25, Dense Retrieval (ModernBERT), and Cross-modal (SigLIP)
    Optimized for memory-constrained environments with sequential model loading
    """

    def __init__(self, config: RetrieverConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Initializing Enhanced Hybrid Multi-modal Retriever on {self.device}")

        # Initialize sequential embedding manager (2025 upgrade)
        self.embedding_manager = SequentialEmbeddingManager(
            max_memory_gb=getattr(config, 'max_memory_gb', 4.0),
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

        # Initialize vector database or in-memory storage
        self.vector_db = None
        self.text_collection = None
        self.image_collection = None
        self.text_embeddings = {}  # Fallback in-memory storage
        self.image_embeddings = {}

        if config.vector_db == "chromadb" and CHROMADB_AVAILABLE:
            try:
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
                logger.info("ChromaDB initialized successfully")
                self.use_chromadb = True
            except Exception as e:
                logger.warning(f"Failed to initialize ChromaDB: {e}")
                self.use_chromadb = False
        else:
            self.use_chromadb = False

        self.documents = {}  # Store documents by ID

        # Initialize IRI Query Builder
        self.query_builder = IRIQueryBuilder()

        logger.info("Enhanced Hybrid Retriever initialized successfully")

    def index_documents(self, documents: List[Document]):
        """
        Index documents for retrieval with enhanced multi-modal support

        Args:
            documents: List of Document objects to index
        """
        logger.info(f"Indexing {len(documents)} documents")

        text_docs = []
        image_docs = []
        chart_docs = []

        for doc in documents:
            self.documents[doc.doc_id] = doc

            if doc.modality == ModalityType.TEXT:
                text_docs.append(doc)
            elif doc.modality in [ModalityType.IMAGE, ModalityType.CHART, ModalityType.TABLE]:
                if isinstance(doc.content, Image.Image):
                    image_docs.append(doc)
                else:
                    # Treat non-PIL image content as text
                    chart_docs.append(doc)
                    text_docs.append(doc)

        # Index text documents
        if text_docs:
            self._index_text_documents(text_docs)

        # Index image documents
        if image_docs:
            self._index_image_documents(image_docs)

        logger.info(f"Indexed {len(text_docs)} text, {len(image_docs)} image, and {len(chart_docs)} chart documents")

    def _index_text_documents(self, documents: List[Document]):
        """Index text documents for BM25 and dense retrieval with ModernBERT"""
        logger.info(f"Indexing {len(documents)} text documents")

        # Prepare for BM25
        if self.config.use_bm25:
            try:
                tokenized_corpus = [doc.content.lower().split() for doc in documents]

                if BM25_AVAILABLE:
                    self.bm25 = BM25Okapi(tokenized_corpus)
                else:
                    self.bm25 = MockBM25(tokenized_corpus)

                self.bm25_corpus = documents
                self.bm25_doc_ids = [doc.doc_id for doc in documents]
                logger.info("BM25 index created successfully")
            except Exception as e:
                logger.warning(f"Failed to create BM25 index: {e}")

        # Prepare for dense retrieval with ModernBERT
        if self.config.use_dense:
            try:
                texts = [doc.content for doc in documents]
                logger.info("Computing text embeddings with ModernBERT...")
                embeddings = self.embedding_manager.encode_texts(texts)

                if self.use_chromadb and self.text_collection is not None:
                    # Store in ChromaDB
                    ids = [doc.doc_id for doc in documents]
                    metadatas = [{"modality": "text", "doc_id": doc.doc_id} for doc in documents]

                    self.text_collection.add(
                        embeddings=embeddings.tolist(),
                        documents=[doc.content[:1000] for doc in documents],  # Truncate for storage
                        metadatas=metadatas,
                        ids=ids
                    )
                    logger.info(f"Stored {len(embeddings)} text embeddings in ChromaDB")
                else:
                    # Store in memory
                    for i, doc in enumerate(documents):
                        self.text_embeddings[doc.doc_id] = embeddings[i]
                    logger.info(f"Stored {len(embeddings)} text embeddings in memory")

            except Exception as e:
                logger.warning(f"Failed to index dense text embeddings: {e}")

    def _index_image_documents(self, documents: List[Document]):
        """Index image documents with SigLIP"""
        logger.info(f"Indexing {len(documents)} image documents")

        if not self.config.use_clip:
            logger.info("Image indexing disabled in config")
            return

        try:
            images = [doc.content for doc in documents]
            logger.info("Computing image embeddings with SigLIP...")
            embeddings = self.embedding_manager.encode_images(images)

            if self.use_chromadb and self.image_collection is not None:
                # Store in ChromaDB
                ids = [doc.doc_id for doc in documents]
                metadatas = [{"modality": "image", "doc_id": doc.doc_id} for doc in documents]

                self.image_collection.add(
                    embeddings=embeddings.tolist(),
                    documents=[f"image_{doc.doc_id}" for doc in documents],  # Placeholder text
                    metadatas=metadatas,
                    ids=ids
                )
                logger.info(f"Stored {len(embeddings)} image embeddings in ChromaDB")
            else:
                # Store in memory
                for i, doc in enumerate(documents):
                    self.image_embeddings[doc.doc_id] = embeddings[i]
                logger.info(f"Stored {len(embeddings)} image embeddings in memory")

        except Exception as e:
            logger.warning(f"Failed to index image embeddings: {e}")

    def retrieve_multimodal(
        self,
        query: str,
        k: int = 10,
        modality_weights: Optional[Dict[str, float]] = None
    ) -> List[Document]:
        """
        Retrieve documents using hybrid multi-modal approach

        Args:
            query: Search query
            k: Number of documents to return
            modality_weights: Weights for different retrieval methods

        Returns:
            List of retrieved documents with relevance scores
        """
        if modality_weights is None:
            modality_weights = {
                "bm25": 0.3,
                "dense": 0.5,
                "cross_modal": 0.2
            }

        all_scores = {}

        # BM25 retrieval
        if self.config.use_bm25 and self.bm25 is not None:
            bm25_scores = self._retrieve_bm25(query, k * 2)  # Get more candidates
            for doc_id, score in bm25_scores.items():
                all_scores[doc_id] = all_scores.get(doc_id, 0) + modality_weights["bm25"] * score

        # Dense retrieval
        if self.config.use_dense:
            dense_scores = self._retrieve_dense(query, k * 2)
            for doc_id, score in dense_scores.items():
                all_scores[doc_id] = all_scores.get(doc_id, 0) + modality_weights["dense"] * score

        # Cross-modal retrieval (text query -> images)
        if self.config.use_clip:
            cross_modal_scores = self._retrieve_cross_modal(query, k * 2)
            for doc_id, score in cross_modal_scores.items():
                all_scores[doc_id] = all_scores.get(doc_id, 0) + modality_weights["cross_modal"] * score

        # Sort by combined score and return top-k
        sorted_results = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        # Convert to Document objects with scores
        results = []
        for doc_id, score in sorted_results:
            if doc_id in self.documents:
                doc = self.documents[doc_id]
                doc.relevance_score = score
                results.append(doc)

        logger.info(f"Retrieved {len(results)} documents for query: '{query[:50]}...'")
        return results

    def _retrieve_bm25(self, query: str, k: int) -> Dict[str, float]:
        """Retrieve using BM25"""
        if self.bm25 is None:
            return {}

        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k results
        top_indices = np.argsort(scores)[-k:][::-1]

        results = {}
        for idx in top_indices:
            if idx < len(self.bm25_doc_ids) and scores[idx] > 0:
                doc_id = self.bm25_doc_ids[idx]
                results[doc_id] = float(scores[idx])

        return results

    def _retrieve_dense(self, query: str, k: int) -> Dict[str, float]:
        """Retrieve using dense embeddings"""
        try:
            query_embedding = self.embedding_manager.encode_texts([query])[0]

            if self.use_chromadb and self.text_collection is not None:
                # Use ChromaDB
                results = self.text_collection.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=k
                )

                score_dict = {}
                if results['ids'] and results['distances']:
                    for doc_id, distance in zip(results['ids'][0], results['distances'][0]):
                        # Convert distance to similarity score
                        similarity = 1 / (1 + distance)
                        score_dict[doc_id] = similarity

                return score_dict
            else:
                # Use in-memory embeddings
                scores = {}
                for doc_id, embedding in self.text_embeddings.items():
                    # Cosine similarity
                    similarity = np.dot(query_embedding, embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                    )
                    scores[doc_id] = float(similarity)

                # Return top-k
                sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
                return dict(sorted_scores)

        except Exception as e:
            logger.warning(f"Dense retrieval failed: {e}")
            return {}

    def _retrieve_cross_modal(self, query: str, k: int) -> Dict[str, float]:
        """Retrieve images using text query (cross-modal)"""
        if not self.config.use_clip or len(self.image_embeddings) == 0:
            return {}

        try:
            # For cross-modal, we need a text encoder that matches the image space
            # This is a simplified version - in practice, would use CLIP/SigLIP text encoder
            query_embedding = self.embedding_manager.encode_texts([query])[0]

            scores = {}
            for doc_id, embedding in self.image_embeddings.items():
                # Cross-modal similarity (simplified)
                similarity = np.dot(query_embedding, embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                )
                scores[doc_id] = float(similarity)

            # Return top-k
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            return dict(sorted_scores)

        except Exception as e:
            logger.warning(f"Cross-modal retrieval failed: {e}")
            return {}

    def retrieve_with_iri(self, iri: IRI, k: int = None, use_multiple_queries: bool = True) -> List[Document]:
        """
        Retrieve documents using IRI-based approach with enhanced query generation

        Args:
            iri: Information Requirement Intent object
            k: Number of documents to return (default from config)
            use_multiple_queries: Whether to use multiple query variants

        Returns:
            List of retrieved documents ranked by relevance
        """
        if k is None:
            k = getattr(self.config, 'top_k', 10)

        logger.info(f"Retrieving with IRI: entities={iri.entities}, modalities={iri.required_modalities}")

        if use_multiple_queries:
            # Generate multiple query variants for comprehensive retrieval
            queries = self.query_builder.build_multiple_queries(iri, num_variants=3)
            logger.info(f"Generated {len(queries)} query variants")
        else:
            queries = [self.query_builder.build_search_query(iri)]

        # Adjust modality weights based on IRI requirements
        modality_weights = self._compute_iri_weights(iri)

        all_results = []
        query_weights = [1.0, 0.7, 0.5]  # Decreasing weights for query variants

        # Execute searches for each query variant
        for i, query in enumerate(queries):
            weight = query_weights[i] if i < len(query_weights) else 0.3
            results = self.retrieve_multimodal(query, k * 2, modality_weights)

            # Apply query variant weight
            for doc in results:
                if hasattr(doc, 'relevance_score') and doc.relevance_score is not None:
                    doc.relevance_score *= weight
                else:
                    doc.relevance_score = weight * 0.5

            all_results.extend(results)

        # Merge and deduplicate results
        final_results = self._merge_and_rank_results(all_results)

        # Apply IRI-specific post-processing
        final_results = self._apply_iri_post_processing(final_results, iri)

        return final_results[:k]

    def _compute_iri_weights(self, iri: IRI) -> Dict[str, float]:
        """Compute retrieval method weights based on IRI requirements"""
        weights = {"bm25": 0.3, "dense": 0.5, "cross_modal": 0.2}

        # Adjust based on required modalities
        if "image" in iri.required_modalities or "chart" in iri.required_modalities:
            weights["cross_modal"] = 0.4
            weights["dense"] = 0.4
            weights["bm25"] = 0.2
        elif "text" in iri.required_modalities:
            weights["dense"] = 0.6
            weights["bm25"] = 0.3
            weights["cross_modal"] = 0.1

        return weights

    def _merge_and_rank_results(self, results: List[Document]) -> List[Document]:
        """Merge results from multiple queries and remove duplicates"""
        doc_scores = {}

        for doc in results:
            doc_id = doc.doc_id
            score = getattr(doc, 'relevance_score', 0.0)

            if doc_id in doc_scores:
                # Combine scores (max or average)
                doc_scores[doc_id] = max(doc_scores[doc_id], score)
            else:
                doc_scores[doc_id] = score

        # Sort by score and return documents
        sorted_doc_ids = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)

        final_results = []
        for doc_id in sorted_doc_ids:
            if doc_id in self.documents:
                doc = self.documents[doc_id]
                doc.relevance_score = doc_scores[doc_id]
                final_results.append(doc)

        return final_results

    def _apply_iri_post_processing(self, results: List[Document], iri: IRI) -> List[Document]:
        """Apply IRI-specific boosting and filtering"""
        boosted_results = []

        for doc in results:
            boost_factor = 1.0

            # Entity boosting
            if iri.entities:
                content_lower = doc.content.lower() if isinstance(doc.content, str) else ""
                entity_matches = sum(1 for entity in iri.entities
                                   if entity.lower() in content_lower)
                if entity_matches > 0:
                    boost_factor *= (1.0 + 0.2 * entity_matches)

            # Modality preference boosting
            if iri.required_modalities:
                if doc.modality.value.lower() in [m.lower() for m in iri.required_modalities]:
                    boost_factor *= 1.3

            # Apply boost
            if hasattr(doc, 'relevance_score') and doc.relevance_score is not None:
                doc.relevance_score *= boost_factor
            else:
                doc.relevance_score = boost_factor * 0.5

            boosted_results.append(doc)

        # Re-sort after boosting
        boosted_results.sort(key=lambda x: getattr(x, 'relevance_score', 0.0), reverse=True)
        return boosted_results

    def get_index(self) -> Dict[str, Any]:
        """Get current index state for saving"""
        try:
            index_data = {
                "documents": dict(self.documents),  # Convert from dict to ensure serializable
                "text_embeddings": dict(self.text_embeddings),
                "image_embeddings": dict(self.image_embeddings),
                "bm25_corpus": self.bm25_corpus,
                "bm25_doc_ids": getattr(self, 'bm25_doc_ids', []),
                "config": {
                    "use_bm25": self.config.use_bm25,
                    "use_dense": self.config.use_dense,
                    "use_clip": self.config.use_clip,
                    "text_encoder": self.config.text_encoder,
                },
                "metadata": {
                    "indexed_documents": len(self.documents),
                    "text_embeddings_count": len(self.text_embeddings),
                    "image_embeddings_count": len(self.image_embeddings),
                    "device": self.device
                }
            }

            logger.info(f"Index data prepared: {len(self.documents)} docs, "
                       f"{len(self.text_embeddings)} text embeddings, "
                       f"{len(self.image_embeddings)} image embeddings")

            return index_data

        except Exception as e:
            logger.error(f"Failed to prepare index data: {e}")
            raise

    def load_index(self, index_data: Dict[str, Any]):
        """Load index state from saved data"""
        try:
            # Load documents
            if "documents" in index_data:
                self.documents = index_data["documents"]
                logger.info(f"Loaded {len(self.documents)} documents")

            # Load embeddings
            if "text_embeddings" in index_data:
                self.text_embeddings = index_data["text_embeddings"]
                logger.info(f"Loaded {len(self.text_embeddings)} text embeddings")

            if "image_embeddings" in index_data:
                self.image_embeddings = index_data["image_embeddings"]
                logger.info(f"Loaded {len(self.image_embeddings)} image embeddings")

            # Load BM25 data
            if "bm25_corpus" in index_data and "bm25_doc_ids" in index_data:
                self.bm25_corpus = index_data["bm25_corpus"]
                self.bm25_doc_ids = index_data["bm25_doc_ids"]

                # Rebuild BM25 index
                if self.bm25_corpus and BM25_AVAILABLE:
                    try:
                        from rank_bm25 import BM25Okapi
                        self.bm25 = BM25Okapi(self.bm25_corpus)
                        logger.info(f"Rebuilt BM25 index with {len(self.bm25_corpus)} documents")
                    except ImportError:
                        self.bm25 = MockBM25(self.bm25_corpus)
                        logger.info("Using Mock BM25 (rank_bm25 not available)")

            # Load metadata
            if "metadata" in index_data:
                metadata = index_data["metadata"]
                logger.info(f"Index metadata: {metadata}")

            logger.info("✅ Index loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            raise

    def save_index(self, filepath: Union[str, Path]):
        """Save index to file"""
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)

            index_data = self.get_index()

            with open(filepath, 'wb') as f:
                pickle.dump(index_data, f, protocol=pickle.HIGHEST_PROTOCOL)

            logger.info(f"✅ Index saved to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save index to {filepath}: {e}")
            raise

    def load_index_from_file(self, filepath: Union[str, Path]):
        """Load index from file"""
        try:
            filepath = Path(filepath)

            if not filepath.exists():
                raise FileNotFoundError(f"Index file not found: {filepath}")

            with open(filepath, 'rb') as f:
                index_data = pickle.load(f)

            self.load_index(index_data)
            logger.info(f"✅ Index loaded from {filepath}")

        except Exception as e:
            logger.error(f"Failed to load index from {filepath}: {e}")
            raise

    def get_embeddings(self) -> Optional[np.ndarray]:
        """Get text embeddings as numpy array (for caching)"""
        try:
            if not self.text_embeddings:
                return None

            # Convert embeddings dict to ordered array
            doc_ids = sorted(self.text_embeddings.keys())
            embeddings = []

            for doc_id in doc_ids:
                embedding = self.text_embeddings[doc_id]
                if isinstance(embedding, torch.Tensor):
                    embedding = embedding.cpu().numpy()
                embeddings.append(embedding)

            if embeddings:
                embeddings_array = np.vstack(embeddings)
                logger.debug(f"Extracted embeddings: {embeddings_array.shape}")
                return embeddings_array
            else:
                return None

        except Exception as e:
            logger.warning(f"Failed to extract embeddings: {e}")
            return None

    def setup_chromadb_persistence(self, persist_directory: str):
        """Setup ChromaDB with persistent storage"""
        try:
            if not CHROMADB_AVAILABLE:
                logger.warning("ChromaDB not available, falling back to in-memory storage")
                return False

            persist_path = Path(persist_directory)
            persist_path.mkdir(parents=True, exist_ok=True)

            # Initialize persistent ChromaDB client
            self.chroma_client = chromadb.PersistentClient(
                path=str(persist_path),
                settings=Settings(
                    allow_reset=True,
                    anonymized_telemetry=False
                )
            )

            # Create or get collections with persistence
            try:
                self.text_collection = self.chroma_client.create_collection(
                    name="text_documents",
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info("Created new text collection")
            except Exception:
                # Collection might already exist
                self.text_collection = self.chroma_client.get_collection("text_documents")
                logger.info(f"Using existing text collection with {self.text_collection.count()} documents")

            try:
                self.image_collection = self.chroma_client.create_collection(
                    name="image_documents",
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info("Created new image collection")
            except Exception:
                self.image_collection = self.chroma_client.get_collection("image_documents")
                logger.info(f"Using existing image collection with {self.image_collection.count()} documents")

            self.use_chromadb = True
            logger.info(f"✅ ChromaDB persistence enabled at {persist_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to setup ChromaDB persistence: {e}")
            self.use_chromadb = False
            return False

    def cleanup(self):
        """Clean up resources and free memory"""
        if self.embedding_manager:
            self.embedding_manager.cleanup()

        if self.text_encoder:
            del self.text_encoder

        self.text_embeddings.clear()
        self.image_embeddings.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Enhanced Hybrid Retriever cleaned up")


# Factory function for easy initialization
def create_enhanced_retriever(config: RetrieverConfig) -> EnhancedHybridRetriever:
    """Create and return a configured enhanced retriever"""
    return EnhancedHybridRetriever(config)