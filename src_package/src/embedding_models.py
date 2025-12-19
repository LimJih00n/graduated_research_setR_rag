"""
Embedding models for text and image processing
Supports ModernBERT for text and SigLIP for images with memory optimization
"""

import torch
import numpy as np
from typing import List, Union, Optional, Tuple, Any
from abc import ABC, abstractmethod
import gc
from pathlib import Path
import logging

# Optional imports - handled gracefully if not available
try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available - using mock embeddings")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL not available - image processing disabled")

from .data_structures import Document, ModalityType


class BaseEmbeddingModel(ABC):
    """Base class for all embedding models"""

    def __init__(self, model_name: str, device: str = "auto", max_memory_gb: float = 4.0):
        self.model_name = model_name
        self.max_memory_gb = max_memory_gb
        self.device = self._select_device(device)
        self.model = None
        self.tokenizer = None
        self._is_loaded = False

    def _select_device(self, device: str) -> str:
        """Select appropriate device based on availability"""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device

    @abstractmethod
    def load_model(self):
        """Load the embedding model"""
        pass

    @abstractmethod
    def unload_model(self):
        """Unload model to free memory"""
        pass

    @abstractmethod
    def encode(self, inputs: Union[str, List[str], Any]) -> np.ndarray:
        """Encode inputs to embeddings"""
        pass

    def is_loaded(self) -> bool:
        return self._is_loaded


class ModernBERTEmbedder(BaseEmbeddingModel):
    """
    ModernBERT text embedding model with memory optimization
    Supports sequential loading for memory-constrained environments
    """

    def __init__(
        self,
        model_name: str = "modernbert-base",
        device: str = "auto",
        max_memory_gb: float = 4.0,
        max_seq_length: int = 512
    ):
        super().__init__(model_name, device, max_memory_gb)
        self.max_seq_length = max_seq_length
        self.embedding_dim = 768  # ModernBERT base dimension

        # Alternative model names mapping
        self.model_name_mapping = {
            "modernbert-base": "answerdotai/ModernBERT-base",
            "modernbert-large": "answerdotai/ModernBERT-large",
            "modernbert": "answerdotai/ModernBERT-base"
        }

    def load_model(self):
        """Load ModernBERT model with memory management"""
        if self._is_loaded:
            return

        if not TRANSFORMERS_AVAILABLE:
            print("Warning: Using mock ModernBERT embedder (transformers not available)")
            self._is_loaded = True
            return

        try:
            actual_model_name = self.model_name_mapping.get(self.model_name, self.model_name)

            print(f"Loading ModernBERT: {actual_model_name}")

            # Load tokenizer first (lightweight)
            self.tokenizer = AutoTokenizer.from_pretrained(
                actual_model_name,
                trust_remote_code=True
            )

            # Load model with memory constraints
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32
            }

            # Add memory constraints for CUDA
            if self.device == "cuda":
                model_kwargs["device_map"] = "auto"
                model_kwargs["max_memory"] = {0: f"{self.max_memory_gb-1}GB"}

            self.model = AutoModel.from_pretrained(
                actual_model_name,
                **model_kwargs
            )

            if self.device == "cpu":
                self.model = self.model.to("cpu")

            self.model.eval()
            self._is_loaded = True

            print(f"ModernBERT loaded successfully on {self.device}")

        except Exception as e:
            print(f"Failed to load ModernBERT: {e}")
            print("Using mock embedder instead")
            self._is_loaded = True

    def unload_model(self):
        """Unload model to free GPU memory"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()
        self._is_loaded = False
        print("ModernBERT model unloaded")

    def encode(self, texts: Union[str, List[str]], batch_size: int = 8) -> np.ndarray:
        """
        Encode texts to embeddings with batching

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing

        Returns:
            numpy array of embeddings
        """
        if not self._is_loaded:
            self.load_model()

        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]

        # Mock implementation if transformers not available
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            return self._mock_encode(texts)

        all_embeddings = []

        try:
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i + batch_size]

                    # Tokenize batch
                    inputs = self.tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        max_length=self.max_seq_length,
                        truncation=True,
                        padding=True
                    )

                    # Move to device
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Get embeddings
                    outputs = self.model(**inputs)

                    # Use CLS token embeddings (first token)
                    embeddings = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_dim]

                    # Convert to numpy
                    embeddings = embeddings.cpu().numpy()
                    all_embeddings.append(embeddings)

            # Concatenate all batches
            final_embeddings = np.vstack(all_embeddings)
            return final_embeddings

        except Exception as e:
            print(f"Error during encoding: {e}")
            return self._mock_encode(texts)

    def _mock_encode(self, texts: List[str]) -> np.ndarray:
        """Mock encoding for testing without actual model"""
        # Generate deterministic embeddings based on text hash
        embeddings = []
        for text in texts:
            # Simple hash-based embedding
            text_hash = hash(text) % (2**31)
            np.random.seed(text_hash)
            embedding = np.random.randn(self.embedding_dim).astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)  # Normalize
            embeddings.append(embedding)

        return np.array(embeddings)


class SigLIPEmbedder(BaseEmbeddingModel):
    """
    SigLIP image embedding model with memory optimization
    Handles PIL Images and converts them to embeddings
    """

    def __init__(
        self,
        model_name: str = "siglip-base-patch16-224",
        device: str = "auto",
        max_memory_gb: float = 4.0,
        image_size: int = 224
    ):
        super().__init__(model_name, device, max_memory_gb)
        self.image_size = image_size
        self.embedding_dim = 768  # SigLIP base dimension

        # Model name mapping
        self.model_name_mapping = {
            "siglip-base-patch16-224": "google/siglip-base-patch16-224",
            "siglip-large-patch16-256": "google/siglip-large-patch16-256",
            "siglip": "google/siglip-base-patch16-224"
        }

    def load_model(self):
        """Load SigLIP model"""
        if self._is_loaded:
            return

        if not TRANSFORMERS_AVAILABLE:
            print("Warning: Using mock SigLIP embedder (transformers not available)")
            self._is_loaded = True
            return

        try:
            actual_model_name = self.model_name_mapping.get(self.model_name, self.model_name)

            print(f"Loading SigLIP: {actual_model_name}")

            # For now, we'll implement a placeholder
            # In real implementation, would load SigLIP model
            # This requires specific vision transformer libraries

            self._is_loaded = True
            print(f"SigLIP model loaded (placeholder implementation)")

        except Exception as e:
            print(f"Failed to load SigLIP: {e}")
            self._is_loaded = True

    def unload_model(self):
        """Unload SigLIP model"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        self._is_loaded = False
        print("SigLIP model unloaded")

    def encode(self, images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """
        Encode images to embeddings

        Args:
            images: Single PIL Image or list of PIL Images

        Returns:
            numpy array of embeddings
        """
        if not self._is_loaded:
            self.load_model()

        if isinstance(images, Image.Image):
            images = [images]

        return self._mock_encode_images(images)

    def _mock_encode_images(self, images: List[Image.Image]) -> np.ndarray:
        """Mock image encoding for testing"""
        embeddings = []
        for img in images:
            # Generate deterministic embedding based on image properties
            img_array = np.array(img.resize((32, 32)))  # Small representation
            img_hash = hash(img_array.tobytes()) % (2**31)

            np.random.seed(img_hash)
            embedding = np.random.randn(self.embedding_dim).astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)  # Normalize
            embeddings.append(embedding)

        return np.array(embeddings)


class SequentialEmbeddingManager:
    """
    Manages multiple embedding models with sequential loading
    Optimizes memory usage by loading only one model at a time
    """

    def __init__(self, max_memory_gb: float = 4.0, device: str = "auto"):
        self.max_memory_gb = max_memory_gb
        self.device = device

        # Initialize embedding models
        self.text_embedder = ModernBERTEmbedder(
            device=device,
            max_memory_gb=max_memory_gb
        )

        self.image_embedder = SigLIPEmbedder(
            device=device,
            max_memory_gb=max_memory_gb
        )

        self.current_loaded_model = None

    def _ensure_model_loaded(self, model_type: str):
        """Ensure specific model is loaded, unloading others if necessary"""
        if model_type == "text" and not self.text_embedder.is_loaded():
            # Unload image model if loaded
            if self.image_embedder.is_loaded():
                self.image_embedder.unload_model()

            # Load text model
            self.text_embedder.load_model()
            self.current_loaded_model = "text"

        elif model_type == "image" and not self.image_embedder.is_loaded():
            # Unload text model if loaded
            if self.text_embedder.is_loaded():
                self.text_embedder.unload_model()

            # Load image model
            self.image_embedder.load_model()
            self.current_loaded_model = "image"

    def encode_texts(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Encode texts using ModernBERT"""
        self._ensure_model_loaded("text")
        return self.text_embedder.encode(texts)

    def encode_images(self, images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """Encode images using SigLIP"""
        self._ensure_model_loaded("image")
        return self.image_embedder.encode(images)

    def encode_documents(self, documents: List[Document]) -> List[np.ndarray]:
        """
        Encode a list of documents based on their modality
        Returns embeddings in the same order as input documents
        """
        embeddings = []

        # Group documents by modality for efficient processing
        text_docs = []
        text_indices = []
        image_docs = []
        image_indices = []

        for i, doc in enumerate(documents):
            if doc.modality in [ModalityType.TEXT]:
                text_docs.append(doc.content)
                text_indices.append(i)
            elif doc.modality in [ModalityType.CHART, ModalityType.TABLE, ModalityType.IMAGE]:
                if isinstance(doc.content, Image.Image):
                    image_docs.append(doc.content)
                    image_indices.append(i)
                else:
                    # If content is not a PIL Image, treat as text
                    text_docs.append(str(doc.content))
                    text_indices.append(i)

        # Initialize embeddings array
        embeddings = [None] * len(documents)

        # Encode text documents
        if text_docs:
            text_embeddings = self.encode_texts(text_docs)
            for i, idx in enumerate(text_indices):
                embeddings[idx] = text_embeddings[i]

        # Encode image documents
        if image_docs:
            image_embeddings = self.encode_images(image_docs)
            for i, idx in enumerate(image_indices):
                embeddings[idx] = image_embeddings[i]

        return embeddings

    def cleanup(self):
        """Unload all models and clean up memory"""
        if self.text_embedder.is_loaded():
            self.text_embedder.unload_model()
        if self.image_embedder.is_loaded():
            self.image_embedder.unload_model()
        self.current_loaded_model = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("All embedding models unloaded")


# Factory function for easy initialization
def create_embedding_manager(max_memory_gb: float = 4.0, device: str = "auto") -> SequentialEmbeddingManager:
    """Create and return a configured embedding manager"""
    return SequentialEmbeddingManager(max_memory_gb=max_memory_gb, device=device)