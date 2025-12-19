"""
Automatic Model Selection based on System Capabilities
Optimized for Quadro T1000 4GB GPU or CPU fallback
"""

import torch
import logging
from typing import Dict, Any, Optional
import warnings
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model configuration with resource requirements"""
    name: str
    size_mb: int
    vram_required_mb: int
    cpu_friendly: bool
    quality_score: float  # 0-1


class ModelSelector:
    """
    Automatically select best models based on system capabilities
    Optimized for Quadro T1000 (4GB VRAM)
    """

    def __init__(self):
        self.device = self._detect_device()
        self.vram_available = self._get_vram()
        self.cpu_cores = self._get_cpu_cores()

        logger.info(f"System: Device={self.device}, VRAM={self.vram_available}MB, CPU={self.cpu_cores} cores")

    def _detect_device(self) -> str:
        """Detect best available device"""
        if torch.cuda.is_available():
            return "cuda"
        else:
            logger.warning("CUDA not available, using CPU")
            return "cpu"

    def _get_vram(self) -> int:
        """Get available VRAM in MB"""
        if self.device == "cuda":
            # Quadro T1000 has 4096MB
            return 4096
        return 0

    def _get_cpu_cores(self) -> int:
        """Get number of CPU cores"""
        import os
        return os.cpu_count() or 4

    def select_iri_model(self) -> Dict[str, Any]:
        """
        Select IRI extraction model
        For Quadro T1000: Need small model due to 4GB limit
        """
        models = {
            "phi-2": ModelConfig(
                name="microsoft/phi-2",
                size_mb=2700,
                vram_required_mb=3500,  # Too large for T1000 with overhead
                cpu_friendly=False,
                quality_score=0.9
            ),
            "flan-t5-small": ModelConfig(
                name="google/flan-t5-small",
                size_mb=308,
                vram_required_mb=800,  # Fits in T1000
                cpu_friendly=True,
                quality_score=0.7
            ),
            "distilbert": ModelConfig(
                name="distilbert-base-uncased",
                size_mb=265,
                vram_required_mb=600,  # Fits in T1000
                cpu_friendly=True,
                quality_score=0.6
            ),
            "rule-based": ModelConfig(
                name="rule-based",
                size_mb=0,
                vram_required_mb=0,
                cpu_friendly=True,
                quality_score=0.4
            )
        }

        # Select based on device and VRAM
        if self.device == "cuda" and self.vram_available >= 800:
            # Use Flan-T5-small for T1000
            selected = "flan-t5-small"
            logger.info("Selected Flan-T5-small for IRI (fits in 4GB)")
        elif self.cpu_cores >= 8:
            # Use DistilBERT on CPU
            selected = "distilbert"
            logger.info("Selected DistilBERT for CPU inference")
        else:
            # Fallback to rule-based
            selected = "rule-based"
            logger.warning("Using rule-based IRI extraction (no model)")

        return {
            "model": models[selected],
            "device": "cuda" if self.device == "cuda" and models[selected].vram_required_mb <= self.vram_available else "cpu",
            "quantization": None  # T1000 doesn't benefit much from quantization
        }

    def select_embedding_model(self) -> Dict[str, Any]:
        """
        Select embedding model for FL
        All-MiniLM works well on both GPU and CPU
        """
        models = {
            "all-MiniLM-L6-v2": ModelConfig(
                name="sentence-transformers/all-MiniLM-L6-v2",
                size_mb=90,
                vram_required_mb=200,  # Very light
                cpu_friendly=True,
                quality_score=0.8
            ),
            "all-mpnet-base-v2": ModelConfig(
                name="sentence-transformers/all-mpnet-base-v2",
                size_mb=420,
                vram_required_mb=800,
                cpu_friendly=True,
                quality_score=0.9
            ),
            "distiluse-base": ModelConfig(
                name="sentence-transformers/distiluse-base-multilingual-cased-v1",
                size_mb=500,
                vram_required_mb=1000,
                cpu_friendly=False,
                quality_score=0.85
            )
        }

        # For embeddings, MiniLM is perfect for T1000
        if self.device == "cuda":
            # Use mpnet for better quality on GPU
            selected = "all-mpnet-base-v2"
            logger.info("Selected all-mpnet for GPU embeddings")
        else:
            # MiniLM for CPU
            selected = "all-MiniLM-L6-v2"
            logger.info("Selected MiniLM for CPU embeddings")

        return {
            "model": models[selected],
            "device": self.device,
            "batch_size": 32 if self.device == "cuda" else 8
        }

    def select_clip_model(self) -> Dict[str, Any]:
        """
        Select CLIP model for multimodal
        Need to be careful with T1000's 4GB limit
        """
        models = {
            "clip-vit-base-patch32": ModelConfig(
                name="openai/clip-vit-base-patch32",
                size_mb=340,
                vram_required_mb=1200,
                cpu_friendly=False,
                quality_score=0.8
            ),
            "clip-vit-base-patch16": ModelConfig(
                name="openai/clip-vit-base-patch16",
                size_mb=340,
                vram_required_mb=1800,
                cpu_friendly=False,
                quality_score=0.85
            ),
            "no-clip": ModelConfig(
                name="no-clip",
                size_mb=0,
                vram_required_mb=0,
                cpu_friendly=True,
                quality_score=0.0
            )
        }

        # CLIP needs GPU for reasonable performance
        if self.device == "cuda" and self.vram_available >= 1200:
            selected = "clip-vit-base-patch32"
            logger.info("Selected CLIP-base-patch32 for T1000")
        else:
            selected = "no-clip"
            logger.warning("Disabling CLIP (needs GPU)")

        return {
            "model": models[selected],
            "device": "cuda" if selected != "no-clip" else "cpu",
            "enabled": selected != "no-clip"
        }

    def get_optimal_configuration(self) -> Dict[str, Any]:
        """
        Get complete optimal configuration for the system
        """
        return {
            "iri": self.select_iri_model(),
            "embeddings": self.select_embedding_model(),
            "clip": self.select_clip_model(),
            "system": {
                "device": self.device,
                "vram_mb": self.vram_available,
                "cpu_cores": self.cpu_cores,
                "recommendations": self._get_recommendations()
            }
        }

    def _get_recommendations(self) -> list:
        """System-specific recommendations"""
        recs = []

        if self.device == "cpu":
            recs.append("Install CUDA PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

        if self.device == "cuda" and self.vram_available <= 4096:
            recs.append("With 4GB VRAM, use smaller models or CPU for some components")
            recs.append("Enable gradient checkpointing if training")
            recs.append("Use mixed precision (fp16) when possible")

        if self.cpu_cores >= 8:
            recs.append("CPU is strong enough for embedding models")

        return recs


def setup_models_for_system() -> Dict[str, Any]:
    """
    Automatically setup best models for current system
    """
    selector = ModelSelector()
    config = selector.get_optimal_configuration()

    print("\n" + "="*60)
    print("OPTIMAL MODEL CONFIGURATION FOR YOUR SYSTEM")
    print("="*60)

    print(f"\nSystem Detection:")
    print(f"  Device: {config['system']['device']}")
    print(f"  VRAM: {config['system']['vram_mb']}MB")
    print(f"  CPU Cores: {config['system']['cpu_cores']}")

    print(f"\nSelected Models:")
    print(f"  IRI: {config['iri']['model'].name}")
    print(f"    - Device: {config['iri']['device']}")
    print(f"    - Quality: {config['iri']['model'].quality_score:.1f}/1.0")

    print(f"  Embeddings: {config['embeddings']['model'].name}")
    print(f"    - Device: {config['embeddings']['device']}")
    print(f"    - Batch size: {config['embeddings']['batch_size']}")

    print(f"  CLIP: {config['clip']['model'].name}")
    print(f"    - Enabled: {config['clip']['enabled']}")

    if config['system']['recommendations']:
        print(f"\nRecommendations:")
        for rec in config['system']['recommendations']:
            print(f"  • {rec}")

    return config


# Memory-efficient model loading for T1000
class EfficientModelLoader:
    """
    Load models efficiently for 4GB VRAM constraint
    """

    @staticmethod
    def load_with_memory_limit(model_name: str, device: str = "cuda", max_memory_mb: int = 3500):
        """
        Load model with memory constraints
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and torch.cuda.is_available():
            # Clear cache first
            torch.cuda.empty_cache()

            # Set memory fraction to avoid OOM
            torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of VRAM

            try:
                # Try loading with fp16 for memory efficiency
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    max_memory={0: f"{max_memory_mb}MB"}
                )
                logger.info(f"Loaded {model_name} in fp16 on GPU")
                return model
            except Exception as e:
                logger.warning(f"GPU loading failed: {e}, falling back to CPU")
                device = "cpu"

        # CPU fallback
        model = AutoModelForCausalLM.from_pretrained(model_name)
        return model.to(device)


if __name__ == "__main__":
    # Test model selection
    config = setup_models_for_system()

    print("\n" + "="*60)
    print("TESTING MODEL LOADING")
    print("="*60)

    # Test embedding model
    print("\nTesting embedding model...")
    from sentence_transformers import SentenceTransformer

    emb_config = config['embeddings']
    try:
        encoder = SentenceTransformer(emb_config['model'].name)
        encoder.to(emb_config['device'])
        test = encoder.encode(["test sentence"], show_progress_bar=False)
        print(f"✅ Embedding model loaded successfully on {emb_config['device']}")
        print(f"   Output shape: {test.shape}")
    except Exception as e:
        print(f"❌ Failed to load embedding model: {e}")