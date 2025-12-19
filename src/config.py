from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class IRIConfig:
    """Configuration for IRI Extractor"""
    model_name: str = "Qwen/Qwen3-1.7B"  # Latest Qwen3 with thinking mode for better reasoning (~1.4GB)
    max_length: int = 512
    temperature: float = 0.1
    device: str = "cuda"
    use_4bit: bool = True  # Enable 4-bit for Qwen (1.5GB only!)
    use_llm: bool = True  # Enable LLM extraction


@dataclass
class RetrieverConfig:
    """Configuration for Multi-modal Retriever"""
    text_encoder: str = "nomic-ai/modernbert-embed-base"  # 2025 latest: 8192 tokens, Matryoshka
    image_encoder: str = "google/siglip-base-patch16-224"  # 2024 SOTA: Sigmoid loss, 2x efficiency
    use_bm25: bool = True
    use_dense: bool = True
    use_clip: bool = True
    initial_retrieve_k: int = 100
    vector_db: str = "chromadb"
    embedding_dim: int = 768


@dataclass
class OptimizationConfig:
    """Configuration for Set Optimization"""
    objective_weights: Dict[str, float] = field(default_factory=lambda: {
        'coverage': 0.3,
        'redundancy': 0.2,
        'history': 0.2,
        'modality': 0.2,
        'cost': 0.1
    })
    final_select_k: int = 5
    optimization_method: str = "greedy"  # greedy, two_opt, dpp
    max_iterations: int = 100
    early_stopping: bool = True
    enable_2opt: bool = False  # Disabled for better efficiency (results-20251028 setting)
    max_2opt_iterations: int = 10  # Maximum 2-opt swap iterations


@dataclass
class DataConfig:
    """Configuration for Data Processing"""
    dataset_names: List[str] = field(default_factory=lambda: [
        "qrecc", "orconvqa", "docvqa", "chartqa", "mmcoqa"
    ])
    data_dir: str = "./data"
    cache_dir: str = "./cache"
    max_sequence_length: int = 512
    max_history_turns: int = 10


@dataclass
class TrainingConfig:
    """Configuration for Training"""
    batch_size: int = 16
    learning_rate: float = 1e-4
    num_epochs: int = 10
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 4
    fp16: bool = True
    seed: int = 42


@dataclass
class EvaluationConfig:
    """Configuration for Evaluation"""
    metrics: List[str] = field(default_factory=lambda: [
        "exact_match", "f1", "anls", "token_usage",
        "latency", "redundancy_rate", "modality_coverage"
    ])
    save_predictions: bool = True
    output_dir: str = "./outputs"


@dataclass
class ExperimentConfig:
    """Main experiment configuration"""
    experiment_name: str = "setselection_rag"
    iri: IRIConfig = field(default_factory=IRIConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    debug: bool = False
    verbose: bool = True
    use_wandb: bool = False
    wandb_project: str = "setselection-rag"

    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "experiment_name": self.experiment_name,
            "iri": self.iri.__dict__,
            "retriever": self.retriever.__dict__,
            "optimization": self.optimization.__dict__,
            "data": self.data.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "debug": self.debug,
            "verbose": self.verbose,
        }