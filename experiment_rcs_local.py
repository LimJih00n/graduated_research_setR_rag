#!/usr/bin/env python3
"""
RCS-RAG Local Experiment
- No GPU required (uses HotpotQA context directly)
- API-based answer generation
- Proper metrics: EM, F1, SP Recall
"""

import os
import sys
import json
import time
import string
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field, asdict
from collections import Counter
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

# Core imports
from src.data_structures import Document, IRI, ModalityType
from src.config import OptimizationConfig
from src.fl_greedy import FacilityLocationGreedy
from src.iri_extractor_2025 import IRI2025Extractor
from src.answer_generator_gpt import GPTAnswerGenerator

# Optional GPT-5 Nano IRI extractor
try:
    from src.iri_extractor_gpt5 import GPT5NanoIRIExtractor
    HAS_GPT_IRI = True
except ImportError:
    HAS_GPT_IRI = False
    logger.warning("GPT-5 Nano IRI Extractor not available")

# Optional RCS imports
try:
    from src.rcs_pipeline import RCSPipeline
    HAS_RCS = True
except ImportError:
    HAS_RCS = False
    logger.warning("RCS Pipeline not available")


@dataclass
class ExperimentResult:
    """Single experiment result"""
    method: str
    query_id: str
    question: str
    question_type: str

    # Gold standard
    gold_answer: str
    gold_sp_titles: List[str]

    # Generated
    generated_answer: str
    selected_titles: List[str]

    # Answer metrics
    em: float  # Exact Match
    f1: float  # F1 Score
    precision: float
    recall: float

    # Supporting Fact metrics
    sp_em: float  # SP Exact Match (all SF found)
    sp_recall: float
    sp_precision: float
    sp_f1: float

    # Efficiency
    num_docs_selected: int
    total_tokens: int
    time_seconds: float

    # Details
    details: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# HotpotQA Official Metrics (from official eval script)
# ============================================================

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """Compute F1, Precision, Recall between prediction and ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(prediction_tokens) if prediction_tokens else 0.0
    recall = 1.0 * num_same / len(ground_truth_tokens) if ground_truth_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall


def compute_em(prediction: str, ground_truth: str) -> float:
    """Compute Exact Match."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_sp_metrics(selected_titles: List[str], gold_sp_titles: List[str]) -> Tuple[float, float, float, float]:
    """
    Compute Supporting Fact metrics at document level.

    Returns:
        (sp_em, sp_recall, sp_precision, sp_f1)
    """
    selected_set = set(selected_titles)
    gold_set = set(gold_sp_titles)

    if not gold_set:
        return 1.0, 1.0, 1.0, 1.0

    # How many gold SFs are found
    found = selected_set & gold_set

    sp_recall = len(found) / len(gold_set)
    sp_precision = len(found) / len(selected_set) if selected_set else 0.0
    sp_f1 = (2 * sp_precision * sp_recall) / (sp_precision + sp_recall) if (sp_precision + sp_recall) > 0 else 0.0
    sp_em = float(gold_set <= selected_set)  # All gold SFs must be in selected

    return sp_em, sp_recall, sp_precision, sp_f1


# ============================================================
# Data Loading
# ============================================================

class HotpotQALoader:
    """Load HotpotQA data"""

    def __init__(self, data_path: str = "datasets/hotpotqa/dev_distractor.json"):
        self.data_path = Path(data_path)

    def load(self, num_samples: int = 10) -> List[Dict]:
        """Load N samples"""
        logger.info(f"Loading {num_samples} samples from {self.data_path}")

        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return data[:num_samples]

    def get_documents(self, item: Dict) -> List[Document]:
        """Convert HotpotQA context to Document objects"""
        documents = []

        for idx, (title, sentences) in enumerate(item['context']):
            text = ' '.join(sentences)

            doc = Document(
                doc_id=f"doc_{idx}",
                content=text,
                modality=ModalityType.TEXT,
                metadata={
                    'title': title,
                    'sentences': sentences,
                    'sentence_count': len(sentences),
                    'idx': idx
                }
            )
            # Initial relevance score (will be updated by retrieval simulation)
            doc.relevance_score = 0.5
            documents.append(doc)

        return documents

    def get_gold_sp(self, item: Dict) -> Tuple[List[str], Dict[str, List[int]]]:
        """
        Get gold supporting facts.

        Returns:
            (list of titles, dict of {title: [sentence_indices]})
        """
        sp_dict = {}
        for title, sent_idx in item['supporting_facts']:
            if title not in sp_dict:
                sp_dict[title] = []
            sp_dict[title].append(sent_idx)

        return list(sp_dict.keys()), sp_dict


# ============================================================
# Retrieval Simulation (BM25-like scoring)
# ============================================================

def simple_tokenize(text: str) -> List[str]:
    """Simple tokenization"""
    text = text.lower()
    for p in string.punctuation:
        text = text.replace(p, ' ')
    return [t for t in text.split() if t and len(t) > 1]


def compute_bm25_score(query_tokens: List[str], doc_tokens: List[str],
                       avg_doc_len: float = 100, k1: float = 1.5, b: float = 0.75) -> float:
    """Simple BM25 scoring"""
    doc_len = len(doc_tokens)
    score = 0.0

    doc_tf = Counter(doc_tokens)

    for token in query_tokens:
        if token in doc_tf:
            tf = doc_tf[token]
            # Simplified BM25
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            score += numerator / denominator

    return score


def simulate_retrieval(query: str, documents: List[Document]) -> List[Document]:
    """
    Simulate retrieval by computing BM25-like scores.
    This gives realistic relevance scores instead of arbitrary position-based scores.
    """
    query_tokens = simple_tokenize(query)

    # Compute scores
    avg_doc_len = sum(len(simple_tokenize(d.content)) for d in documents) / len(documents)

    for doc in documents:
        doc_tokens = simple_tokenize(doc.content)
        title_tokens = simple_tokenize(doc.metadata.get('title', ''))

        # BM25 on content
        content_score = compute_bm25_score(query_tokens, doc_tokens, avg_doc_len)

        # Title match bonus (important for HotpotQA)
        title_score = compute_bm25_score(query_tokens, title_tokens, avg_doc_len=10) * 2.0

        doc.relevance_score = content_score + title_score

    # Normalize scores to [0, 1]
    max_score = max(d.relevance_score for d in documents)
    if max_score > 0:
        for doc in documents:
            doc.relevance_score = doc.relevance_score / max_score

    return documents


# ============================================================
# Selection Methods
# ============================================================

def run_top_k(documents: List[Document], k: int) -> List[Document]:
    """Top-k by relevance score"""
    sorted_docs = sorted(documents, key=lambda d: d.relevance_score or 0, reverse=True)
    return sorted_docs[:k]


def run_fl_greedy(documents: List[Document], iri: IRI, k: int, config: OptimizationConfig, query: str = None) -> List[Document]:
    """FL Greedy (SetR)"""
    fl = FacilityLocationGreedy(config)
    selected_set, stats = fl.solve(documents=documents, iri=iri, k=k, query=query)
    return list(selected_set)


def run_rcs_pipeline(documents: List[Document], iri: IRI, query: str,
                     k: int, config: OptimizationConfig) -> List[Document]:
    """RCS-RAG Pipeline"""
    if not HAS_RCS:
        logger.warning("RCS not available, falling back to FL Greedy")
        return run_fl_greedy(documents, iri, k, config)

    try:
        pipeline = RCSPipeline(
            config=config,
            compression_mode='extractive',
            compression_ratio=0.5,
            enable_stage1=True,
            enable_stage2=True,
            enable_stage3=True
        )

        result = pipeline.run(
            candidates=documents,
            iri=iri,
            query=query,
            k=k
        )

        return result.selected_documents
    except Exception as e:
        logger.error(f"RCS failed: {e}, falling back to FL Greedy")
        return run_fl_greedy(documents, iri, k, config)


# ============================================================
# Main Experiment
# ============================================================

def run_experiment(
    num_samples: int = 10,
    k: int = 5,
    methods: List[str] = None,
    use_answer_generation: bool = True,
    api_model: str = "gpt-4o-mini",
    use_encoder: bool = False,
    use_gpt_iri: bool = False
) -> List[ExperimentResult]:
    """
    Run comparison experiment.

    Args:
        num_samples: Number of HotpotQA samples
        k: Number of documents to select
        methods: Methods to test ['top_k', 'fl_greedy', 'rcs']
        use_answer_generation: Whether to generate answers via API
        api_model: Model for answer generation
        use_encoder: Whether to use sentence-transformers encoder for FL Greedy
        use_gpt_iri: Whether to use GPT-5 Nano for IRI extraction (improves quality)
    """
    if methods is None:
        methods = ['top_k', 'fl_greedy']

    # Initialize
    loader = HotpotQALoader()
    config = OptimizationConfig()

    # Optional: Add encoder for better FL Greedy performance
    if use_encoder:
        try:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer('all-MiniLM-L6-v2')
            config.encoder = encoder
            logger.info("Encoder loaded: all-MiniLM-L6-v2")
        except Exception as e:
            logger.warning(f"Failed to load encoder: {e}")
            logger.warning("Continuing without encoder (fallback to keyword matching)")
    else:
        logger.info("Running without encoder (using keyword matching fallback)")

    # IRI Extraction setup
    iri_extractor = None
    if use_gpt_iri and HAS_GPT_IRI:
        try:
            iri_extractor = GPT5NanoIRIExtractor(model="gpt-5-nano")
            logger.info("Using GPT-5 Nano IRI Extractor (gpt-5-nano)")
        except Exception as e:
            logger.warning(f"Failed to initialize GPT IRI: {e}")
            logger.warning("Falling back to simple IRI extraction")
    else:
        logger.info("Using simple IRI extraction (no model loading)")

    # Answer Generator
    answer_generator = None
    if use_answer_generation:
        try:
            answer_generator = GPTAnswerGenerator(model=api_model)
            logger.info(f"Answer generator initialized: {api_model}")
        except Exception as e:
            logger.warning(f"Answer generator failed: {e}")
            logger.warning("Continuing without answer generation")

    # Load data
    samples = loader.load(num_samples)

    results = []

    logger.info("=" * 70)
    logger.info(f"EXPERIMENT: RCS-RAG vs Baseline")
    logger.info(f"  Samples: {num_samples}, k={k}")
    logger.info(f"  Methods: {methods}")
    logger.info(f"  Answer Generation: {use_answer_generation}")
    logger.info("=" * 70)

    for idx, item in enumerate(samples):
        question = item['question']
        gold_answer = item['answer']
        q_type = item.get('type', 'unknown')
        q_id = item['_id']

        logger.info(f"\n[{idx+1}/{num_samples}] Q: {question[:60]}...")
        logger.info(f"  Answer: {gold_answer}, Type: {q_type}")

        # Get documents and gold SPs
        documents = loader.get_documents(item)
        gold_sp_titles, gold_sp_dict = loader.get_gold_sp(item)

        logger.info(f"  Documents: {len(documents)}, Gold SF: {gold_sp_titles}")

        # Simulate retrieval (compute relevance scores)
        documents = simulate_retrieval(question, documents)

        # Add embeddings if encoder available
        encoder = getattr(config, 'encoder', None)
        if encoder is not None:
            for doc in documents:
                try:
                    doc.embedding = encoder.encode(doc.content, normalize_embeddings=True, show_progress_bar=False)
                except Exception as e:
                    logger.warning(f"Failed to encode doc {doc.doc_id}: {e}")

        # Extract IRI
        if iri_extractor:
            try:
                # GPT5NanoIRIExtractor uses extract() method
                iri = iri_extractor.extract(question)
                logger.debug(f"  GPT IRI: {iri.entities[:3]}... type={iri.constraints.get('query_type', 'unknown')}")
            except Exception as e:
                logger.warning(f"IRI extraction failed: {e}")
                iri = _simple_iri(question, item)
        else:
            iri = _simple_iri(question, item)

        # Test each method
        for method in methods:
            start_time = time.time()

            if method == 'top_k':
                selected = run_top_k(documents, k)
            elif method == 'fl_greedy':
                selected = run_fl_greedy(documents, iri, k, config, query=question)
            elif method == 'rcs':
                selected = run_rcs_pipeline(documents, iri, question, k, config)
            else:
                logger.warning(f"Unknown method: {method}")
                continue

            selection_time = time.time() - start_time

            # Get selected titles
            selected_titles = [d.metadata.get('title', '') for d in selected]

            # Compute SP metrics
            sp_em, sp_recall, sp_precision, sp_f1 = compute_sp_metrics(selected_titles, gold_sp_titles)

            # Generate answer
            generated_answer = ""
            if answer_generator and selected:
                try:
                    answer_result = answer_generator.generate_answer(
                        question=question,
                        documents=selected,
                        question_type=q_type
                    )
                    generated_answer = answer_result.answer
                except Exception as e:
                    logger.warning(f"Answer generation failed: {e}")
                    generated_answer = _fallback_answer(question, selected)
            else:
                generated_answer = _fallback_answer(question, selected)

            # Compute answer metrics
            em = compute_em(generated_answer, gold_answer)
            f1, precision, recall = compute_f1(generated_answer, gold_answer)

            # Token count
            total_tokens = sum(len(d.content) // 4 for d in selected)

            elapsed = time.time() - start_time

            result = ExperimentResult(
                method=method,
                query_id=q_id,
                question=question,
                question_type=q_type,
                gold_answer=gold_answer,
                gold_sp_titles=gold_sp_titles,
                generated_answer=generated_answer,
                selected_titles=selected_titles,
                em=em,
                f1=f1,
                precision=precision,
                recall=recall,
                sp_em=sp_em,
                sp_recall=sp_recall,
                sp_precision=sp_precision,
                sp_f1=sp_f1,
                num_docs_selected=len(selected),
                total_tokens=total_tokens,
                time_seconds=elapsed
            )
            results.append(result)

            logger.info(f"  [{method}] EM={em:.0%} F1={f1:.2%} SP_Recall={sp_recall:.0%} "
                       f"Tokens={total_tokens}")

    return results


def _simple_iri(question: str, item: Dict) -> IRI:
    """Simple IRI extraction without LLM"""
    words = question.split()
    stopwords = {'what', 'who', 'which', 'where', 'when', 'how', 'is', 'are',
                'was', 'were', 'the', 'a', 'an', 'of', 'and', 'or', 'in', 'to',
                'for', 'on', 'with', 'at', 'by', 'from', 'same', 'both', 'did'}

    entities = [w for w in words if w.lower() not in stopwords and len(w) > 2][:5]

    q_type = item.get('type', 'bridge')

    return IRI(
        entities=entities,
        attributes=['fact'],
        operations=['compare'] if q_type == 'comparison' else ['extract'],
        required_modalities=['text'],
        constraints={'query_type': q_type}
    )


def _fallback_answer(question: str, documents: List[Document]) -> str:
    """Fallback answer extraction without API"""
    if not documents:
        return ""

    # Simple extraction: find sentence with most query word overlap
    question_words = set(simple_tokenize(question))

    best_sent = ""
    best_score = 0

    for doc in documents:
        sentences = doc.content.split('.')
        for sent in sentences:
            sent_words = set(simple_tokenize(sent))
            score = len(question_words & sent_words)
            if score > best_score:
                best_score = score
                best_sent = sent.strip()

    return best_sent[:200] if best_sent else documents[0].content[:100]


# ============================================================
# Analysis
# ============================================================

def analyze_results(results: List[ExperimentResult]) -> Dict[str, Dict[str, float]]:
    """Analyze results by method"""
    from collections import defaultdict
    import numpy as np

    method_results = defaultdict(list)
    for r in results:
        method_results[r.method].append(r)

    summary = {}

    for method, res_list in method_results.items():
        summary[method] = {
            'avg_em': np.mean([r.em for r in res_list]),
            'avg_f1': np.mean([r.f1 for r in res_list]),
            'avg_sp_recall': np.mean([r.sp_recall for r in res_list]),
            'avg_sp_f1': np.mean([r.sp_f1 for r in res_list]),
            'avg_tokens': np.mean([r.total_tokens for r in res_list]),
            'avg_time': np.mean([r.time_seconds for r in res_list]),
            'num_samples': len(res_list)
        }

    return summary


def print_summary(summary: Dict[str, Dict[str, float]]):
    """Print formatted summary"""

    print("\n" + "=" * 80)
    print("EXPERIMENT RESULTS")
    print("=" * 80)

    # Header
    print(f"\n{'Method':<12} {'EM':<8} {'F1':<8} {'SP_Recall':<10} {'SP_F1':<8} {'Tokens':<8} {'Time':<8}")
    print("-" * 70)

    for method, stats in summary.items():
        print(f"{method:<12} "
              f"{stats['avg_em']:.1%}    "
              f"{stats['avg_f1']:.1%}    "
              f"{stats['avg_sp_recall']:.1%}      "
              f"{stats['avg_sp_f1']:.1%}    "
              f"{stats['avg_tokens']:.0f}     "
              f"{stats['avg_time']:.3f}s")

    # Comparison
    print("\n" + "-" * 70)
    if 'top_k' in summary:
        baseline = summary['top_k']
        print("vs Top-k baseline:")
        for method in summary:
            if method != 'top_k':
                em_diff = summary[method]['avg_em'] - baseline['avg_em']
                f1_diff = summary[method]['avg_f1'] - baseline['avg_f1']
                sp_diff = summary[method]['avg_sp_recall'] - baseline['avg_sp_recall']
                token_pct = (summary[method]['avg_tokens'] - baseline['avg_tokens']) / baseline['avg_tokens'] * 100

                print(f"  {method}: EM {em_diff:+.1%}, F1 {f1_diff:+.1%}, "
                      f"SP_Recall {sp_diff:+.1%}, Tokens {token_pct:+.1f}%")


def main():
    parser = argparse.ArgumentParser(description='RCS-RAG Local Experiment')
    parser.add_argument('--samples', type=int, default=10, help='Number of samples')
    parser.add_argument('--k', type=int, default=5, help='Documents to select')
    parser.add_argument('--methods', nargs='+', default=['top_k', 'fl_greedy'],
                       help='Methods: top_k, fl_greedy, rcs')
    parser.add_argument('--no-answer', action='store_true', help='Skip answer generation')
    parser.add_argument('--model', type=str, default='gpt-4o-mini', help='API model')
    parser.add_argument('--use-encoder', action='store_true', help='Use sentence-transformers encoder')
    parser.add_argument('--use-gpt-iri', action='store_true', help='Use GPT-5 Nano for IRI extraction (better quality)')
    parser.add_argument('--output', type=str, default='results/rcs_local_results.json')

    args = parser.parse_args()

    # Run experiment
    results = run_experiment(
        num_samples=args.samples,
        k=args.k,
        methods=args.methods,
        use_answer_generation=not args.no_answer,
        api_model=args.model,
        use_encoder=args.use_encoder,
        use_gpt_iri=args.use_gpt_iri
    )

    # Analyze
    summary = analyze_results(results)
    print_summary(summary)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        'config': {
            'num_samples': args.samples,
            'k': args.k,
            'methods': args.methods,
            'model': args.model
        },
        'summary': summary,
        'results': [asdict(r) for r in results]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
