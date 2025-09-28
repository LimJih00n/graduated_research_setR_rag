"""
Evaluation Harness for Set Selection Experiments
Provides unified evaluation metrics and comparison tools
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, asdict
import pandas as pd
from loguru import logger


@dataclass
class EvaluationResult:
    """Container for evaluation results"""
    query_id: str
    dataset: str
    method: str
    metrics: Dict[str, float]
    metadata: Dict[str, Any]
    timestamp: float


class EvaluationHarness:
    """
    Unified evaluation framework for set selection experiments
    Supports multiple metrics and comparison methods
    """

    def __init__(self, output_dir: str = "results"):
        """
        Initialize evaluation harness

        Args:
            output_dir: Directory for saving results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Store all results
        self.results = []

        # Metric functions
        self.metric_functions = {
            'em': self.calculate_exact_match,
            'f1': self.calculate_f1,
            'answer_coverage': self.calculate_answer_coverage,
            'retrieval_accuracy': self.calculate_retrieval_accuracy,
            'efficiency': self.calculate_efficiency_metrics,
            'diversity': self.calculate_diversity,
            'redundancy': self.calculate_redundancy
        }

        logger.info(f"Evaluation Harness initialized with output at {self.output_dir}")

    def evaluate(
        self,
        selected_docs: List[Dict[str, Any]],
        query: str,
        gold_answer: Optional[str] = None,
        generated_answer: Optional[str] = None,  # Add generated answer
        all_candidates: Optional[List[Dict[str, Any]]] = None,
        method: str = "unknown",
        dataset: str = "unknown",
        query_id: str = "unknown",
        metadata: Optional[Dict[str, Any]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single query result

        Args:
            selected_docs: Documents selected by the method
            query: Query text
            gold_answer: Gold standard answer (if available)
            all_candidates: All candidate documents (for coverage metrics)
            method: Selection method name
            dataset: Dataset name
            query_id: Query identifier
            metadata: Additional metadata

        Returns:
            EvaluationResult object
        """

        metrics = {}

        # 1. Answer-based metrics (if gold answer available)
        if gold_answer:
            if generated_answer:
                # Use generated answer for evaluation if available
                metrics['answer_coverage'] = self.calculate_answer_coverage_from_generated(
                    generated_answer, gold_answer
                )
                metrics['answer_f1'] = self.calculate_f1_from_generated(
                    generated_answer, gold_answer
                )
                metrics['answer_em'] = self.calculate_exact_match_from_generated(
                    generated_answer, gold_answer
                )
            else:
                # Fallback to document-based evaluation
                metrics['answer_coverage'] = self.calculate_answer_coverage(
                    selected_docs, gold_answer
                )
                metrics['answer_f1'] = self.calculate_f1(
                    selected_docs, gold_answer
                )
                metrics['answer_em'] = self.calculate_exact_match(
                    selected_docs, gold_answer
                )

        # 2. Retrieval metrics
        metrics['num_selected'] = len(selected_docs)

        if all_candidates:
            metrics['selection_ratio'] = len(selected_docs) / len(all_candidates)

        # 3. Efficiency metrics
        efficiency = self.calculate_efficiency_metrics(selected_docs)
        metrics.update(efficiency)

        # 4. Diversity metrics
        metrics['diversity'] = self.calculate_diversity(selected_docs)
        metrics['redundancy'] = self.calculate_redundancy(selected_docs)

        # 5. Relevance metrics (if scores available)
        if selected_docs and 'score' in selected_docs[0]:
            scores = [doc['score'] for doc in selected_docs]
            metrics['avg_score'] = np.mean(scores)
            metrics['min_score'] = np.min(scores)
            metrics['max_score'] = np.max(scores)

        # Create result object
        result = EvaluationResult(
            query_id=query_id,
            dataset=dataset,
            method=method,
            metrics=metrics,
            metadata=metadata or {},
            timestamp=time.time()
        )

        self.results.append(result)
        return result

    def calculate_answer_coverage(
        self,
        documents: List[Dict[str, Any]],
        gold_answer: str
    ) -> float:
        """Calculate how well documents cover the gold answer"""

        if not documents or not gold_answer:
            return 0.0

        gold_words = set(gold_answer.lower().split())
        if not gold_words:
            return 0.0

        # Combine all document texts
        all_text = ' '.join([doc.get('text', '') for doc in documents]).lower()

        # Count covered words
        covered = sum(1 for word in gold_words if word in all_text)

        return covered / len(gold_words)

    def calculate_f1(
        self,
        documents: List[Dict[str, Any]],
        gold_answer: str
    ) -> float:
        """Calculate F1 score (approximate)"""

        if not documents or not gold_answer:
            return 0.0

        # This is a simplified F1 calculation
        # In practice, you'd use the actual generated answer
        coverage = self.calculate_answer_coverage(documents, gold_answer)

        # Estimate precision based on document relevance
        avg_score = np.mean([doc.get('score', 0.5) for doc in documents])

        # Harmonic mean of coverage (recall) and avg_score (precision)
        if coverage + avg_score == 0:
            return 0.0

        f1 = 2 * (coverage * avg_score) / (coverage + avg_score)
        return f1

    def calculate_exact_match(
        self,
        documents: List[Dict[str, Any]],
        gold_answer: str
    ) -> float:
        """Calculate exact match score"""

        if not documents or not gold_answer:
            return 0.0

        # Check if exact answer appears in any document
        gold_lower = gold_answer.lower().strip()

        for doc in documents:
            if gold_lower in doc.get('text', '').lower():
                return 1.0

        return 0.0

    def calculate_retrieval_accuracy(
        self,
        selected_docs: List[Dict[str, Any]],
        relevant_doc_ids: List[str]
    ) -> float:
        """Calculate retrieval accuracy"""

        if not relevant_doc_ids:
            return 0.0

        selected_ids = {doc.get('doc_id', doc.get('id', '')) for doc in selected_docs}
        relevant_set = set(relevant_doc_ids)

        if not relevant_set:
            return 0.0

        # Intersection over relevant
        return len(selected_ids & relevant_set) / len(relevant_set)

    def calculate_efficiency_metrics(
        self,
        documents: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Calculate efficiency-related metrics"""

        if not documents:
            return {
                'total_tokens': 0,
                'avg_doc_length': 0,
                'total_chars': 0
            }

        texts = [doc.get('text', '') for doc in documents]

        # Token count (approximate)
        total_tokens = sum(len(text.split()) for text in texts)

        # Character count
        total_chars = sum(len(text) for text in texts)

        # Average document length
        avg_length = np.mean([len(text) for text in texts])

        return {
            'total_tokens': total_tokens,
            'avg_doc_length': avg_length,
            'total_chars': total_chars
        }

    def calculate_diversity(
        self,
        documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate diversity score (1 - average pairwise similarity)"""

        if len(documents) <= 1:
            return 1.0

        # Simple Jaccard-based diversity
        texts = [set(doc.get('text', '').lower().split()[:50])
                 for doc in documents]

        similarities = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if texts[i] and texts[j]:
                    jaccard = len(texts[i] & texts[j]) / len(texts[i] | texts[j])
                    similarities.append(jaccard)

        if not similarities:
            return 1.0

        avg_similarity = np.mean(similarities)
        diversity = 1.0 - avg_similarity

        return diversity

    def calculate_redundancy(
        self,
        documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate redundancy score"""

        if len(documents) <= 1:
            return 0.0

        # Count duplicate or near-duplicate content
        texts = [doc.get('text', '')[:100] for doc in documents]  # First 100 chars

        unique_texts = set(texts)
        redundancy = 1.0 - (len(unique_texts) / len(texts))

        return redundancy

    def calculate_answer_coverage_from_generated(
        self,
        generated_answer: str,
        gold_answer: str
    ) -> float:
        """Calculate coverage using generated answer"""
        if not generated_answer or not gold_answer:
            return 0.0

        # Normalize answers
        gen_normalized = generated_answer.lower().strip()
        gold_normalized = gold_answer.lower().strip()

        # For yes/no questions
        if gold_normalized in ['yes', 'no']:
            if gen_normalized == gold_normalized:
                return 1.0
            # Check if answer contains yes/no
            if gold_normalized in gen_normalized.split()[:10]:  # Check first 10 words
                return 1.0
            return 0.0

        # For other answers, check word overlap
        gold_words = set(gold_normalized.split())
        gen_words = set(gen_normalized.split())

        if not gold_words:
            return 0.0

        overlap = gold_words & gen_words
        return len(overlap) / len(gold_words)

    def calculate_f1_from_generated(
        self,
        generated_answer: str,
        gold_answer: str
    ) -> float:
        """Calculate F1 score using generated answer"""
        if not generated_answer or not gold_answer:
            return 0.0

        # Normalize answers
        gen_normalized = generated_answer.lower().strip()
        gold_normalized = gold_answer.lower().strip()

        # For yes/no questions
        if gold_normalized in ['yes', 'no']:
            return 1.0 if gold_normalized in gen_normalized.split()[:10] else 0.0

        # Token-based F1
        gold_tokens = set(gold_normalized.split())
        gen_tokens = set(gen_normalized.split())

        if not gold_tokens and not gen_tokens:
            return 1.0
        if not gold_tokens or not gen_tokens:
            return 0.0

        overlap = gold_tokens & gen_tokens
        precision = len(overlap) / len(gen_tokens) if gen_tokens else 0
        recall = len(overlap) / len(gold_tokens) if gold_tokens else 0

        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    def calculate_exact_match_from_generated(
        self,
        generated_answer: str,
        gold_answer: str
    ) -> float:
        """Calculate exact match using generated answer"""
        if not generated_answer or not gold_answer:
            return 0.0

        # Normalize answers
        gen_normalized = generated_answer.lower().strip()
        gold_normalized = gold_answer.lower().strip()

        # Exact match
        if gen_normalized == gold_normalized:
            return 1.0

        # For yes/no, check if answer starts with yes/no
        if gold_normalized in ['yes', 'no']:
            if gen_normalized.startswith(gold_normalized):
                return 1.0

        return 0.0

    def compare_methods(
        self,
        dataset: Optional[str] = None,
        metrics: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Compare different methods

        Args:
            dataset: Filter by dataset (optional)
            metrics: Which metrics to compare (default: all)

        Returns:
            DataFrame with comparison results
        """

        # Filter results
        filtered_results = self.results
        if dataset:
            filtered_results = [r for r in filtered_results if r.dataset == dataset]

        if not filtered_results:
            logger.warning("No results to compare")
            return pd.DataFrame()

        # Aggregate by method
        method_metrics = defaultdict(lambda: defaultdict(list))

        for result in filtered_results:
            method = result.method
            for metric_name, value in result.metrics.items():
                if metrics is None or metric_name in metrics:
                    method_metrics[method][metric_name].append(value)

        # Calculate statistics
        comparison_data = []
        for method, metrics_dict in method_metrics.items():
            row = {'method': method}
            for metric_name, values in metrics_dict.items():
                row[f'{metric_name}_mean'] = np.mean(values)
                row[f'{metric_name}_std'] = np.std(values)
                row[f'{metric_name}_min'] = np.min(values)
                row[f'{metric_name}_max'] = np.max(values)
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        df = df.set_index('method')

        return df

    def generate_report(
        self,
        output_path: Optional[str] = None,
        dataset: Optional[str] = None
    ) -> str:
        """
        Generate evaluation report

        Args:
            output_path: Where to save report (optional)
            dataset: Filter by dataset (optional)

        Returns:
            Report as string
        """

        report = []
        report.append("=" * 80)
        report.append("SET SELECTION EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")

        # Overall statistics
        filtered_results = self.results
        if dataset:
            filtered_results = [r for r in filtered_results if r.dataset == dataset]
            report.append(f"Dataset: {dataset}")
        else:
            report.append("All Datasets")

        report.append(f"Total Evaluations: {len(filtered_results)}")
        report.append("")

        # Method comparison
        report.append("-" * 60)
        report.append("METHOD COMPARISON")
        report.append("-" * 60)

        comparison_df = self.compare_methods(dataset)
        if not comparison_df.empty:
            # Key metrics
            key_metrics = [
                'answer_coverage_mean',
                'answer_f1_mean',
                'num_selected_mean',
                'total_tokens_mean',
                'diversity_mean'
            ]

            for metric in key_metrics:
                if metric in comparison_df.columns:
                    report.append(f"\n{metric.replace('_mean', '').replace('_', ' ').title()}:")
                    for method in comparison_df.index:
                        value = comparison_df.loc[method, metric]
                        std_col = metric.replace('_mean', '_std')
                        if std_col in comparison_df.columns:
                            std = comparison_df.loc[method, std_col]
                            report.append(f"  {method:20}: {value:.3f} ± {std:.3f}")
                        else:
                            report.append(f"  {method:20}: {value:.3f}")

        # Dataset breakdown
        datasets = set(r.dataset for r in self.results)
        if len(datasets) > 1:
            report.append("")
            report.append("-" * 60)
            report.append("DATASET BREAKDOWN")
            report.append("-" * 60)

            for ds in datasets:
                ds_results = [r for r in self.results if r.dataset == ds]
                report.append(f"\n{ds}: {len(ds_results)} queries")

        # Best performing queries
        report.append("")
        report.append("-" * 60)
        report.append("TOP PERFORMING QUERIES")
        report.append("-" * 60)

        if filtered_results:
            # Sort by answer_f1 if available
            sorted_results = sorted(
                filtered_results,
                key=lambda x: x.metrics.get('answer_f1', x.metrics.get('avg_score', 0)),
                reverse=True
            )[:5]

            for i, result in enumerate(sorted_results, 1):
                report.append(f"\n{i}. Query {result.query_id} ({result.method})")
                report.append(f"   F1: {result.metrics.get('answer_f1', 'N/A'):.3f}")
                report.append(f"   Coverage: {result.metrics.get('answer_coverage', 'N/A'):.3f}")
                report.append(f"   Selected: {result.metrics.get('num_selected', 'N/A')} docs")

        report_text = '\n'.join(report)

        # Save if path provided
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            logger.info(f"Report saved to {output_file}")

        return report_text

    def save_results(
        self,
        output_path: Optional[str] = None,
        format: str = "json"
    ) -> str:
        """
        Save all results to file

        Args:
            output_path: Output file path (auto-generated if None)
            format: Output format ("json", "jsonl", "csv")

        Returns:
            Path to saved file
        """

        if output_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"results_{timestamp}.{format}"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(exist_ok=True)

        if format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(
                    [asdict(r) for r in self.results],
                    f,
                    indent=2
                )

        elif format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for result in self.results:
                    f.write(json.dumps(asdict(result)) + '\n')

        elif format == "csv":
            # Flatten metrics for CSV
            rows = []
            for result in self.results:
                row = {
                    'query_id': result.query_id,
                    'dataset': result.dataset,
                    'method': result.method,
                    'timestamp': result.timestamp
                }
                row.update(result.metrics)
                rows.append(row)

            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)

        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Results saved to {output_path}")
        return str(output_path)

    def load_results(self, input_path: str):
        """Load results from file"""

        input_file = Path(input_path)

        if input_file.suffix == '.json':
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    result = EvaluationResult(**item)
                    self.results.append(result)

        elif input_file.suffix == '.jsonl':
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    result = EvaluationResult(**item)
                    self.results.append(result)

        logger.info(f"Loaded {len(self.results)} results from {input_file}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get evaluation statistics"""

        stats = {
            'total_evaluations': len(self.results),
            'datasets': list(set(r.dataset for r in self.results)),
            'methods': list(set(r.method for r in self.results)),
            'output_directory': str(self.output_dir)
        }

        if self.results:
            # Average metrics across all results
            all_metrics = defaultdict(list)
            for result in self.results:
                for metric, value in result.metrics.items():
                    all_metrics[metric].append(value)

            stats['average_metrics'] = {
                metric: np.mean(values)
                for metric, values in all_metrics.items()
            }

        return stats