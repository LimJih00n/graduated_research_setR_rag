#!/usr/bin/env python3
"""
PoC Experiment Runner
Quick proof-of-concept experiment using Cohere corpus
"""

import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any
from loguru import logger

# Import our modules
from src.corpus_manager import UnifiedCorpusManager, CorpusConfig
from src.candidate_generator import CandidateGenerator
from src.evaluation_harness import EvaluationHarness
from src.answer_generator_gpt import GPTAnswerGenerator
from src.data_loaders import UnifiedDataManager
from src.unified_optimizer import UnifiedOptimizer
from src.config import OptimizationConfig
from src.iri_extractor_2025 import IRI2025Extractor
from src.iri_query_builder import IRIQueryBuilder


class PoCExperiment:
    """Proof of Concept experiment runner"""

    def __init__(self, config: Dict[str, Any]):
        """Initialize experiment with configuration"""
        self.config = config

        logger.info("=" * 60)
        logger.info("🚀 PoC EXPERIMENT: Set Selection vs Top-k")
        logger.info("=" * 60)

        # Initialize components
        self._initialize_components()

        # Load test queries
        self.test_queries = self._load_test_queries()

        logger.info(f"✅ Experiment ready with {len(self.test_queries)} queries")

    def _initialize_components(self):
        """Initialize all required components"""

        logger.info("Initializing components...")

        # 1. Corpus Manager
        corpus_config = CorpusConfig(
            cohere_index_path=Path(self.config.get(
                'cohere_index',
                'corpus_cache/precomputed_embeddings/cohere_chunked/master_index.json'
            )),
            wikipedia_tsv_path=Path(self.config.get(
                'wikipedia_tsv',
                'corpus/wikipedia/psgs_w100.tsv'
            ))
        )
        self.corpus_manager = UnifiedCorpusManager(corpus_config)

        # 2. Candidate Generator
        self.candidate_generator = CandidateGenerator(
            corpus_manager=self.corpus_manager,
            cache_dir=self.config.get('cache_dir', 'candidates')
        )

        # 3. IRI Extractor
        self.iri_extractor = IRI2025Extractor()
        self.iri_builder = IRIQueryBuilder()

        # 4. Set Optimizer
        opt_config = OptimizationConfig()
        self.optimizer = UnifiedOptimizer(opt_config)

        # 5. Evaluation Harness
        self.evaluator = EvaluationHarness(
            output_dir=self.config.get('output_dir', 'results/poc')
        )

        # 6. GPT Answer Generator (for actual answer generation)
        try:
            self.answer_generator = GPTAnswerGenerator(model="gpt-4o-mini")  # Use gpt-4o-mini for cost efficiency
            logger.info("✅ GPT-4o-mini answer generator initialized")
        except Exception as e:
            logger.warning(f"Could not initialize GPT answer generator: {e}")
            logger.warning("Please set OPENAI_API_KEY environment variable to enable answer generation")
            self.answer_generator = None

        logger.info("✅ All components initialized")

    def _load_test_queries(self) -> List[Dict[str, Any]]:
        """Load test queries from datasets"""

        queries = []

        # Try to load from HotpotQA
        hotpot_file = Path("datasets/evaluation/hotpot_dev.json")
        if hotpot_file.exists():
            logger.info(f"Loading queries from {hotpot_file}")
            with open(hotpot_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Take first N queries
            num_queries = min(
                self.config.get('num_queries', 100),
                len(data)
            )

            for i, item in enumerate(data[:num_queries]):
                queries.append({
                    'id': f"hotpot_{i}",
                    'text': item['question'],
                    'dataset': 'hotpot',
                    'gold_answer': item.get('answer', ''),
                    'metadata': {
                        'level': item.get('level', ''),
                        'type': item.get('type', '')
                    }
                })

            logger.info(f"✅ Loaded {len(queries)} queries from HotpotQA")

        # Fallback: simple test queries
        if not queries:
            logger.warning("No dataset found, using default test queries")
            queries = [
                {
                    'id': 'test_1',
                    'text': 'What is machine learning?',
                    'dataset': 'test',
                    'gold_answer': 'Machine learning is a type of artificial intelligence'
                },
                {
                    'id': 'test_2',
                    'text': 'Who invented the telephone?',
                    'dataset': 'test',
                    'gold_answer': 'Alexander Graham Bell'
                }
            ]

        return queries

    def run_experiment(self):
        """Run the main experiment"""

        logger.info("\n" + "=" * 60)
        logger.info("🔬 STARTING EXPERIMENT")
        logger.info("=" * 60)

        results = []

        # Methods to compare
        methods = self.config.get('methods', ['top_k', 'iri_greedy', 'iri_fl'])
        top_k = self.config.get('top_k', 20)
        select_k = self.config.get('select_k', 16)  # Need 16 to get both Scott(#16) and Ed(#7)

        for query_idx, query in enumerate(self.test_queries):
            logger.info(f"\n[{query_idx + 1}/{len(self.test_queries)}] Query: {query['text'][:60]}...")

            # Generate candidates (cached)
            # Choose retriever based on availability
            available_retrievers = list(self.corpus_manager.retrievers.keys())
            preferred_retriever = self.config.get('retriever', 'auto')

            if preferred_retriever == 'auto':
                # Auto-select best available retriever
                # Prefer hybrid if both Cohere and BM25 are available
                if 'cohere' in available_retrievers and 'bm25' in available_retrievers:
                    retriever = 'hybrid'
                elif 'cohere' in available_retrievers:
                    retriever = 'cohere'
                elif 'bm25' in available_retrievers:
                    retriever = 'bm25'
                elif 'wikipedia_tsv' in available_retrievers:
                    retriever = 'wikipedia_tsv'
                else:
                    retriever = available_retrievers[0] if available_retrievers else 'wikipedia_tsv'
            else:
                retriever = preferred_retriever

            logger.info(f"  Using retriever: {retriever}")

            candidate_set = self.candidate_generator.generate_candidates(
                query=query['text'],
                dataset=query['dataset'],
                query_id=query['id'],
                top_k=top_k,
                retriever=retriever
            )

            if not candidate_set.candidates:
                logger.warning(f"No candidates found for query {query['id']}")
                continue

            logger.info(f"  Generated {len(candidate_set.candidates)} candidates")

            # Extract IRI
            try:
                iri = self.iri_extractor.extract_iri(query['text'])
            except Exception as e:
                logger.warning(f"IRI extraction failed: {e}, using fallback")
                # Fallback to simple IRI
                from src.data_structures import IRI
                iri = IRI(
                    entities=[word for word in query['text'].split()[:3] if len(word) > 3],
                    attributes=["general"],
                    operations=["retrieve"],
                    required_modalities=["text"]
                )

            # Test each method
            for method in methods:
                logger.info(f"  Testing method: {method}")

                start_time = time.time()

                # Select documents
                if method == 'top_k':
                    # Simple top-k baseline
                    selected = candidate_set.candidates[:select_k]

                elif method.startswith('iri_'):
                    # IRI-based selection
                    # Convert candidates to Document format for optimizer
                    from src.data_structures import Document, ModalityType

                    doc_candidates = []
                    for cand in candidate_set.candidates:
                        doc = Document(
                            doc_id=cand['doc_id'],
                            content=cand['text'],
                            modality=ModalityType.TEXT,
                            metadata=cand.get('metadata', {})
                        )
                        doc.relevance_score = cand.get('score', 0.5)
                        doc_candidates.append(doc)

                    # Run optimizer
                    opt_method = method.replace('iri_', 'fl_')
                    if opt_method == 'fl_greedy':
                        opt_method = 'fl_rigorous'

                    result = self.optimizer.optimize(
                        candidates=doc_candidates,
                        iri=iri,
                        k=select_k,
                        method=opt_method
                    )

                    # Convert back to dict format
                    selected = []
                    for doc in result.selected_documents:
                        selected.append({
                            'doc_id': doc.doc_id,
                            'text': doc.content,
                            'score': doc.relevance_score,
                            'metadata': doc.metadata
                        })
                else:
                    selected = candidate_set.candidates[:select_k]

                selection_time = time.time() - start_time

                # Generate answer if generator available
                generated_answer = None
                if self.answer_generator and selected:
                    try:
                        # Convert selected docs to Document format
                        from src.data_structures import Document, ModalityType
                        doc_objects = [
                            Document(
                                doc_id=doc.get('doc_id', f'doc_{i}'),
                                content=doc.get('text', ''),
                                modality=ModalityType.TEXT,  # Add missing modality
                                metadata=doc.get('metadata', {}),
                                relevance_score=doc.get('score', 0.0)
                            )
                            for i, doc in enumerate(selected)
                        ]

                        # Generate answer - use all selected documents
                        answer_result = self.answer_generator.generate_answer(
                            question=query['text'],
                            documents=doc_objects  # Using all selected docs, not just top 5
                        )
                        generated_answer = answer_result.answer
                        logger.info(f"      Generated answer: {generated_answer[:50]}...")
                    except Exception as e:
                        logger.warning(f"      Answer generation failed: {e}")
                        generated_answer = None

                # Evaluate with generated answer
                eval_result = self.evaluator.evaluate(
                    selected_docs=selected,
                    query=query['text'],
                    gold_answer=query.get('gold_answer'),
                    generated_answer=generated_answer,  # Pass generated answer
                    all_candidates=candidate_set.candidates,
                    method=method,
                    dataset=query['dataset'],
                    query_id=query['id'],
                    metadata={
                        'selection_time': selection_time,
                        'top_k': top_k,
                        'select_k': select_k,
                        'answer_generated': generated_answer is not None
                    }
                )

                # Log immediate results
                logger.info(
                    f"    Results: Coverage={eval_result.metrics.get('answer_coverage', 0):.3f}, "
                    f"F1={eval_result.metrics.get('answer_f1', 0):.3f}, "
                    f"Selected={len(selected)}, "
                    f"Time={selection_time:.3f}s"
                )

                results.append(eval_result)

        # Generate comparison report
        logger.info("\n" + "=" * 60)
        logger.info("📊 EXPERIMENT RESULTS")
        logger.info("=" * 60)

        comparison_df = self.evaluator.compare_methods()
        print("\n" + str(comparison_df))

        # Save results
        report_path = self.evaluator.generate_report(
            output_path=Path(self.config['output_dir']) / 'report.txt'
        )
        results_path = self.evaluator.save_results(format='json')

        logger.info(f"\n✅ Results saved to {results_path}")
        logger.info(f"✅ Report saved to {report_path}")

        return results


def main():
    """Main entry point"""

    parser = argparse.ArgumentParser(description='Run PoC experiment')

    parser.add_argument(
        '--num-queries',
        type=int,
        default=10,
        help='Number of queries to test'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=20,
        help='Number of candidates to retrieve'
    )
    parser.add_argument(
        '--select-k',
        type=int,
        default=5,
        help='Number of documents to select'
    )
    parser.add_argument(
        '--retriever',
        choices=['cohere', 'wikipedia_tsv', 'hybrid', 'auto'],
        default='auto',
        help='Which retriever to use (auto = best available)'
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        default=['top_k', 'iri_greedy'],
        help='Methods to compare'
    )
    parser.add_argument(
        '--output-dir',
        default='results/poc',
        help='Output directory'
    )
    parser.add_argument(
        '--cache-dir',
        default='candidates',
        help='Candidates cache directory'
    )

    args = parser.parse_args()

    # Create configuration
    config = {
        'num_queries': args.num_queries,
        'top_k': args.top_k,
        'select_k': args.select_k,
        'retriever': args.retriever,
        'methods': args.methods,
        'output_dir': args.output_dir,
        'cache_dir': args.cache_dir
    }

    # Run experiment
    experiment = PoCExperiment(config)
    results = experiment.run_experiment()

    logger.info("\n🎉 Experiment completed!")


if __name__ == "__main__":
    main()