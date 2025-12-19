#!/usr/bin/env python3
"""
GPT-5 Nano IRI Extractor - Quick Test
Tests the new GPT-5 based IRI extractor with example queries
"""

import os
from loguru import logger

from src.iri_extractor_gpt5 import GPT5NanoIRIExtractor


def test_basic_extraction():
    """Test basic IRI extraction"""
    logger.info("=" * 60)
    logger.info("Testing GPT-5 Nano IRI Extractor")
    logger.info("=" * 60)

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY not set!")
        logger.info("Please set it: export OPENAI_API_KEY=your-key-here")
        return

    # Initialize extractor
    extractor = GPT5NanoIRIExtractor(model="gpt-4o-mini")

    # Test queries
    test_cases = [
        {
            "query": "What is the capital of France?",
            "expected_type": "factoid",
            "expected_hops": 1
        },
        {
            "query": "Who developed the theory that Albert Einstein is famous for?",
            "expected_type": "bridge",
            "expected_hops": 2
        },
        {
            "query": "What do the Eiffel Tower and Statue of Liberty have in common?",
            "expected_type": "comparison",
            "expected_hops": 2
        },
        {
            "query": "How many Nobel Prize winners were from MIT?",
            "expected_type": "aggregation",
            "expected_hops": 1
        }
    ]

    results = []

    for i, test in enumerate(test_cases, 1):
        query = test["query"]

        logger.info(f"\n{'='*60}")
        logger.info(f"Test {i}/{len(test_cases)}")
        logger.info(f"{'='*60}")
        logger.info(f"Query: {query}")

        try:
            # Extract IRI
            iri = extractor.extract(query)

            # Get enhanced information
            query_type = extractor.get_query_type(iri)
            hops = extractor.get_reasoning_hops(iri)
            importance = extractor.get_entity_importance(iri)
            compression = extractor.get_compression_preference(iri)
            diversity = extractor.get_diversity_preference(iri)

            # Display results
            logger.info(f"\n📊 Results:")
            logger.info(f"  Entities: {iri.entities}")
            logger.info(f"  Entity Importance: {importance}")
            logger.info(f"  Attributes: {iri.attributes}")
            logger.info(f"  Operations: {iri.operations}")
            logger.info(f"  Query Type: {query_type} (expected: {test['expected_type']})")
            logger.info(f"  Reasoning Hops: {hops} (expected: {test['expected_hops']})")
            logger.info(f"  Compression Preference: {compression:.2f}")
            logger.info(f"  Diversity Preference: {diversity:.2f}")
            logger.info(f"  Temporal Context: {iri.temporal_context}")

            # Check if correct
            correct_type = query_type == test["expected_type"]
            correct_hops = hops == test["expected_hops"]

            logger.info(f"\n✅ Validation:")
            logger.info(f"  Type Match: {'✓' if correct_type else '✗'}")
            logger.info(f"  Hops Match: {'✓' if correct_hops else '✗'}")

            results.append({
                "query": query,
                "success": True,
                "correct_type": correct_type,
                "correct_hops": correct_hops
            })

        except Exception as e:
            logger.error(f"❌ Extraction failed: {e}")
            results.append({
                "query": query,
                "success": False,
                "error": str(e)
            })

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Summary")
    logger.info(f"{'='*60}")

    successful = sum(1 for r in results if r["success"])
    total = len(results)

    logger.info(f"Successful: {successful}/{total}")

    if successful > 0:
        type_accuracy = sum(1 for r in results if r.get("correct_type", False)) / successful
        hops_accuracy = sum(1 for r in results if r.get("correct_hops", False)) / successful

        logger.info(f"Type Accuracy: {type_accuracy:.1%}")
        logger.info(f"Hops Accuracy: {hops_accuracy:.1%}")

    logger.info(f"\n✅ GPT-5 IRI Extractor test complete!")


def test_backward_compatibility():
    """Test backward compatibility with existing code"""
    logger.info(f"\n{'='*60}")
    logger.info("Testing Backward Compatibility")
    logger.info(f"{'='*60}")

    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("Skipping compatibility test (no API key)")
        return

    extractor = GPT5NanoIRIExtractor()

    query = "What is the capital of France?"
    iri = extractor.extract(query)

    # Test all standard IRI fields (must exist)
    try:
        assert hasattr(iri, 'entities'), "Missing 'entities' field"
        assert hasattr(iri, 'attributes'), "Missing 'attributes' field"
        assert hasattr(iri, 'operations'), "Missing 'operations' field"
        assert hasattr(iri, 'temporal_context'), "Missing 'temporal_context' field"
        assert hasattr(iri, 'required_modalities'), "Missing 'required_modalities' field"
        assert hasattr(iri, 'constraints'), "Missing 'constraints' field"

        # Test methods
        assert hasattr(iri, 'to_dict'), "Missing 'to_dict' method"

        logger.info("✅ All standard IRI fields present")
        logger.info("✅ Backward compatibility: PASS")

    except AssertionError as e:
        logger.error(f"❌ Backward compatibility: FAIL - {e}")


def test_cache():
    """Test caching functionality"""
    logger.info(f"\n{'='*60}")
    logger.info("Testing Cache")
    logger.info(f"{'='*60}")

    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("Skipping cache test (no API key)")
        return

    extractor = GPT5NanoIRIExtractor(cache_size=100)

    query = "What is the capital of France?"

    import time

    # First call (no cache)
    start = time.time()
    iri1 = extractor.extract(query)
    time1 = time.time() - start

    # Second call (should hit cache)
    start = time.time()
    iri2 = extractor.extract(query)
    time2 = time.time() - start

    logger.info(f"First call: {time1:.3f}s")
    logger.info(f"Second call (cached): {time2:.3f}s")
    logger.info(f"Speedup: {time1/time2:.1f}x")

    if time2 < time1 * 0.1:  # Should be 10x faster
        logger.info("✅ Cache working correctly")
    else:
        logger.warning("⚠️ Cache may not be working")


if __name__ == "__main__":
    # Run tests
    test_basic_extraction()
    test_backward_compatibility()
    test_cache()

    logger.info(f"\n{'='*60}")
    logger.info("All tests complete!")
    logger.info(f"{'='*60}")
