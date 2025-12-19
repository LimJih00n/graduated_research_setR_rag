"""
FL-Greedy Variants for Experimentation

다양한 가중치 조합을 빠르게 테스트하기 위한 설정들
"""

# Variant 1: Pure Relevance + Diversity (현재 적용된 버전)
VARIANT_PURE_RELEVANCE = {
    "name": "Pure Relevance + Diversity",
    "relevance_weight": 10.0,
    "coverage_weight": 0.0,
    "hop_bonus_weight": 0.0,
    "cost_weight": 0.01,
    "redundancy_threshold": 0.7,
    "description": "Top-k순서 유지 + Diversity만 추가"
}

# Variant 2: Strong Relevance + Light Coverage
VARIANT_STRONG_RELEVANCE = {
    "name": "Strong Relevance + Light Coverage",
    "relevance_weight": 5.0,
    "coverage_weight": 0.1,
    "hop_bonus_weight": 0.0,
    "cost_weight": 0.05,
    "redundancy_threshold": 0.7,
    "description": "Relevance 5배, Coverage 약간"
}

# Variant 3: Balanced with Hop Awareness
VARIANT_BALANCED = {
    "name": "Balanced with Hop Awareness",
    "relevance_weight": 3.0,
    "coverage_weight": 0.2,
    "hop_bonus_weight": 0.3,
    "cost_weight": 0.1,
    "redundancy_threshold": 0.6,
    "description": "균형잡힌 가중치"
}

# Variant 4: Original (before improvements)
VARIANT_ORIGINAL = {
    "name": "Original Baseline",
    "relevance_weight": 0.0,
    "coverage_weight": 1.0,
    "hop_bonus_weight": 0.0,
    "cost_weight": 1.0,
    "redundancy_threshold": 0.0,
    "description": "원래 버전 (comparison용)"
}

# Variant 5: Pure Relevance + Adaptive K (Conservative)
VARIANT_ADAPTIVE = {
    "name": "Pure Relevance + Adaptive K",
    "relevance_weight": 10.0,
    "coverage_weight": 0.0,
    "hop_bonus_weight": 0.0,
    "cost_weight": 0.01,
    "redundancy_threshold": 0.7,
    "min_gain_threshold": 0.01,  # Very low threshold (changed from 0.1)
    "enable_adaptive_k": True,  # Allow selecting fewer than k
    "min_doc_ratio": 0.5,  # Minimum = k * 0.5 (more conservative)
    "description": "Relevance 기반, 보수적 adaptive k (낮은 threshold)"
}

# Variant 6: Smart Diversity V2 (Aggressive)
VARIANT_SMART_DIVERSITY = {
    "name": "Smart Diversity V2 - Aggressive",
    "relevance_weight": 10.0,
    "coverage_weight": 0.0,
    "hop_bonus_weight": 0.0,
    "cost_weight": 0.01,
    "diversity_weight": 0.3,
    "adaptive_threshold_range": "0.5-0.8",  # More aggressive (was 0.7-1.0)
    "progressive_penalty_multiplier": 0.2,  # Stronger (was 0.1)
    "min_gain_threshold": 0.05,
    "enable_adaptive_k": True,
    "min_doc_ratio": 0.5,
    "description": "더 공격적인 diversity, 의미있는 차별화"
}

# Active variant (이걸 바꾸면 실험 변경 가능)
ACTIVE_VARIANT = VARIANT_SMART_DIVERSITY