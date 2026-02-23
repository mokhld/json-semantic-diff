"""Public API functions for semantic-diff.

This module provides the four user-facing functions: compare, consistency_score,
is_equivalent, and similarity_score. Each call creates a fresh STEDComparator
(or ConsistencyScorer) to guarantee zero global state mutation between calls.
"""

from __future__ import annotations

from typing import Any

from semantic_diff.algorithm.config import STEDConfig
from semantic_diff.comparator import STEDComparator
from semantic_diff.result import ComparisonResult
from semantic_diff.scorer import ConsistencyScorer

__all__ = ["compare", "consistency_score", "is_equivalent", "similarity_score"]


def consistency_score(
    docs: list[Any],
    config: STEDConfig | None = None,
) -> float:
    """Return a consistency score measuring how stable a generator is across samples.

    The score penalizes both low average similarity (generator produces different
    outputs) and high variance (generator is erratic). Formula:
    ``max(0, mean(pairwise_scores) - std(pairwise_scores))``.

    Args:
        docs:   List of JSON values to score for consistency. A generator that
                always produces the same output will score 1.0; an erratic
                generator with high variance will score close to 0.0.
        config: Algorithm hyper-parameters. Defaults to ``STEDConfig()`` when None.

    Returns:
        A float in [0.0, 1.0]. 1.0 means all documents are identical (perfectly
        consistent). Returns 1.0 for empty lists and single-document lists.
    """
    return ConsistencyScorer(config=config).compute(docs)


def compare(
    left: Any,
    right: Any,
    config: STEDConfig | None = None,
) -> ComparisonResult:
    """Compare two JSON values and return a rich ComparisonResult.

    Creates a fresh ``STEDComparator`` per call to guarantee zero global state
    mutation between calls (API-05 / SC5).

    Args:
        left:   First JSON value (dict, list, str, int, float, bool, None).
        right:  Second JSON value.
        config: Algorithm hyper-parameters. Defaults to ``STEDConfig()`` when None.

    Returns:
        A ``ComparisonResult`` with similarity_score, matched_pairs, key_mappings,
        unmatched_left, unmatched_right, and computation_time_ms populated.
    """
    comparator = STEDComparator(config=config)
    return comparator.compare(left, right)


def is_equivalent(
    left: Any,
    right: Any,
    threshold: float = 0.85,
    config: STEDConfig | None = None,
) -> bool:
    """Return True if the two JSON values are semantically equivalent.

    Two values are considered equivalent when their similarity score is at or
    above the given threshold. The default threshold of 0.85 is tuned to pass
    benign naming differences (camelCase vs snake_case) while rejecting genuine
    structural breaks.

    Args:
        left:      First JSON value.
        right:     Second JSON value.
        threshold: Minimum similarity score to consider equivalent. Must be in
                   [0.0, 1.0]. Defaults to 0.85.
        config:    Algorithm hyper-parameters. Defaults to ``STEDConfig()`` when None.

    Returns:
        True if ``compare(left, right, config).similarity_score >= threshold``.
    """
    result = compare(left, right, config=config)
    return result.similarity_score >= threshold


def similarity_score(
    left: Any,
    right: Any,
    config: STEDConfig | None = None,
) -> float:
    """Return the normalised similarity score for two JSON values.

    Args:
        left:   First JSON value.
        right:  Second JSON value.
        config: Algorithm hyper-parameters. Defaults to ``STEDConfig()`` when None.

    Returns:
        A float in [0.0, 1.0]. 1.0 means identical; 0.0 means completely dissimilar.
    """
    result = compare(left, right, config=config)
    return result.similarity_score
