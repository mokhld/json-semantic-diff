"""Semantic diff - structural similarity scoring for JSON documents."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from json_semantic_diff.algorithm.config import ArrayComparisonMode, STEDConfig
from json_semantic_diff.api import (
    compare,
    compare_batch,
    compare_batch_pairs,
    consistency_score,
    format_diff,
    is_equivalent,
    similarity_score,
)
from json_semantic_diff.comparator import STEDComparator
from json_semantic_diff.result import ComparisonResult, NodeContribution

# Wheel metadata is the single source of truth for the version — the
# release workflow bumps pyproject.toml only, so a literal here would go
# stale on every release (it did: 0.1.0 survived into the 0.2.0 bump).
try:
    __version__: str = _pkg_version("json-semantic-diff")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0.dev0"
__all__: list[str] = [
    "ArrayComparisonMode",
    "ComparisonResult",
    "NodeContribution",
    "STEDComparator",
    "STEDConfig",
    "compare",
    "compare_batch",
    "compare_batch_pairs",
    "consistency_score",
    "format_diff",
    "is_equivalent",
    "similarity_score",
]
