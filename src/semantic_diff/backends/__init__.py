"""Backends subpackage for semantic-diff.

The base install provides only ``StaticBackend`` — a zero-ML-dependency
Levenshtein-based backend.  Optional backends (FastEmbed, OpenAI) are
available via extras:

    pip install semantic-diff[fastembed]   # FastEmbed backend (Phase 8)
    pip install semantic-diff[openai]      # OpenAI embeddings backend (Phase 9)

All backends satisfy the ``EmbeddingBackend`` Protocol structurally.
"""

from semantic_diff.backends.static import StaticBackend

try:
    from semantic_diff.backends.fastembed import FastEmbedBackend

    __all__ = ["FastEmbedBackend", "StaticBackend"]
except ImportError:
    __all__ = ["StaticBackend"]
