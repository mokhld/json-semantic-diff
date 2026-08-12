"""NaN and inf scalar handling.

These tests pin the documented behaviour of ``compare`` when JSON inputs
contain IEEE-754 special values.

Policy
------
Python's equality semantics for ``float`` are surprising at the edges:

* ``float('nan') == float('nan')`` is **False** by IEEE-754 design.
* ``float('inf') == float('inf')`` is **True**.

For document comparison, reflexivity wins over IEEE-754: a document must
always equal itself, and ``json.loads`` produces NaN values by default.
Two NaN leaves therefore compare as equal (content distance 0.0), so
``compare(x, x) == 1.0`` holds for every parseable document.  NaN against
any non-NaN value remains a mismatch.
"""

from __future__ import annotations

import math

from json_semantic_diff import compare


def test_nan_vs_nan_scores_one() -> None:
    """Two NaN leaves compare as equal — reflexivity holds.

    ``{"x": nan}`` compared against itself (or an equal-shaped document)
    must score 1.0.  IEEE-754 ``nan != nan`` is deliberately overridden
    for document comparison.
    """
    result = compare({"x": float("nan")}, {"x": float("nan")})
    assert result.similarity_score == 1.0


def test_self_compare_with_nan_scores_one() -> None:
    """The exact same object containing NaN equals itself."""
    doc = {"metrics": {"score": float("nan")}, "values": [1.0, float("nan")]}
    result = compare(doc, doc)
    assert result.similarity_score == 1.0


def test_inf_vs_inf_scores_one() -> None:
    """``inf == inf`` in Python, so identical infinity values match."""
    result = compare({"x": float("inf")}, {"x": float("inf")})
    assert result.similarity_score == 1.0


def test_neg_inf_vs_neg_inf_scores_one() -> None:
    """``-inf == -inf`` in Python, mirroring the +inf case."""
    result = compare({"x": float("-inf")}, {"x": float("-inf")})
    assert result.similarity_score == 1.0


def test_nan_vs_number_does_not_score_one() -> None:
    """A NaN paired with a real number must not be considered identical."""
    result = compare({"x": float("nan")}, {"x": 1.0})
    assert result.similarity_score < 1.0


def test_nan_vs_inf_does_not_score_one() -> None:
    """NaN equality is NaN-to-NaN only — other non-finite values differ."""
    result = compare({"x": float("nan")}, {"x": float("inf")})
    assert result.similarity_score < 1.0


def test_nan_vs_string_does_not_score_one() -> None:
    """NaN never equals a non-float value."""
    result = compare({"x": float("nan")}, {"x": "nan"})
    assert result.similarity_score < 1.0


def test_root_nan_scores_one() -> None:
    """Root-scalar NaN vs NaN also compares as equal."""
    result = compare(float("nan"), float("nan"))
    assert result.similarity_score == 1.0


def test_root_inf_pin() -> None:
    """Root-scalar identical infinities score 1.0."""
    result = compare(float("inf"), float("inf"))
    assert result.similarity_score == 1.0


def test_score_is_always_finite_for_nan_input() -> None:
    """A NaN inside the input must not poison the output similarity score.

    The similarity score is a public, advertised float in ``[0, 1]``.  No
    matter how exotic the inputs are (NaN, +inf, -inf at multiple depths),
    the returned ``similarity_score`` must remain finite and inside the
    documented range.  This guards against accidental arithmetic that
    would let a NaN leaf-score bubble all the way up.
    """
    nasty = {
        "scalar_nan": float("nan"),
        "scalar_pos_inf": float("inf"),
        "scalar_neg_inf": float("-inf"),
        "nested": {
            "deep_nan": float("nan"),
            "list_with_nan": [1.0, float("nan"), float("inf"), 2.0],
        },
    }
    benign = {
        "scalar_nan": 0.0,
        "scalar_pos_inf": 1.0,
        "scalar_neg_inf": -1.0,
        "nested": {
            "deep_nan": 3.14,
            "list_with_nan": [1.0, 2.0, 3.0, 4.0],
        },
    }
    result = compare(nasty, benign)
    assert math.isfinite(result.similarity_score)
    assert 0.0 <= result.similarity_score <= 1.0


def test_score_is_always_finite_when_both_sides_nan() -> None:
    """Two NaN-laden inputs must also produce a finite score."""
    payload = {
        "a": float("nan"),
        "b": float("inf"),
        "c": [float("nan"), float("nan")],
    }
    result = compare(payload, payload)
    assert math.isfinite(result.similarity_score)
    assert 0.0 <= result.similarity_score <= 1.0
