"""
tests/test_hybrid_scorer.py
Unit tests for backend/hybrid_scorer.py — the blending logic behind
Hybrid mode.

Run with:  pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from hybrid_scorer import combine_results  # noqa: E402


def _fast(file, name, score, matched=None, missing=None, years=5.0, edu="Bachelor's degree"):
    return {
        "name": name, "file": file, "overall_score": score, "similarity_score": score,
        "skill_score": score, "experience_score": score, "education_score": score,
        "matched_skills": matched or [], "missing_skills": missing or [],
        "years_experience": years, "education": edu, "reasoning": f"fast reasoning for {name}",
        "mode": "fast",
    }


def _deep(file, name, score, matched=None, missing=None, years=6.0, edu="Master's degree", error=False):
    d = {
        "name": name, "file": file, "overall_score": score, "similarity_score": score,
        "skill_score": score, "experience_score": score, "education_score": score,
        "matched_skills": matched or [], "missing_skills": missing or [],
        "years_experience": years, "education": edu, "reasoning": f"deep reasoning for {name}",
        "mode": "deep",
    }
    if error:
        d["error"] = True
    return d


def test_overall_score_is_50_50_blend_by_default():
    fast = [_fast("a.txt", "Alice", 40.0)]
    deep = [_deep("a.txt", "Alice", 80.0)]
    combined = combine_results(fast, deep)
    assert combined[0]["overall_score"] == 60.0
    assert combined[0]["fast_score"] == 40.0
    assert combined[0]["deep_score"] == 80.0
    assert combined[0]["mode"] == "hybrid"


def test_custom_weights_are_respected():
    fast = [_fast("a.txt", "Alice", 0.0)]
    deep = [_deep("a.txt", "Alice", 100.0)]
    combined = combine_results(fast, deep, weights={"fast": 0.25, "deep": 0.75})
    assert combined[0]["overall_score"] == 75.0


def test_matched_and_missing_skills_are_unioned_and_deduped():
    fast = [_fast("a.txt", "Alice", 50.0, matched=["python", "sql"], missing=["aws"])]
    deep = [_deep("a.txt", "Alice", 50.0, matched=["Python", "docker"], missing=["kubernetes"])]
    combined = combine_results(fast, deep)
    matched_lower = [s.lower() for s in combined[0]["matched_skills"]]
    assert set(matched_lower) == {"python", "sql", "docker"}
    assert set(combined[0]["missing_skills"]) == {"aws", "kubernetes"}


def test_years_and_education_prefer_deep_when_no_error():
    fast = [_fast("a.txt", "Alice", 50.0, years=3.0, edu="Bachelor's degree")]
    deep = [_deep("a.txt", "Alice", 50.0, years=7.0, edu="Master's degree")]
    combined = combine_results(fast, deep)
    assert combined[0]["years_experience"] == 7.0
    assert combined[0]["education"] == "Master's degree"


def test_falls_back_to_fast_years_and_education_on_deep_error():
    fast = [_fast("a.txt", "Alice", 50.0, years=3.0, edu="Bachelor's degree")]
    deep = [_deep("a.txt", "Alice", 0.0, years=0.0, edu="Error", error=True)]
    combined = combine_results(fast, deep)
    assert combined[0]["years_experience"] == 3.0
    assert combined[0]["education"] == "Bachelor's degree"
    assert combined[0]["deep_error"] is True


def test_results_are_sorted_and_ranked_best_first():
    fast = [_fast("a.txt", "Alice", 20.0), _fast("b.txt", "Bob", 80.0)]
    deep = [_deep("a.txt", "Alice", 20.0), _deep("b.txt", "Bob", 80.0)]
    combined = combine_results(fast, deep)
    assert [r["name"] for r in combined] == ["Bob", "Alice"]
    assert [r["rank"] for r in combined] == [1, 2]


def test_missing_deep_result_falls_back_to_fast_only_without_crashing():
    fast = [_fast("a.txt", "Alice", 42.0)]
    deep = []  # deep pipeline returned nothing for this file
    combined = combine_results(fast, deep)
    assert combined[0]["overall_score"] == 42.0
    assert combined[0]["deep_score"] is None
    assert "fast-only" in combined[0]["mode"]
