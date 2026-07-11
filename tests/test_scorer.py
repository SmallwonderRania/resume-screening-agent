"""
tests/test_scorer.py
Unit tests for backend/scorer.py — the offline (Fast mode) scoring engine.

Run with:  pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from scorer import (  # noqa: E402
    extract_skills,
    extract_experience_years,
    extract_education,
    infer_jd_requirements,
    rank_resumes,
)


# ---------------------------------------------------------------------------
# extract_skills
# ---------------------------------------------------------------------------

def test_extract_skills_finds_known_skills():
    text = "Built a REST API with Python and Django, deployed on AWS with Docker."
    found = extract_skills(text)
    assert "python" in found
    assert "django" in found
    assert "aws" in found
    assert "docker" in found
    assert "rest api" in found


def test_extract_skills_matches_simple_plural_phrases():
    text = "Designed and shipped several REST APIs for internal tooling."
    found = extract_skills(text)
    assert "rest api" in found


def test_extract_skills_respects_word_boundaries():
    # "java" must not match inside "javascript"
    text = "Five years of JavaScript development."
    found = extract_skills(text)
    assert "javascript" in found
    assert "java" not in found


def test_extract_skills_is_case_insensitive():
    text = "Experience with PYTHON and Kubernetes."
    found = extract_skills(text)
    assert "python" in found
    assert "kubernetes" in found


def test_extract_skills_no_false_positives_on_unrelated_text():
    text = "The quarterly picnic was rescheduled to next Friday."
    found = extract_skills(text)
    assert found == set()


# ---------------------------------------------------------------------------
# extract_experience_years
# ---------------------------------------------------------------------------

def test_extract_experience_years_explicit_mention():
    assert extract_experience_years("I have 7 years of experience in backend engineering.") == 7.0


def test_extract_experience_years_picks_largest_explicit_mention():
    text = "3 years as an intern, later promoted; 6 years total experience in the field."
    assert extract_experience_years(text) == 6.0


def test_extract_experience_years_falls_back_to_year_span():
    text = "Software Engineer, Acme Corp, 2015 - 2021. Built internal tools."
    years = extract_experience_years(text)
    assert years == 6.0


def test_extract_experience_years_defaults_to_zero_with_no_signal():
    assert extract_experience_years("A short bio with no dates or year mentions at all.") == 0.0


# ---------------------------------------------------------------------------
# extract_education
# ---------------------------------------------------------------------------

def test_extract_education_ranks_masters_above_bachelors():
    text = "B.Tech in Computer Science, followed by a Master's degree in Data Science."
    level, label = extract_education(text)
    assert label == "Master's degree"
    assert level == 4


def test_extract_education_detects_phd():
    level, label = extract_education("Completed a PhD in Machine Learning.")
    assert label == "PhD / Doctorate"
    assert level == 5


def test_extract_education_defaults_when_unspecified():
    level, label = extract_education("Worked in retail for six years.")
    assert level == 0
    assert label == "Not specified"


# ---------------------------------------------------------------------------
# infer_jd_requirements
# ---------------------------------------------------------------------------

def test_infer_jd_requirements_reads_explicit_years():
    min_years, (edu_level, edu_label) = infer_jd_requirements(
        "We need 5+ years of experience and a Bachelor's degree."
    )
    assert min_years == 5.0
    assert edu_label == "Bachelor's degree"


def test_infer_jd_requirements_uses_sane_defaults():
    min_years, (edu_level, edu_label) = infer_jd_requirements(
        "Looking for a great engineer to join our team."
    )
    assert min_years == 3.0
    assert edu_label == "Bachelor's degree"


# ---------------------------------------------------------------------------
# rank_resumes (end-to-end on the pure-Python scoring path)
# ---------------------------------------------------------------------------

def test_rank_resumes_orders_best_match_first_and_numbers_ranks():
    jd_text = "Senior Python engineer. Needs 5+ years experience, AWS, Docker, and a Bachelor's degree."

    resumes = [
        {
            "name": "Strong Match",
            "path": "strong.txt",
            "text": (
                "Senior Software Engineer with 8 years of experience. "
                "Bachelor's degree in Computer Science. "
                "Expert in Python, AWS, Docker, and Kubernetes."
            ),
        },
        {
            "name": "Weak Match",
            "path": "weak.txt",
            "text": "Marketing coordinator, 1 year of experience, high school diploma.",
        },
    ]

    results = rank_resumes(jd_text, resumes)

    assert len(results) == 2
    assert results[0]["name"] == "Strong Match"
    assert results[1]["name"] == "Weak Match"
    assert results[0]["rank"] == 1
    assert results[1]["rank"] == 2
    assert results[0]["overall_score"] > results[1]["overall_score"]


def test_rank_resumes_reasoning_field_is_populated():
    jd_text = "Backend engineer, Python, 3+ years experience."
    resumes = [{"name": "A", "path": "a.txt", "text": "Python developer with 4 years of experience."}]
    results = rank_resumes(jd_text, resumes)
    assert results[0]["reasoning"]
    assert "yrs experience" in results[0]["reasoning"]


def test_extract_skills_plural_match_does_not_cause_false_positive():
    # Sanity check the plural tolerance isn't so loose it matches unrelated text.
    text = "The office ordered new chairs and desks for the team."
    found = extract_skills(text)
    assert found == set()


def test_rank_resumes_tags_fast_mode():
    jd_text = "Backend engineer, Python."
    resumes = [{"name": "A", "path": "a.txt", "text": "Python developer."}]
    results = rank_resumes(jd_text, resumes)
    assert results[0]["mode"] == "fast"


def test_rank_resumes_handles_empty_resume_list():
    results = rank_resumes("Any job description.", [])
    assert results == []
