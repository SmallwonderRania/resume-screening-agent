"""
scorer.py
The scoring brain of the agent. Combines four signals into one
relevance score for each resume against a job description:

  1. Semantic/text similarity (TF-IDF + cosine similarity)   weight 0.45
  2. Skill overlap (JD skills found in resume)                weight 0.35
  3. Years of experience vs. what the JD implies is needed    weight 0.10
  4. Education level vs. what the JD implies is needed        weight 0.10

See README.md for the full rationale behind these weights.
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WEIGHTS = {
    "similarity": 0.45,
    "skills": 0.35,
    "experience": 0.10,
    "education": 0.10,
}

# A broad, extensible taxonomy of skills the agent knows how to look for.
# Multi-word skills are matched as phrases; matching is case-insensitive.
SKILLS_DB = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "sql", "html", "css",
    # Web / frameworks
    "react", "angular", "vue", "next.js", "node.js", "express", "django", "flask",
    "fastapi", "spring boot", "spring", "rest api", "graphql", "redux", "tailwind",
    # Data / ML
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy",
    "data analysis", "data engineering", "data science", "etl", "spark", "hadoop",
    "power bi", "tableau", "statistics", "a/b testing",
    # Cloud / infra
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
    "ci/cd", "jenkins", "github actions", "microservices", "linux", "devops",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "dynamodb",
    "database design", "data modeling",
    # Product / soft skills
    "project management", "agile", "scrum", "product management", "stakeholder management",
    "leadership", "team leadership", "communication", "cross-functional collaboration",
    "mentoring", "requirements gathering", "roadmapping",
    # Design
    "figma", "ui/ux", "user research", "wireframing", "prototyping", "adobe xd",
    # Business / finance
    "financial modeling", "budgeting", "forecasting", "excel", "sales", "marketing",
    "seo", "crm", "salesforce", "negotiation", "vendor management",
    # QA / testing
    "unit testing", "test automation", "selenium", "pytest", "qa",
    # General engineering practice
    "system design", "api design", "object-oriented design", "distributed systems",
    "security", "performance optimization", "git", "version control",
]

EDU_LEVELS = [
    (r"\bph\.?d\b|\bdoctorate\b", 5, "PhD / Doctorate"),
    (r"\bmaster'?s?\b|\bm\.?sc\b|\bm\.?tech\b|\bmba\b|\bm\.?eng\b", 4, "Master's degree"),
    (r"\bbachelor'?s?\b|\bb\.?sc\b|\bb\.?tech\b|\bb\.?eng\b|\bb\.?e\b|\bb\.?a\b|\bb\.?s\b",
     3, "Bachelor's degree"),
    (r"\bassociate'?s? degree\b|\bdiploma\b", 2, "Associate degree / Diploma"),
    (r"\bhigh school\b|\bsecondary school\b", 1, "High school"),
]

_word_boundary_cache = {}


def _skill_pattern(skill: str):
    if skill not in _word_boundary_cache:
        escaped = re.escape(skill)
        # Tolerate a simple trailing plural ("APIs" should match "api",
        # "dashboards" should match "dashboard") without pulling in a full
        # stemmer. Harmless for skills that don't pluralize in practice
        # (e.g. "aws", "c++") since the extra "s?" just never matches.
        _word_boundary_cache[skill] = re.compile(rf"(?<![\w]){escaped}s?(?![\w])", re.I)
    return _word_boundary_cache[skill]


def extract_skills(text: str, skills_db=SKILLS_DB) -> set:
    found = set()
    for skill in skills_db:
        if _skill_pattern(skill).search(text):
            found.add(skill)
    return found


def extract_experience_years(text: str) -> float:
    """Looks for explicit 'X years of experience' mentions first; falls back
    to estimating a span from the earliest to latest year mentioned in a
    work-history-like context."""
    explicit = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)\b", text, re.I)
    if explicit:
        return max(float(x) for x in explicit)

    years_found = [int(y) for y in re.findall(r"\b(19[7-9]\d|20[0-3]\d)\b", text)]
    if len(years_found) >= 2:
        return max(0.0, max(years_found) - min(years_found))
    return 0.0


def extract_education(text: str):
    best_level, best_label = 0, "Not specified"
    for pattern, level, label in EDU_LEVELS:
        if re.search(pattern, text, re.I) and level > best_level:
            best_level, best_label = level, label
    return best_level, best_label


def infer_jd_requirements(jd_text: str):
    """Pulls an implied minimum years-of-experience and education level out
    of the job description, used to normalize candidate scores."""
    years_req = re.findall(r"(\d+)\+?\s*(?:years|yrs)", jd_text, re.I)
    min_years = float(years_req[0]) if years_req else 3.0  # sane default
    edu_level, edu_label = extract_education(jd_text)
    if edu_level == 0:
        edu_level, edu_label = 3, "Bachelor's degree"  # sane default
    return min_years, (edu_level, edu_label)


def compute_similarity(jd_text: str, resume_texts: list) -> list:
    corpus = [jd_text] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return sims.tolist()


def score_resume(jd_text, jd_skills, min_years, jd_edu_level, jd_edu_label,
                  resume_text, similarity):
    resume_skills = extract_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)
    skill_score = (len(matched) / len(jd_skills)) if jd_skills else 0.5

    years = extract_experience_years(resume_text)
    experience_score = min(years / min_years, 1.0) if min_years else min(years / 5, 1.0)

    edu_level, edu_label = extract_education(resume_text)
    education_score = 1.0 if edu_level >= jd_edu_level else (0.6 if edu_level > 0 else 0.3)

    final = (
        WEIGHTS["similarity"] * similarity
        + WEIGHTS["skills"] * skill_score
        + WEIGHTS["experience"] * experience_score
        + WEIGHTS["education"] * education_score
    )

    reasoning = (
        f"Matched {len(matched)}/{len(jd_skills)} JD skills"
        + (f" ({', '.join(matched[:6])}{'...' if len(matched) > 6 else ''})." if matched else ".")
        + f" ~{years:.0f} yrs experience found vs. ~{min_years:.0f} yrs implied by the JD."
        + f" Highest education detected: {edu_label} (JD implies {jd_edu_label})."
        + f" Text/semantic similarity to JD: {similarity:.0%}."
    )

    return {
        "overall_score": round(final * 100, 1),
        "similarity_score": round(similarity * 100, 1),
        "skill_score": round(skill_score * 100, 1),
        "experience_score": round(experience_score * 100, 1),
        "education_score": round(education_score * 100, 1),
        "matched_skills": matched,
        "missing_skills": missing,
        "years_experience": round(years, 1),
        "education": edu_label,
        "reasoning": reasoning,
        "mode": "fast",
    }


def rank_resumes(jd_text: str, resumes: list):
    """resumes: list of {'name': str, 'path': str, 'text': str}
    returns: list of result dicts, sorted best-first, each with a 'rank' key."""
    jd_skills = extract_skills(jd_text)
    min_years, (jd_edu_level, jd_edu_label) = infer_jd_requirements(jd_text)

    resume_texts = [r["text"] for r in resumes]
    similarities = compute_similarity(jd_text, resume_texts) if resume_texts else []

    results = []
    for r, sim in zip(resumes, similarities):
        scored = score_resume(
            jd_text, jd_skills, min_years, jd_edu_level, jd_edu_label, r["text"], sim
        )
        results.append({"name": r["name"], "file": r["path"], **scored})

    results.sort(key=lambda x: x["overall_score"], reverse=True)
    for i, r in enumerate(results, start=1):
        r["rank"] = i
    return results
