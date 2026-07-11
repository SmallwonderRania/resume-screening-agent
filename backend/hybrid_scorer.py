"""
hybrid_scorer.py
"Hybrid" mode: runs Fast mode (TF-IDF + rules) and Deep mode (RAG + Groq
LLM) independently, then blends the two into a single final ranked
shortlist, rather than making the caller pick one lens or the other.

Why blend instead of just showing two lists:
  - Fast mode is a reproducible, auditable, no-API-key baseline, but it's
    bag-of-words — it can miss a synonym or a differently-phrased skill.
  - Deep mode catches those synonyms and seniority signals, but it costs
    an API call and has some model variance run-to-run.
  - Blending gives one score that's harder to game by either method's
    blind spot alone, while keeping both sub-scores visible so the
    reasoning stays auditable.

The two engines are run against the same résumé set and matched up by
`file` (the resume's original filename/path, which is stable and unique
per upload — unlike `name`, which is guessed from résumé text and could
collide or vary slightly between the two passes).
"""

DEFAULT_WEIGHTS = {"fast": 0.5, "deep": 0.5}


def _index_by_file(results: list) -> dict:
    return {r["file"]: r for r in results}


def _merge_skill_lists(fast_list, deep_list):
    """Union, de-duplicated case-insensitively, original casing kept from
    whichever list saw it first (fast, then deep), order preserved."""
    seen = set()
    merged = []
    for skill in (fast_list or []) + (deep_list or []):
        key = skill.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(skill)
    return merged


def _blend_reasoning(name, fast_r, deep_r, weights):
    fast_pct = round(weights["fast"] * 100)
    deep_pct = round(weights["deep"] * 100)
    parts = [
        f"Hybrid score blends Fast mode ({fast_pct}% weight, {fast_r['overall_score']}%) "
        f"and Deep mode ({deep_pct}% weight, {deep_r['overall_score']}%)."
    ]
    if fast_r.get("reasoning"):
        parts.append(f"Fast: {fast_r['reasoning']}")
    if deep_r.get("error"):
        parts.append("Deep mode flagged an error for this candidate — deep sub-scores default to 0.")
    elif deep_r.get("reasoning"):
        parts.append(f"Deep: {deep_r['reasoning']}")
    return " ".join(parts)


def combine_results(fast_results: list, deep_results: list, weights: dict = None) -> list:
    """Blend a Fast-mode result list and a Deep-mode result list (same
    contract as scorer.rank_resumes / rag_scorer.rank_resumes_rag — lists
    of per-candidate dicts) into one final ranked shortlist.

    Returns a list of result dicts, sorted best-first, each carrying:
      - overall_score / similarity_score / skill_score / experience_score /
        education_score: the blended (weighted-average) values
      - fast_score / deep_score: the two original overall_scores, kept
        alongside the blend so the UI/CSV can show "how each engine saw it"
      - matched_skills / missing_skills: union of both engines' findings
      - years_experience / education: taken from Deep mode when available
        (an LLM reading the résumé is a better estimator of these than
        regex), falling back to Fast mode's regex-based value otherwise
      - reasoning: a short note citing both engines' scores and reasoning
      - mode: "hybrid"
    """
    weights = weights or DEFAULT_WEIGHTS
    deep_by_file = _index_by_file(deep_results)

    combined = []
    for fast_r in fast_results:
        deep_r = deep_by_file.get(fast_r["file"])
        if deep_r is None:
            # Deep mode didn't return a result for this file at all (rather
            # than an error-flagged zero score) — skip blending and fall
            # back to the Fast-mode result alone rather than silently
            # inventing a Deep score of 0.
            combined.append({**fast_r, "fast_score": fast_r["overall_score"], "deep_score": None,
                              "mode": "hybrid (fast-only — no deep result)"})
            continue

        blended = {
            "name": fast_r["name"],
            "file": fast_r["file"],
            "overall_score": round(
                weights["fast"] * fast_r["overall_score"] + weights["deep"] * deep_r["overall_score"], 1
            ),
            "similarity_score": round(
                weights["fast"] * fast_r["similarity_score"] + weights["deep"] * deep_r["similarity_score"], 1
            ),
            "skill_score": round(
                weights["fast"] * fast_r["skill_score"] + weights["deep"] * deep_r["skill_score"], 1
            ),
            "experience_score": round(
                weights["fast"] * fast_r["experience_score"] + weights["deep"] * deep_r["experience_score"], 1
            ),
            "education_score": round(
                weights["fast"] * fast_r["education_score"] + weights["deep"] * deep_r["education_score"], 1
            ),
            "fast_score": fast_r["overall_score"],
            "deep_score": deep_r["overall_score"],
            "matched_skills": _merge_skill_lists(fast_r.get("matched_skills"), deep_r.get("matched_skills")),
            "missing_skills": _merge_skill_lists(fast_r.get("missing_skills"), deep_r.get("missing_skills")),
            "years_experience": deep_r["years_experience"] if not deep_r.get("error") else fast_r["years_experience"],
            "education": deep_r["education"] if not deep_r.get("error") else fast_r["education"],
            "reasoning": _blend_reasoning(fast_r["name"], fast_r, deep_r, weights),
            "mode": "hybrid",
        }
        if deep_r.get("error"):
            blended["deep_error"] = True
        combined.append(blended)

    combined.sort(key=lambda x: x["overall_score"], reverse=True)
    for i, r in enumerate(combined, start=1):
        r["rank"] = i
    return combined
