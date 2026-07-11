"""
rag_scorer.py
"Deep" scoring mode: Retrieval-Augmented Generation using Groq's LLM API.

How it works, per resume:
  1. CHUNK   the resume into paragraph-sized pieces.
  2. RETRIEVE the chunks most relevant to the JD using TF-IDF + cosine
     similarity (fast, offline, no embedding model download needed).
  3. GENERATE a structured assessment by sending the JD + only the
     retrieved chunks (not the whole resume) to a Groq-hosted LLM, which
     returns matched/missing skills, sub-scores, and a written reasoning.

This keeps the prompt small (cheaper, faster, less hallucination surface)
while still letting an LLM judge things TF-IDF alone can't: synonyms,
seniority signals, implied skills, etc.

Requires a Groq API key (free tier available at https://console.groq.com).
Set it via the GROQ_API_KEY environment variable, or pass one in from the
web UI / CLI for a single run.
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
TOP_K_CHUNKS = 6
MAX_WORKERS = 2  # kept conservative: Groq's free tier has a low requests-per-minute
                  # cap, and 4 simultaneous calls on a 10+ resume batch was tripping
                  # it in practice, which then looked like a stuck retry loop.

SYSTEM_PROMPT = """You are an expert technical recruiter screening resumes against a job description.
You will be given a job description and the most relevant excerpts retrieved from one candidate's
resume (not the full resume — only the parts most related to this job).

Respond with ONLY a single JSON object, no markdown fences, no commentary, matching exactly this schema:

{
  "overall_score": <number 0-100, holistic fit for this specific role>,
  "skill_score": <number 0-100, how well their skills match what the JD asks for>,
  "experience_score": <number 0-100, how their experience level matches what the JD implies is needed>,
  "education_score": <number 0-100, how their education matches what the JD implies is needed>,
  "matched_skills": [<short strings, skills/technologies clearly evidenced in the excerpts that the JD wants>],
  "missing_skills": [<short strings, skills/technologies the JD wants with no evidence in the excerpts>],
  "years_experience": <number, best estimate from the excerpts, 0 if unclear>,
  "education": "<short string like \\"Bachelor's degree\\" or \\"Not specified\\">",
  "reasoning": "<2-4 sentences, written for a hiring manager, explaining the score honestly>"
}

Be conservative and evidence-based: only mark a skill "matched" if the excerpts clearly support it.
Do not invent experience or credentials that are not stated or strongly implied."""


def chunk_resume(text: str, target_len: int = 450) -> list:
    """Split resume text into paragraph-ish chunks, merging short lines
    together up to roughly target_len characters each."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(raw_blocks) <= 1:
        raw_blocks = [b.strip() for b in text.split("\n") if b.strip()]

    chunks, buf = [], ""
    for block in raw_blocks:
        if len(buf) + len(block) + 1 <= target_len:
            buf = f"{buf}\n{block}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = block
    if buf:
        chunks.append(buf)
    return chunks or [text[:target_len]]


def retrieve_relevant_chunks(jd_text: str, chunks: list, top_k: int = TOP_K_CHUNKS):
    """Returns (chunks to send to the LLM, average JD-relevance similarity
    of those chunks). Always computes a real similarity score — even when
    every chunk fits under top_k and none get filtered out — so a small
    resume with few chunks doesn't get mislabeled as a "100% similarity"
    match just because nothing was dropped."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform([jd_text] + chunks)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    if len(chunks) <= top_k:
        avg_sim = float(sims.mean()) if len(sims) else 0.0
        return chunks, avg_sim

    ranked_idx = sims.argsort()[::-1][:top_k]
    ranked_idx.sort()  # keep original resume order for readability
    avg_sim = float(sims[ranked_idx].mean()) if len(ranked_idx) else 0.0
    return [chunks[i] for i in ranked_idx], avg_sim


def call_groq(jd_text: str, candidate_name: str, context: str, api_key: str,
              model: str = DEFAULT_MODEL, max_retries: int = 3) -> dict:
    user_prompt = (
        f"JOB DESCRIPTION:\n{jd_text}\n\n"
        f"CANDIDATE: {candidate_name}\n\n"
        f"MOST RELEVANT RESUME EXCERPTS (retrieved via search against the JD):\n{context}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
        except requests.RequestException as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Network error calling Groq after {max_retries + 1} attempts: {e}"
                ) from e
            time.sleep(1.5 * (attempt + 1))
            continue

        if resp.status_code == 401:
            # Bad key — retrying won't help, fail fast with a clear message.
            raise RuntimeError("Groq rejected the API key (401 Unauthorized). Check GROQ_API_KEY.")

        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == max_retries:
                reason = "rate limited (429)" if resp.status_code == 429 else f"server error ({resp.status_code})"
                raise RuntimeError(
                    f"Groq was {reason} on every attempt for '{candidate_name}' "
                    f"({max_retries + 1} tries). If this happens on most/all candidates, "
                    f"you're likely hitting the free-tier requests-per-minute limit — try "
                    f"again in a minute, or lower MAX_WORKERS in rag_scorer.py."
                )
            # Respect Retry-After if Groq sends one; otherwise back off with jitter.
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else (2.0 * (attempt + 1))
            time.sleep(wait)
            continue

        try:
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
            return json.loads(content)
        except (requests.RequestException, json.JSONDecodeError, KeyError, IndexError) as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Groq response for '{candidate_name}' couldn't be parsed after "
                    f"{max_retries + 1} attempts: {e}"
                ) from e
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Groq call for '{candidate_name}' failed for an unknown reason.")  # unreachable


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def score_one_resume(jd_text, resume, api_key, model):
    chunks = chunk_resume(resume["text"])
    top_chunks, retrieval_score = retrieve_relevant_chunks(jd_text, chunks)
    context = "\n---\n".join(top_chunks)

    llm_out = call_groq(jd_text, resume["name"], context, api_key, model)

    return {
        "name": resume["name"],
        "file": resume["path"],
        "overall_score": round(_safe_float(llm_out.get("overall_score")), 1),
        "similarity_score": round(retrieval_score * 100, 1),
        "skill_score": round(_safe_float(llm_out.get("skill_score")), 1),
        "experience_score": round(_safe_float(llm_out.get("experience_score")), 1),
        "education_score": round(_safe_float(llm_out.get("education_score")), 1),
        "matched_skills": list(llm_out.get("matched_skills") or [])[:20],
        "missing_skills": list(llm_out.get("missing_skills") or [])[:20],
        "years_experience": round(_safe_float(llm_out.get("years_experience")), 1),
        "education": llm_out.get("education") or "Not specified",
        "reasoning": llm_out.get("reasoning") or "",
        "mode": "deep",
    }


def rank_resumes_rag(jd_text: str, resumes: list, api_key: str, model: str = DEFAULT_MODEL):
    """Same contract as scorer.rank_resumes: returns a list of result dicts
    with a 'rank' key, best match first. Resumes are scored with limited
    parallelism (see MAX_WORKERS); a resume whose LLM call fails is still
    included, flagged with an error, so the whole batch doesn't fail
    because of one bad response."""
    results = [None] * len(resumes)
    errors = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for i, r in enumerate(resumes):
            futures[pool.submit(score_one_resume, jd_text, r, api_key, model)] = i
            time.sleep(0.15)  # small stagger so a big batch doesn't burst all at once
        for future in as_completed(futures):
            i = futures[future]
            r = resumes[i]
            try:
                results[i] = future.result()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{r['name']}: {e}")
                results[i] = {
                    "name": r["name"], "file": r["path"], "overall_score": 0.0,
                    "similarity_score": 0.0, "skill_score": 0.0, "experience_score": 0.0,
                    "education_score": 0.0, "matched_skills": [], "missing_skills": [],
                    "years_experience": 0.0, "education": "Error",
                    "reasoning": f"Scoring failed: {e}", "mode": "deep", "error": True,
                }

    results = [r for r in results if r is not None]
    results.sort(key=lambda x: x["overall_score"], reverse=True)
    for i, r in enumerate(results, start=1):
        r["rank"] = i
    return results, errors
