# Resume Screening Agent

Ranks a folder of resumes against a job description and outputs a scored,
ordered shortlist with reasoning for each candidate — via a CLI, an API,
or a web UI ("The Screening Desk").

```
resume_screener/
├── app.py                   # Flask web app (UI + API)
├── run_cli.py                # Command-line runner (CSV/JSON output, no server)
├── requirements.txt
├── backend/
│   ├── resume_parser.py      # PDF / DOCX / TXT text extraction
│   ├── scorer.py             # Skill/experience/education extraction + scoring (Fast mode)
│   ├── rag_scorer.py         # Retrieval + Groq LLM scoring (Deep mode)
│   ├── hybrid_scorer.py      # Blends Fast + Deep results into one final shortlist (Hybrid mode)
│   └── output.py             # Shared CSV/JSON serialization (used by app.py and run_cli.py)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── sample_data/
│   ├── job_description.txt   # Sample JD (Senior Full Stack Engineer)
│   └── resumes/               # 12 sample resumes (.txt and .docx)
├── tests/
│   └── test_scorer.py        # Unit tests for the Fast-mode scoring engine
└── output/
    ├── ranked_results.csv
    └── ranked_results.json
```

## Running tests

```bash
pytest tests/
```

Covers skill extraction (including word-boundary and case-insensitivity
edge cases), experience/education parsing, JD-requirement inference, and
that `rank_resumes()` sorts and numbers candidates correctly end-to-end.

## Quick start

```bash
pip install -r requirements.txt

# Recommended — Deep mode (this is the actual "agent": retrieval + an LLM
# judging fit and writing the reasoning). Groq's free tier is enough.
export GROQ_API_KEY=gsk_your_key_here        # get one free at console.groq.com
python run_cli.py --jd sample_data/job_description.txt \
                   --resumes sample_data/resumes \
                   --out output --mode deep

# or via the web UI
python app.py
# open http://localhost:5000, paste/upload a JD, drop in resumes,
# pick "Deep" mode, hit "Screen Candidates"
```

No Groq key yet, or want a fully offline run? Drop `--mode deep` (or pick
"Fast" in the UI) — see "Two scoring engines" below for what changes.

Want one final list instead of picking an engine? Use `--mode hybrid` (or
"Hybrid" in the UI) to run both and blend them — see "Hybrid mode" below.

All three paths use the same engine in `backend/`, so output shape is identical.
Everything runs locally — no resume data is sent anywhere external unless
Deep mode is on, in which case only the retrieved excerpts (not full
résumés) go to Groq's API.

---

## Three scoring modes (two engines, one blend)

### Deep mode — RAG + Groq LLM (the agent)
This is the part of the project that satisfies the challenge's own
definition of an "agent" — an LLM actually reads and reasons about each
candidate, rather than the whole thing being keyword statistics. It's a
genuine retrieval-augmented pipeline, not just "paste the resume into a
prompt":

1. **Chunk** — each résumé is split into paragraph-sized chunks.
2. **Retrieve** — the chunks most relevant to the JD are found with
   TF-IDF + cosine similarity (same technique as Fast mode, used here as
   the retrieval step instead of the final score).
3. **Generate** — only those retrieved chunks (not the whole résumé) are
   sent to a Groq-hosted LLM (`llama-3.3-70b-versatile` by default) with a
   strict JSON schema, asking it to score skills/experience/education fit
   and explain its reasoning.

This catches things pure keyword matching can't — synonyms ("led a squad
of 5 engineers" ≈ leadership), implied seniority, and skills described
differently than the JD's exact wording — at the cost of needing an API
key and being slower/not free.

Resumes are scored in parallel (4 at a time) to keep a batch of 10+ from
being painfully slow, and a failed call for one candidate doesn't stop the
rest of the batch — it shows up as a flagged, zero-score result instead.

### Fast mode — offline fallback
TF-IDF + rule-based extraction, no LLM call at all — described in full
under "Scoring methodology" below. No API key, no internet call, no cost.
Useful when you don't have (or don't want to spend) a Groq key, or want a
fully reproducible/auditable score with no model variance. This is *not*
the agentic part of the project — it's the classical-NLP baseline Deep
mode is compared against.

### Hybrid mode — one final list from both engines
Rather than making you choose one lens or the other, Hybrid mode runs
**both** Fast and Deep on the same résumé set and blends them into a
single ranked shortlist (`backend/hybrid_scorer.py`):

- `overall_score` and each sub-score (`similarity`, `skills`, `experience`,
  `education`) become a 50/50 weighted average of the two engines' scores
  for that candidate. Fast and Deep don't always agree — a résumé using
  different words for the same skill scores lower on Fast than Deep, for
  instance — so blending keeps either engine's blind spot from being the
  whole story.
- `matched_skills` / `missing_skills` are the **union** of what each
  engine found, so a skill either one of them caught shows up.
- `years_experience` / `education` are taken from Deep mode (an LLM
  reading the résumé is a better estimator than the regex fallback), and
  fall back to Fast mode's value if Deep errored for that candidate.
- The original `fast_score` and `deep_score` are kept on every result
  (visible in the UI under each candidate, and as their own CSV/JSON
  columns) so you can still see how each engine individually rated
  someone, not just the blended number.
- Needs a Groq API key, same as Deep mode — Hybrid still calls Groq once
  per résumé under the hood.

This is the slowest and (with a Groq key) most complete of the three
modes: it does the Fast pass locally, then the Deep pass over Groq, then
blends — so treat it as the "final answer" mode once you've got a key set
up, and Fast/Deep individually as the quick or fully-offline options.

---

## Scoring methodology

*(This section describes **Fast mode**. Deep mode's approach is described
above, under "Two scoring engines".)*

Every resume gets one **overall score (0–100)**, built from four weighted
signals. The weights were chosen so that *what a candidate can actually do*
(skills + demonstrated similarity to the role) outweighs *proxies for
seniority* (years, degree), which are directional but noisy on their own.

| Signal | Weight | How it's computed |
|---|---|---|
| **Text similarity** | 45% | TF‑IDF vectorization (1‑ and 2‑grams, English stop‑words removed) of the JD and every résumé, scored with cosine similarity. This captures overall topical closeness — phrasing, domain vocabulary, responsibilities — beyond an exact skill list. |
| **Skill overlap** | 35% | A ~130‑term skills taxonomy (`backend/scorer.py: SKILLS_DB`) is matched by word/phrase boundary against both the JD and the résumé. Score = `(skills in both) / (skills in JD)`. The reasoning field lists which JD skills were matched and which were missing. |
| **Experience** | 10% | Years of experience are extracted from explicit phrases ("7 years of experience"), falling back to the span between the earliest and latest year mentioned. This is compared against a minimum implied by the JD (either an explicit "X+ years" in the JD, or a default of 3). Score is capped at 100% once the candidate meets or exceeds that bar — extra years don't keep adding points, since this agent is meant to find *qualified* candidates, not just the most tenured ones. |
| **Education** | 10% | A simple hierarchy (PhD > Master's > Bachelor's > Associate/Diploma > High school) is matched by keyword against both JD and résumé. Meeting or exceeding the JD's implied requirement scores 100%; having *some* post‑secondary credential below that bar scores partial credit rather than zero, since many strong candidates are self‑taught or have non‑traditional paths. |

**Final score** = `0.45·similarity + 0.35·skills + 0.10·experience + 0.10·education`,
scaled to 0–100 and rounded to one decimal.

**A note on score range:** on the sample data in this repo, the top-ranked
Fast-mode candidate scores ~53%, not 90%+. This is intentional, not a bug —
TF-IDF similarity between a short JD and a full résumé is rarely high even
for a great match, since résumés contain lots of text (dates, formatting,
unrelated jobs) that isn't in the JD. A tool that scored every plausible
candidate 85-95% would be giving no real signal about who's actually
better. The 13%-to-53% spread across the 12 sample résumés (see
`output/ranked_results.json`) is the useful part — it separates strong,
partial, and weak matches clearly, which is what a shortlist needs.

### Why this mix, and its limits

- TF‑IDF was chosen over an embedding/LLM‑similarity approach so the tool
  runs fully offline with no API costs or external calls, and so scores are
  reproducible and easy to audit line-by-line. The tradeoff: it's a
  bag-of-words method, so it can't tell a strong synonym or a differently‑
  phrased equivalent skill is actually a match — the skills taxonomy is
  there specifically to cover the most important gap this leaves.
- The skills taxonomy is a fixed, hand‑curated list. It will not catch a
  skill it doesn't know about — this is the single biggest place to extend
  the tool for a new domain (adding a taxonomy for legal, sales, or
  clinical roles would need new terms in `SKILLS_DB`).
- Experience and education are extracted with regular expressions over raw
  text, not a structured resume parser, so heavily stylized resumes
  (heavy graphics, columns, tables-as-images) may under-report. PDFs with
  scanned/image-only text (no embedded text layer) won't extract at all —
  this tool doesn't do OCR.
- The weights (45/35/10/10) are a reasonable starting point, not a
  universal truth — they live as constants at the top of `scorer.py`
  (`WEIGHTS`) and are meant to be tuned per role: for a very junior role,
  lowering the experience/education floor effect, or for a niche technical
  role, increasing the skills weight, would both be one-line changes.

### Output format

Both the CLI and the web UI's download buttons produce the same shape:
one row/object per candidate with `rank`, `overall_score`, the four
sub-scores, `matched_skills`, `missing_skills`, `years_experience`,
`education`, and a plain-language `reasoning` string — so the ranked list
is explainable, not just a number.
