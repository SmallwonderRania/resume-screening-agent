"""
output.py
Shared result-serialization logic so app.py (Flask) and run_cli.py don't
each maintain their own copy of the CSV/JSON field list and formatting.
"""
import csv
import io
import json

CSV_FIELDS = [
    "rank", "name", "file", "mode", "overall_score", "fast_score", "deep_score",
    "similarity_score", "skill_score", "experience_score", "education_score",
    "years_experience", "education", "matched_skills", "missing_skills",
    "reasoning",
]


def _flatten(result: dict) -> dict:
    """Copy a result dict, turning list fields into semicolon-joined strings
    so they survive a round trip through CSV."""
    row = dict(result)
    row["matched_skills"] = "; ".join(row.get("matched_skills") or [])
    row["missing_skills"] = "; ".join(row.get("missing_skills") or [])
    return row


def results_to_csv_string(results: list) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for r in results:
        writer.writerow(_flatten(r))
    return buf.getvalue()


def write_csv(results: list, out_path: str) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write(results_to_csv_string(results))


def write_json(results: list, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def results_to_json_string(results: list) -> str:
    return json.dumps(results, indent=2)
