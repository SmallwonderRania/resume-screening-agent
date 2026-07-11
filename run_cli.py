"""
run_cli.py
Command-line entry point for the Resume Screening Agent.

Usage:
    python run_cli.py --jd sample_data/job_description.txt \
                       --resumes sample_data/resumes \
                       --out output
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from resume_parser import load_resume_text, guess_candidate_name  # noqa: E402
from scorer import rank_resumes  # noqa: E402
from rag_scorer import rank_resumes_rag, DEFAULT_MODEL as GROQ_DEFAULT_MODEL  # noqa: E402
from hybrid_scorer import combine_results  # noqa: E402
from output import write_csv, write_json  # noqa: E402

SUPPORTED_EXTS = (".pdf", ".docx", ".txt")


def load_resumes_from_dir(folder: str):
    resumes = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(SUPPORTED_EXTS):
            continue
        path = os.path.join(folder, fname)
        text = load_resume_text(path)
        name = guess_candidate_name(path, text)
        resumes.append({"name": name, "path": fname, "text": text})
    return resumes


def main():
    ap = argparse.ArgumentParser(description="Resume Screening Agent")
    ap.add_argument("--jd", required=True, help="Path to job description text file")
    ap.add_argument("--resumes", required=True, help="Folder of resumes (PDF/DOCX/TXT)")
    ap.add_argument("--out", default="output", help="Output folder for CSV/JSON")
    ap.add_argument("--mode", choices=["fast", "deep", "hybrid"], default="fast",
                     help="fast = offline TF-IDF/rules (default). deep = RAG + Groq LLM. "
                          "hybrid = runs both and blends them into one final ranked list.")
    ap.add_argument("--groq-key", default=os.environ.get("GROQ_API_KEY", ""),
                     help="Groq API key (or set GROQ_API_KEY env var). Required for --mode deep.")
    ap.add_argument("--groq-model", default=GROQ_DEFAULT_MODEL, help="Groq model name for deep mode.")
    args = ap.parse_args()

    jd_text = load_resume_text(args.jd) if args.jd.lower().endswith((".pdf", ".docx")) \
        else open(args.jd, encoding="utf-8").read()

    resumes = load_resumes_from_dir(args.resumes)
    if len(resumes) < 1:
        print(f"No supported resumes found in {args.resumes}")
        sys.exit(1)

    if args.mode in ("deep", "hybrid") and not args.groq_key:
        print(f"{args.mode.capitalize()} mode needs a Groq API key: pass --groq-key or set GROQ_API_KEY.")
        sys.exit(1)

    if args.mode == "deep":
        results, errors = rank_resumes_rag(jd_text, resumes, args.groq_key, args.groq_model)
        if errors:
            print("Warnings:")
            for e in errors:
                print(f"  - {e}")
    elif args.mode == "hybrid":
        print("Running Fast pass...")
        fast_results = rank_resumes(jd_text, resumes)
        print("Running Deep pass (Groq)...")
        deep_results, errors = rank_resumes_rag(jd_text, resumes, args.groq_key, args.groq_model)
        if errors:
            print("Warnings:")
            for e in errors:
                print(f"  - {e}")
        results = combine_results(fast_results, deep_results)
    else:
        results = rank_resumes(jd_text, resumes)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "ranked_results.csv")
    json_path = os.path.join(args.out, "ranked_results.json")
    write_csv(results, csv_path)
    write_json(results, json_path)

    print(f"Screened {len(resumes)} resumes against JD: {args.jd}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print("\nTop 5:")
    for r in results[:5]:
        print(f"  #{r['rank']}  {r['overall_score']:>5}%  {r['name']}")


if __name__ == "__main__":
    main()
