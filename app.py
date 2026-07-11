"""
app.py — Flask backend for the Resume Screening Agent web UI.

Run with:  python app.py
Then open: http://localhost:5000
"""
import io
import json
import os
import sys
import tempfile

from flask import Flask, request, jsonify, render_template, send_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from resume_parser import load_resume_text, guess_candidate_name  # noqa: E402
from scorer import rank_resumes  # noqa: E402
from rag_scorer import rank_resumes_rag, DEFAULT_MODEL as GROQ_DEFAULT_MODEL  # noqa: E402
from hybrid_scorer import combine_results  # noqa: E402
from output import results_to_csv_string, results_to_json_string  # noqa: E402

app = Flask(__name__, template_folder="frontend", static_folder="frontend", static_url_path="")

SUPPORTED_EXTS = (".pdf", ".docx", ".txt")
_LAST_RESULTS = {"jd_name": None, "results": []}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/screen", methods=["POST"])
def screen():
    jd_text = request.form.get("jd_text", "").strip()
    jd_file = request.files.get("jd_file")
    if jd_file and jd_file.filename:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(jd_file.filename)[1]) as tmp:
            jd_file.save(tmp.name)
            jd_text = load_resume_text(tmp.name)
        os.unlink(tmp.name)

    if not jd_text:
        return jsonify({"error": "Please provide a job description (paste text or upload a file)."}), 400

    files = request.files.getlist("resumes")
    if not files:
        return jsonify({"error": "Please upload at least one resume."}), 400

    resumes = []
    skipped = []
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in SUPPORTED_EXTS:
            skipped.append(f.filename)
            continue
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            f.save(tmp.name)
            try:
                text = load_resume_text(tmp.name)
            except Exception as e:
                skipped.append(f"{f.filename} ({e})")
                os.unlink(tmp.name)
                continue
        os.unlink(tmp.name)
        if not text.strip():
            skipped.append(f"{f.filename} (no extractable text)")
            continue
        name = guess_candidate_name(f.filename, text)
        resumes.append({"name": name, "path": f.filename, "text": text})

    if not resumes:
        return jsonify({"error": "None of the uploaded files could be parsed.", "skipped": skipped}), 400

    mode = request.form.get("mode", "fast")
    if mode in ("deep", "hybrid"):
        api_key = request.form.get("groq_api_key", "").strip() or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            need = "Deep mode" if mode == "deep" else "Hybrid mode"
            return jsonify({
                "error": f"{need} needs a Groq API key. Paste one in, or set the GROQ_API_KEY "
                         "environment variable before starting the server. Get a free key at "
                         "console.groq.com."
            }), 400

    if mode == "deep":
        try:
            results, errors = rank_resumes_rag(jd_text, resumes, api_key, GROQ_DEFAULT_MODEL)
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": f"Groq request failed: {e}"}), 502
        if errors:
            skipped.extend([f"(deep mode error) {e}" for e in errors])
    elif mode == "hybrid":
        # Fast mode is local/instant, so run it first and let a Deep-mode
        # failure still surface a clear error rather than half-finishing.
        fast_results = rank_resumes(jd_text, resumes)
        try:
            deep_results, errors = rank_resumes_rag(jd_text, resumes, api_key, GROQ_DEFAULT_MODEL)
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": f"Groq request failed (needed for Hybrid mode): {e}"}), 502
        if errors:
            skipped.extend([f"(deep mode error) {e}" for e in errors])
        results = combine_results(fast_results, deep_results)
    else:
        results = rank_resumes(jd_text, resumes)

    _LAST_RESULTS["results"] = results
    _LAST_RESULTS["jd_name"] = jd_file.filename if jd_file and jd_file.filename else "pasted-jd"

    return jsonify({"results": results, "skipped": skipped, "count": len(resumes), "mode": mode})


@app.route("/api/download/<fmt>")
def download(fmt):
    results = _LAST_RESULTS["results"]
    if not results:
        return jsonify({"error": "No results to download yet. Run a screening first."}), 400

    if fmt == "json":
        buf = io.BytesIO(results_to_json_string(results).encode("utf-8"))
        return send_file(buf, mimetype="application/json", as_attachment=True,
                          download_name="ranked_results.json")

    if fmt == "csv":
        buf = io.BytesIO(results_to_csv_string(results).encode("utf-8"))
        return send_file(buf, mimetype="text/csv", as_attachment=True,
                          download_name="ranked_results.csv")

    return jsonify({"error": "Unknown format"}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Resume Screening Agent running at http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
