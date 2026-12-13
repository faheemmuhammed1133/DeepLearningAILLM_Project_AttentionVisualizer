"""Local Flask UI for message risk scoring and attention inspection."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from flask import Flask, jsonify, render_template, request

from attention_visualizer.llm import create_analyst_note, llm_is_configured
from attention_visualizer.predictor import AttentionAnalyzer


app = Flask(__name__)
analyzer: AttentionAnalyzer | None = None
metrics_path = PROJECT_ROOT / "reports" / "metrics.json"


def get_analyzer() -> AttentionAnalyzer:
    global analyzer
    if analyzer is None:
        analyzer = AttentionAnalyzer(PROJECT_ROOT / "artifacts")
    return analyzer


@app.get("/")
def index():
    demo_cases = json.loads((PROJECT_ROOT / "evaluation" / "test_cases.json").read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    return render_template(
        "index.html",
        llm_enabled=llm_is_configured(),
        llm_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        demo_cases=demo_cases,
        metrics=metrics,
    )


@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")
    try:
        result = get_analyzer().analyze(message)
        if payload.get("llm_note"):
            result["analyst_note"] = create_analyst_note(result)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502
    except FileNotFoundError:
        return jsonify({"error": "Model artifacts are missing. Run python scripts/train.py first."}), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
