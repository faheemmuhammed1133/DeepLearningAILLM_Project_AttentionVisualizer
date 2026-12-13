"""Run the five required, curated demonstration cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from attention_visualizer.predictor import AttentionAnalyzer


def main() -> None:
    cases = json.loads((PROJECT_ROOT / "evaluation" / "test_cases.json").read_text(encoding="utf-8"))
    analyzer = AttentionAnalyzer(PROJECT_ROOT / "artifacts")
    results = []
    for case in cases:
        output = analyzer.analyze(case["message"])
        results.append(
            {
                "id": case["id"],
                "purpose": case["purpose"],
                "expected": case["expected"],
                "predicted": output["label"],
                "spam_probability": output["spam_probability"],
                "pass": output["label"] == case["expected"],
            }
        )
    destination = PROJECT_ROOT / "reports" / "demonstration_cases.json"
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nPassed {sum(row['pass'] for row in results)} of {len(results)} demonstration cases; saved {destination}.")


if __name__ == "__main__":
    main()
