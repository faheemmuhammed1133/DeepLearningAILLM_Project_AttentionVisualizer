"""Create standalone report charts from the saved training and evaluation JSON."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    report_dir = PROJECT_ROOT / "reports"
    metrics = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((PROJECT_ROOT / "artifacts" / "training_history.json").read_text(encoding="utf-8"))
    values = metrics["model"]["held_out_test"]["confusion_matrix"]
    matrix = np.asarray(
        [
            [values["true_ham_pred_ham"], values["true_ham_pred_spam"]],
            [values["true_spam_pred_ham"], values["true_spam_pred_spam"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted ham", "Predicted spam"])
    ax.set_yticks([0, 1], labels=["Actual ham", "Actual spam"])
    ax.set_title("Held-out test confusion matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{matrix[row, col]:,}", ha="center", va="center", color="#14233b", fontsize=13)
    fig.colorbar(image, ax=ax, shrink=0.82)
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(history.get("loss", []), label="Training")
    axes[0].plot(history.get("val_loss", []), label="Validation")
    axes[0].set_title("Binary cross-entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(frameon=False)
    axes[1].plot(history.get("accuracy", []), label="Training")
    axes[1].plot(history.get("val_accuracy", []), label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(report_dir / "training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix and training curves in {report_dir}.")


if __name__ == "__main__":
    main()
