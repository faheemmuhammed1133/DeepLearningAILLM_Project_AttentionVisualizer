"""Train, tune and evaluate the Attention Visualizer model."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)

from attention_visualizer.data import SEED, load_sms_dataset, stratified_split
from attention_visualizer.model import MAX_LENGTH, MAX_TOKENS, build_models, build_vectorizer, normalize_message, save_vocabulary, vectorize

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def choose_threshold(y_true: list[int], probabilities: np.ndarray) -> tuple[float, dict]:
    candidates = np.linspace(0.10, 0.90, 81)
    rows = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        rows.append(
            (
                float(f1_score(y_true, predictions, zero_division=0)),
                float(recall_score(y_true, predictions, zero_division=0)),
                float(threshold),
                float(precision_score(y_true, predictions, zero_division=0)),
            )
        )
    best = max(rows, key=lambda row: (row[0], row[1], -row[2]))
    return best[2], {"validation_f1": best[0], "validation_recall": best[1], "validation_precision": best[3]}


def metrics_for(y_true, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in matrix.ravel()]
    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision_spam": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall_spam": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1_spam": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "specificity_ham": round(float(tn / max(tn + fp, 1)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc_average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "confusion_matrix": {"true_ham_pred_ham": tn, "true_ham_pred_spam": fp, "true_spam_pred_ham": fn, "true_spam_pred_spam": tp},
        "classification_report": classification_report(
            y_true, predictions, target_names=["ham-like", "spam-like"], output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit("Dataset not found. Run: python scripts/download_dataset.py")
    set_seed()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    messages, labels, dataset_counts = load_sms_dataset(DATA_PATH)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = stratified_split(messages, labels)

    vectorizer = build_vectorizer()
    vectorizer.adapt(np.asarray([normalize_message(message) for message in x_train], dtype=object))
    vocabulary = vectorizer.get_vocabulary()
    x_train_ids = vectorize(vectorizer, x_train)
    x_val_ids = vectorize(vectorizer, x_val)
    x_test_ids = vectorize(vectorizer, x_test)

    classifier, _ = build_models(vocabulary_size=len(vocabulary))
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.BinaryAccuracy(threshold=0.0, name="accuracy")],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True, min_delta=0.001
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=1, min_lr=0.0001, verbose=1
    )
    positives = max(sum(y_train), 1)
    negatives = len(y_train) - positives
    class_weight = {0: 1.0, 1: max(1.0, negatives / positives)}
    history = classifier.fit(
        x_train_ids,
        np.asarray(y_train, dtype=np.float32).reshape(-1, 1),
        validation_data=(x_val_ids, np.asarray(y_val, dtype=np.float32).reshape(-1, 1)),
        epochs=10,
        batch_size=64,
        class_weight=class_weight,
        callbacks=[early_stopping, reduce_lr],
        verbose=2,
    )
    print("Model training complete; selecting the validation threshold.", flush=True)

    val_logits = classifier(x_val_ids, training=False).numpy().reshape(-1)
    val_probabilities = 1.0 / (1.0 + np.exp(-val_logits))
    threshold, threshold_tuning = choose_threshold(y_val, val_probabilities)
    test_logits = classifier(x_test_ids, training=False).numpy().reshape(-1)
    test_probabilities = 1.0 / (1.0 + np.exp(-test_logits))
    transformer_metrics = metrics_for(y_test, test_probabilities, threshold)
    print("Transformer metrics complete; fitting TF-IDF baseline.", flush=True)

    tfidf = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    train_sparse = tfidf.fit_transform(x_train)
    val_sparse = tfidf.transform(x_val)
    test_sparse = tfidf.transform(x_test)
    baseline = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    baseline.fit(train_sparse, y_train)
    baseline_val_probabilities = baseline.predict_proba(val_sparse)[:, 1]
    baseline_threshold, baseline_tuning = choose_threshold(y_val, baseline_val_probabilities)
    baseline_test_probabilities = baseline.predict_proba(test_sparse)[:, 1]
    baseline_metrics = metrics_for(y_test, baseline_test_probabilities, baseline_threshold)
    print("Baseline metrics complete; saving artifacts.", flush=True)

    classifier.save_weights(ARTIFACT_DIR / "model.weights.h5")
    save_vocabulary(ARTIFACT_DIR / "vocabulary.json", vocabulary)
    (ARTIFACT_DIR / "threshold.json").write_text(json.dumps({"threshold": threshold}, indent=2), encoding="utf-8")
    history_values = {key: [float(value) for value in values] for key, values in history.history.items()}
    (ARTIFACT_DIR / "training_history.json").write_text(json.dumps(history_values, indent=2), encoding="utf-8")
    class_counts = {
        "ham": sum(1 for label in labels if label == 0),
        "spam": sum(1 for label in labels if label == 1),
    }
    results = {
        "dataset": {
            **dataset_counts,
            "unique_label_counts": class_counts,
            "split_counts": {"train": len(x_train), "validation": len(x_val), "test": len(x_test)},
            "split_seed": SEED,
            "duplicate_policy": "Exact duplicate messages were removed before splitting to prevent identical text from crossing splits.",
            "license": "CC BY 4.0",
            "doi": "10.24432/C5CC84",
        },
        "model": {
            "architecture": "One-block Transformer encoder with 2 self-attention heads, 64-dimensional embeddings, 128-unit feed-forward layer and masked mean pooling.",
            "max_tokens": MAX_TOKENS,
            "max_length": MAX_LENGTH,
            "vocabulary_size": len(vocabulary),
            "epochs_run": len(history_values.get("loss", [])),
            "class_weight": {str(key): round(value, 4) for key, value in class_weight.items()},
            "decision_threshold": round(threshold, 4),
            "threshold_tuning_on_validation": threshold_tuning,
            "held_out_test": transformer_metrics,
        },
        "baseline": {
            "architecture": "Word and bigram TF-IDF with balanced logistic regression.",
            "decision_threshold": round(baseline_threshold, 4),
            "threshold_tuning_on_validation": baseline_tuning,
            "held_out_test": baseline_metrics,
        },
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({
        "rows": dataset_counts,
        "splits": results["dataset"]["split_counts"],
        "threshold": results["model"]["decision_threshold"],
        "transformer_test": {k: v for k, v in transformer_metrics.items() if k not in {"classification_report", "confusion_matrix"}},
        "tfidf_baseline_test": {k: v for k, v in baseline_metrics.items() if k not in {"classification_report", "confusion_matrix"}},
    }, indent=2))
    print(f"\nSaved trained weights and metrics to {ARTIFACT_DIR} and {REPORT_DIR}.")


if __name__ == "__main__":
    main()
