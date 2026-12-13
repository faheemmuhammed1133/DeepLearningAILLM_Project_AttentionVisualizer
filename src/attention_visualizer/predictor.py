"""Model loading and local analysis routines used by both CLI and web app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from .model import MAX_LENGTH, OOV_ID, build_models, build_vectorizer, load_vocabulary, tokenize, vectorize


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


class AttentionAnalyzer:
    def __init__(self, artifact_dir: Path = DEFAULT_ARTIFACT_DIR):
        artifact_dir = Path(artifact_dir)
        self.vocabulary = load_vocabulary(artifact_dir / "vocabulary.json")
        self.vectorizer = build_vectorizer(self.vocabulary)
        self.threshold = float(json.loads((artifact_dir / "threshold.json").read_text(encoding="utf-8"))["threshold"])
        self.classifier, self.inspector = build_models(vocabulary_size=len(self.vocabulary))
        weights_path = artifact_dir / "model.weights.h5"
        self.classifier.load_weights(weights_path)
        self.ready = True

    def analyze(self, message: str, inspect_limit: int = 48) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a message before analyzing it.")
        if len(message) > 5000:
            raise ValueError("Messages must be 5,000 characters or fewer.")

        tokens = tokenize(message)
        encoded = vectorize(self.vectorizer, [message])
        logits, scores = self.inspector(encoded, training=False)
        probability = float(tf.math.sigmoid(logits[0, 0]).numpy())
        predicted_spam = probability >= self.threshold
        valid_count = int(np.count_nonzero(encoded[0]))
        visible_count = min(valid_count, inspect_limit)
        visible_tokens = tokens[:visible_count]
        if len(visible_tokens) > MAX_LENGTH:
            visible_tokens = visible_tokens[:MAX_LENGTH]
        visible_count = min(visible_count, MAX_LENGTH)
        attention = scores[0, :, :visible_count, :visible_count].numpy()

        # Mean incoming attention across valid query positions and heads.
        if visible_count:
            received = attention[:, :visible_count, :visible_count].mean(axis=(0, 1))
            received_sum = float(received.sum())
            if received_sum:
                received = received / received_sum
        else:
            received = np.asarray([], dtype=np.float32)

        # Replace one token ID at a time with the vectorizer's OOV ID and compare scores.
        deletion_rows = []
        if valid_count:
            base_ids = encoded[0].copy()
            probes = np.repeat(base_ids[np.newaxis, :], valid_count, axis=0)
            for index in range(valid_count):
                probes[index, index] = OOV_ID
            changed_logits = self.classifier(probes, training=False).numpy().reshape(-1)
            changed_probabilities = 1.0 / (1.0 + np.exp(-changed_logits))
            for index, changed_probability in enumerate(changed_probabilities):
                token = tokens[index] if index < len(tokens) else self.vocabulary[int(base_ids[index])]
                deletion_rows.append(
                    {
                        "index": index,
                        "token": token,
                        "probability_after_mask": round(float(changed_probability), 4),
                        "delta_spam_probability": round(float(changed_probability - probability), 4),
                    }
                )
        deletion_rows.sort(key=lambda row: abs(row["delta_spam_probability"]), reverse=True)

        token_rows = [
            {
                "index": index,
                "token": token,
                "received_attention": round(float(received[index]), 6),
            }
            for index, token in enumerate(visible_tokens)
        ]
        average_by_head = []
        for head in range(attention.shape[0]):
            values = attention[head, :visible_count, :visible_count].mean(axis=0) if visible_count else []
            total = float(np.sum(values)) if visible_count else 0.0
            if total:
                values = values / total
            average_by_head.append([round(float(value), 6) for value in values])

        return {
            "label": "spam-like" if predicted_spam else "ham-like",
            "predicted_spam": predicted_spam,
            "spam_probability": round(probability, 4),
            "confidence": round(max(probability, 1.0 - probability), 4),
            "threshold": round(self.threshold, 4),
            "near_threshold": abs(probability - self.threshold) < 0.10,
            "tokens": token_rows,
            "attention_heads": int(attention.shape[0]),
            "attention_matrix": [
                [
                    [round(float(value), 6) for value in attention[head, query_index, :visible_count]]
                    for query_index in range(visible_count)
                ]
                for head in range(attention.shape[0])
            ],
            "average_attention_by_head": average_by_head,
            "deletion_sensitivity": deletion_rows[:8],
            "truncated_for_display": valid_count > visible_count,
        }
