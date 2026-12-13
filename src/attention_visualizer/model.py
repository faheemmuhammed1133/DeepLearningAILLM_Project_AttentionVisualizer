"""Compact Keras Transformer encoder with inspection outputs for SMS text."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


MAX_TOKENS = 12_000
MAX_LENGTH = 72
EMBED_DIM = 64
NUM_HEADS = 2
FF_DIM = 128
DROPOUT = 0.15
OOV_ID = 1

TOKEN_PATTERN = re.compile(r"[\w]+(?:['’][\w]+)?|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split messages into words and punctuation so positions can be inspected."""
    return TOKEN_PATTERN.findall(text)


def normalize_message(text: str) -> str:
    return " ".join(token.lower() for token in tokenize(text))


def build_vectorizer(vocabulary: list[str] | None = None) -> tf.keras.layers.TextVectorization:
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=MAX_LENGTH,
        standardize=None,
        split="whitespace",
    )
    if vocabulary:
        vectorizer.set_vocabulary(vocabulary[2:])
    return vectorizer


def vectorize(vectorizer: tf.keras.layers.TextVectorization, texts: list[str]) -> np.ndarray:
    normalized = np.asarray([normalize_message(text) for text in texts], dtype=object)
    return vectorizer(normalized).numpy()


class TokenPositionEmbedding(tf.keras.layers.Layer):
    def __init__(self, vocabulary_size: int, max_length: int, embed_dim: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.token_embedding = tf.keras.layers.Embedding(vocabulary_size, embed_dim, mask_zero=True)
        self.position_embedding = tf.keras.layers.Embedding(max_length, embed_dim)

    def call(self, token_ids: tf.Tensor) -> tf.Tensor:
        positions = tf.range(start=0, limit=tf.shape(token_ids)[-1], delta=1)
        return self.token_embedding(token_ids) + self.position_embedding(positions)


class TokenMask(tf.keras.layers.Layer):
    def call(self, token_ids: tf.Tensor) -> tf.Tensor:
        return tf.not_equal(token_ids, 0)


class TransformerEncoderBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float, **kwargs: Any):
        super().__init__(**kwargs)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout,
            name="self_attention",
        )
        self.feed_forward = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(ff_dim, activation="gelu"),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(embed_dim),
            ],
            name="feed_forward",
        )
        self.norm_attention = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm_feed_forward = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout_attention = tf.keras.layers.Dropout(dropout)
        self.dropout_feed_forward = tf.keras.layers.Dropout(dropout)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor], training: bool | None = None):
        hidden, valid_tokens = inputs
        key_mask = tf.expand_dims(valid_tokens, axis=1)
        attention_output, attention_scores = self.attention(
            query=hidden,
            value=hidden,
            key=hidden,
            attention_mask=key_mask,
            return_attention_scores=True,
            training=training,
        )
        hidden = self.norm_attention(hidden + self.dropout_attention(attention_output, training=training))
        feed_forward_output = self.feed_forward(hidden, training=training)
        hidden = self.norm_feed_forward(hidden + self.dropout_feed_forward(feed_forward_output, training=training))
        return hidden, attention_scores


class MaskedAveragePooling(tf.keras.layers.Layer):
    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        hidden, valid_tokens = inputs
        mask = tf.cast(tf.expand_dims(valid_tokens, axis=-1), hidden.dtype)
        return tf.reduce_sum(hidden * mask, axis=1) / tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)


def build_models(vocabulary_size: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Return a classifier and a shared-weight inspection model."""
    tokens = tf.keras.Input(shape=(MAX_LENGTH,), dtype="int64", name="token_ids")
    valid_tokens = TokenMask(name="token_mask")(tokens)
    hidden = TokenPositionEmbedding(vocabulary_size, MAX_LENGTH, EMBED_DIM, name="token_position_embedding")(tokens)
    hidden, attention_scores = TransformerEncoderBlock(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout=DROPOUT,
        name="transformer_encoder",
    )((hidden, valid_tokens))
    pooled = MaskedAveragePooling(name="masked_average_pooling")((hidden, valid_tokens))
    pooled = tf.keras.layers.Dropout(DROPOUT, name="classifier_dropout")(pooled)
    logits = tf.keras.layers.Dense(1, name="spam_logit")(pooled)
    classifier = tf.keras.Model(tokens, logits, name="sms_attention_classifier")
    inspector = tf.keras.Model(tokens, [logits, attention_scores], name="sms_attention_inspector")
    return classifier, inspector


def save_vocabulary(path: Path, vocabulary: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocabulary, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocabulary(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))
