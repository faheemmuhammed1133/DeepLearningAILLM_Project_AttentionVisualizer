"""Dataset loading, deduplication and deterministic stratified splits."""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split


SEED = 42


def load_sms_dataset(path: Path) -> tuple[list[str], list[int], dict[str, int]]:
    messages: list[str] = []
    labels: list[int] = []
    seen: dict[str, int] = {}
    duplicate_count = 0
    for line_number, row in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not row.strip():
            continue
        parts = row.split("\t", maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"ham", "spam"}:
            raise ValueError(f"Unexpected dataset row at line {line_number}")
        label = 1 if parts[0] == "spam" else 0
        message = parts[1].strip()
        if message in seen:
            if seen[message] != label:
                raise ValueError(f"Conflicting labels for duplicate message at line {line_number}")
            duplicate_count += 1
            continue
        seen[message] = label
        messages.append(message)
        labels.append(label)
    return messages, labels, {"source_rows": len(messages) + duplicate_count, "unique_rows": len(messages), "removed_duplicates": duplicate_count}


def stratified_split(messages: list[str], labels: list[int]):
    x_train, x_rest, y_train, y_rest = train_test_split(
        messages, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, random_state=SEED, stratify=y_rest
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
