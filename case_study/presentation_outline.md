# Presentation outline — Attention Visualizer

This source outline accompanies the live presentation.

## Slide 1 — Attention Visualizer
SMS spam-risk triage and Transformer inspection · Case Study 12

## Slide 2 — Why inspect suspicious texts?
Unexpected texts can impersonate banks, promise prizes or push delivery fees. Reviewers need a useful first signal without treating an AI score as a verdict.

## Slide 3 — Problem and project boundary
Screen English SMS for spam-like patterns. Show what the model attends to and how token replacement changes its score. Do not verify sender identity, URL safety or fraud.

## Slide 4 — Data and training
UCI SMS Spam Collection: 5,574 source rows → 5,160 unique messages after deduplication. Stratified split: 3,612 train / 774 validation / 774 test.

## Slide 5 — Model and workflow
64-dimensional token/position embeddings → one Transformer encoder block with two attention heads → masked mean pooling → spam probability. Validation data selects the decision threshold.

## Slide 6 — Prototype demonstration
Paste a message, view the risk score, select a query token and attention head, inspect incoming attention, then review token replacement sensitivity.

## Slide 7 — Held-out performance
Transformer: 98.84% accuracy, 95.43% spam F1 and 97.92% spam recall. TF-IDF baseline: 94.68% spam F1. Transformer found 5 more spam cases and flagged 4 additional ham messages.

## Slide 8 — What the five cases revealed
Four expected predictions. The delivery-fee lure was missed, illustrating the gap between this older corpus and contemporary scam tactics.

## Slide 9 — Responsible use and next work
Human review, local scoring, opt-in LLM notes, no raw-message transfer, attention caveat, modern labeled data and out-of-time validation before deployment.

## Slide 10 — Questions
How should false negatives and false positives be balanced in a real review queue? What data and monitoring would be needed for a pilot?

## Speaker references
- UCI SMS Spam Collection: https://doi.org/10.24432/C5CC84
- FTC text-scam guidance: https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- Attention is not Explanation: https://aclanthology.org/N19-1357/
