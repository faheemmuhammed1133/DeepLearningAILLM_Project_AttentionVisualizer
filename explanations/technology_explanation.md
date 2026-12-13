# Technology explanation

## From message to model score

The application tokenizes the SMS into words and punctuation, lowercases those tokens for vocabulary lookup, and maps them to integer IDs. Messages are padded or truncated to 72 positions. The vocabulary is learned from training messages only.

Each token ID receives a learned 64-dimensional embedding. A positional embedding gives the model a signal about each token's location. A one-block Transformer encoder then processes the sequence:

1. Two self-attention heads compare token representations and produce attention weights.
2. A residual connection and layer normalization stabilize the attention output.
3. A 128-unit feed-forward network transforms each position.
4. A second residual connection and normalization complete the encoder block.
5. Masked mean pooling combines non-padding positions.
6. A dense layer produces a logit, and sigmoid converts it to a spam probability.

The class threshold is selected on validation data to maximize spam F1. This means the model's operating point is tuned without using the held-out test examples.

## Attention and the visualizer

For each selected query token and attention head, the UI displays the attention weight routed to each token position. A second view averages the attention received by each token across valid query positions and heads.

These values expose part of the model's internal computation. They are not guaranteed to measure feature importance or explain why a score was produced. Jain and Wallace found that standard attention can differ from gradient-based importance and can vary without changing predictions.

The project therefore shows a separate token replacement probe. It replaces one token ID at a time with the vocabulary's unknown-token ID and measures the new spam score. This is a local sensitivity check, not a causal proof: token replacement can alter meaning and create an unnatural input.

## Data split and metrics

The project removes repeated message text before a stratified 70/15/15 train/validation/test split. This prevents exact duplicates from appearing on both sides of the evaluation boundary. The held-out test set reports accuracy, precision, recall, F1, specificity, ROC AUC, average precision and confusion counts. TF-IDF plus logistic regression provides a simpler baseline.

## Optional LLM integration

The neural classifier works locally without an LLM. If an API key is configured and the user checks the option, an OpenAI-compatible endpoint runs GPT-4.1 mini to produce a short analyst note. It receives the class, probability, threshold and selected attention/deletion signals—not the original SMS.

The prompt treats those fields as untrusted data, forbids claims that a sender or link was verified, and requires a JSON object with one note field. The server validates the structure and maximum note length. The note is not used to alter classification.

## Main implementation files

- src/attention_visualizer/model.py — Transformer architecture and vectorizer.
- src/attention_visualizer/predictor.py — score, attention matrix and token replacement probes.
- src/attention_visualizer/llm.py — optional LLM request, prompt and response checks.
- scripts/train.py — data split, training, threshold selection, baseline and metrics.
- app.py, templates/index.html, static/ — local web UI and API route.
- case_study/architecture.svg and case_study/architecture.mmd — rendered and editable architecture diagrams.

## Technical references

- [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Jain and Wallace, Attention is not Explanation](https://aclanthology.org/N19-1357/)
- [OpenAI GPT-4.1 mini model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
