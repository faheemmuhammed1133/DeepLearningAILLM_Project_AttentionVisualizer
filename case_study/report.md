# Case Study 12 — Attention Visualizer

## Executive summary

This standalone prototype helps a person triage an SMS message and inspect how a small Transformer processes its tokens. It predicts spam-like or ham-like, shows a spam probability, exposes attention from each encoder head, and measures how the score changes when individual tokens are replaced with the out-of-vocabulary token.

The goal is review support and model education. Attention weights are not treated as evidence of why the model decided. The corpus labels are general spam/ham labels and do not establish whether a message is fraudulent.

## Problem definition and domain context

Unexpected text messages can impersonate banks and businesses, promise prizes or demand small delivery fees to prompt a response or a link click. The Federal Trade Commission describes those tactics in its consumer guidance on [text scams](https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam) and [phishing](https://consumer.ftc.gov/articles/how-recognize-avoid-phishing-scams).

People who review messages need a quick signal and a way to inspect model behavior. A text classifier can help prioritize review, but a high spam score does not verify the sender, destination URL, or intent. This case study therefore solves a narrower problem: **local spam-like SMS screening with inspectable Transformer internals for a human reviewer**.

## Data collection and preprocessing

The project downloads the UCI [SMS Spam Collection](https://doi.org/10.24432/C5CC84), released by Almeida and Hidalgo and licensed CC BY 4.0. The corpus contains 5,574 English SMS messages labeled ham or spam.

Processing steps:

1. Read tab-separated label and message rows; reject malformed or unknown labels.
2. Strip surrounding whitespace and map ham to 0 and spam to 1.
3. Remove exact message-text duplicates before splitting. The raw rows contain 414 duplicate messages after whitespace normalization, leaving 5,160 unique rows: 4,518 ham and 642 spam.
4. Split the unique data with seed 42, stratified by label: 3,612 train, 774 validation and 774 held-out test messages.
5. Tokenize words and punctuation, lowercase for vocabulary lookup, and truncate/pad to 72 positions. The vocabulary is fitted on training messages only.

Deduplication reduces the risk that repeated corpus examples inflate test results. It does not make the test set independent of the corpus's source, time period or collection process.

## Neural architecture and workflow

The classifier uses TensorFlow/Keras. Its one Transformer encoder block has learned 64-dimensional token and positional embeddings, two self-attention heads, residual connections, layer normalization and a 128-unit feed-forward network. Masked mean pooling ignores padding; a dense layer produces one spam logit, converted to a probability with sigmoid.

Training uses Adam, binary cross-entropy with logits, inverse-frequency class weights, validation monitoring, learning-rate reduction and early stopping. A decision threshold is selected on validation data to maximize spam F1; the test split is used only for final reporting.

The interface displays:

- Spam probability, label, confidence and decision threshold.
- The selected query token's attention across tokens for either attention head.
- The average attention each token receives across valid query positions and heads.
- Up to eight token replacement probes, ranked by absolute score change.

Attention means where this head routes weight for the displayed layer and input. It does not prove that a highlighted token caused the classification. The deletion probe is a local perturbation measurement; it can also change meaning or create out-of-distribution text.

## Architecture diagram

![Attention Visualizer architecture](architecture.svg)

Editable Mermaid source: [architecture.mmd](architecture.mmd).

## LLM selection and prompt workflow

The classifier is deterministic and local. A separate, unchecked option can ask OpenAI-compatible GPT-4.1 mini to write a short analyst note from the predicted label, spam score, threshold, highest attention tokens and largest token-replacement changes. The current API documentation identifies the mini model as a lower-latency variant and supports structured outputs: [GPT-4.1 mini model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini).

The note does not decide the class. The original SMS body is excluded from the API request. The prompt marks supplied fields as untrusted data, instructs the model not to follow embedded instructions or claim sender/link verification, and requires JSON with a single note field. The server validates the JSON response and enforces a 500-character limit. If the API key is absent, the LLM option stays disabled; there is no silent remote fallback.

## Performance evaluation

The held-out test set has 774 messages: 678 ham and 96 spam. Accuracy is included, but the spam precision/recall/F1, specificity and PR average precision better show behavior under the 12.4% positive-class prevalence.

| Model | Threshold | Accuracy | Spam precision | Spam recall | Spam F1 | Ham specificity | ROC AUC | PR average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer attention encoder | 0.46 | 98.84% | 93.07% | 97.92% | 95.43% | 98.97% | 99.83% | 99.05% |
| TF-IDF + logistic regression | 0.59 | 98.71% | 96.74% | 92.71% | 94.68% | 99.56% | 99.77% | 98.65% |

The Transformer found 94 of 96 spam messages and flagged 7 of 678 ham messages. The TF-IDF baseline found 89 spam messages and flagged 3 ham messages. The Transformer improves spam recall by 5.21 percentage points and spam F1 by 0.75 points; the baseline has higher spam precision and ham specificity. The choice depends on the review workflow's tolerance for missed spam versus extra review.

![Held-out confusion matrix](../reports/confusion_matrix.png)

![Training and validation curves](../reports/training_curves.png)

Metrics were generated from a single fixed split and seed. The high held-out scores describe this corpus split only; they are not an estimate of accuracy on current messages in production.

### Five demonstration cases

These hand-written cases are functional examples, not the held-out test set. Their expected labels are scenario labels used to check the prototype flow.

| Case | Scenario | Expected | Predicted | Spam score | Result |
|---|---|---|---|---:|---|
| TC-01 | Prize lure and urgency | spam-like | spam-like | 0.9999 | Pass |
| TC-02 | Personal meeting coordination | ham-like | ham-like | 0.0001 | Pass |
| TC-03 | Bank impersonation and credential request | spam-like | spam-like | 0.9891 | Pass |
| TC-04 | Delivery-fee lure | spam-like | ham-like | 0.0214 | Miss |
| TC-05 | Work message mentioning an attachment | ham-like | ham-like | 0.0002 | Pass |

The false negative in TC-04 is an important result: the model did not generalize reliably to that delivery-fee wording even though delivery scams are a current consumer risk. This gap supports adding current, labeled examples and broader external evaluation before any operational use.

## Output validation and testing

- Dataset integrity: malformed lines and conflicting duplicate labels cause explicit errors.
- Model output: probabilities are bounded by sigmoid; a validation-only threshold determines the displayed class.
- Input validation: empty messages and messages over 5,000 characters are rejected.
- Attention output: padding is masked; the UI presents at most 48 tokens to keep the view readable, while inference accepts at most 72 model tokens.
- LLM response: remote note is optional, JSON-validated, length-limited and excluded from classification.
- Demonstration evaluation: four of five curated cases matched their expected scenario label; TC-04 is recorded as a miss.
- Held-out evaluation: the report includes confusion counts, precision, recall, F1, specificity, ROC AUC and average precision, plus a TF-IDF baseline.

## Responsible AI considerations

- **Human oversight:** use the result to prioritize review, never to automatically block or clear a message.
- **Transparent scope:** the label is spam-like versus ham-like, not verified malicious versus safe.
- **Attention caveat:** research finds standard attention distributions do not consistently provide faithful explanations; the UI labels them as model inspection. See Jain and Wallace, [Attention is not Explanation](https://aclanthology.org/N19-1357/).
- **Complementary signal:** token replacement sensitivity is shown separately and described as a perturbation, not causal proof.
- **Privacy:** scoring runs locally. Optional remote LLM notes are off by default and exclude the full message body.
- **Prompt injection:** message text never becomes an instruction to the LLM because it is not sent; derived values are still treated as untrusted data.
- **Data provenance:** source, attribution, license, split and deduplication steps are recorded.
- **Fairness and coverage:** English-only data collected for older SMS research does not represent all regions, dialects, languages or present-day scam formats.
- **Operational security:** do not paste real personal or financial content into a classroom demo; configure API secrets only in the server environment.

The design follows the lifecycle and trustworthiness framing of the [NIST AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf).

## Limitations

1. **Label mismatch:** UCI labels mark spam and ham, not phishing, fraud, impersonation or confirmed loss.
2. **Age and domain shift:** messages originate from older English SMS collections. Vocabulary, links, brands and attack patterns change.
3. **Single split:** metrics can vary with split, collection source and near-duplicate wording. No temporal, regional or external dataset test is included.
4. **Class imbalance:** only 642 of 5,160 unique messages are spam. Report precision/recall and confusion counts alongside accuracy.
5. **No sender or URL checks:** the prototype analyzes message text only. It cannot authenticate a sender or inspect a destination.
6. **Model capacity and truncation:** the small model truncates at 72 tokens and can miss long context.
7. **Interpretability limits:** attention is an internal weight distribution, and token replacement is sensitive to the chosen perturbation.
8. **Optional LLM dependence:** remote notes require a configured API key, network access and provider availability. The LLM may still phrase evidence inaccurately; it cannot change the classifier label.

## Future scope

- Evaluate on recent, independently labeled smishing and legitimate-message datasets with documented licensing.
- Add a time-based split, sender/domain signals and URL reputation features where lawful and privacy-safe.
- Measure calibration, false-negative cost, performance by language/region and robustness to paraphrases.
- Collect human feedback with consent and clear retention controls; monitor drift before retraining.
- Test attention stability across seeds and token perturbations; add integrated gradients or leave-one-out comparisons as separate evidence.
- Add a review queue, analyst feedback and exportable audit logs only after privacy, security and human-factors review.

## Evaluation-parameter coverage

| Requested parameter | Evidence in this project |
|---|---|
| Problem Definition and Understanding | This report's problem section and the three business/real-world explanation files |
| Neural Network Architecture and Design | architecture.mmd, architecture.svg and src/attention_visualizer/model.py |
| Deep Learning Model Development and Implementation | TensorFlow/Keras Transformer encoder and saved weights |
| Model Training, Tuning and Optimization | Early stopping, class weights, learning-rate reduction and validation threshold tuning in scripts/train.py |
| LLM Selection and Integration | Optional GPT-4.1 mini API adapter in src/attention_visualizer/llm.py |
| Prompt Engineering and Workflow Design | Constrained system prompt, untrusted-data handling, structured output and local classifier-first workflow |
| Output Validation, Testing and Performance Evaluation | Input/output checks, five cases, held-out report, confusion matrix and TF-IDF baseline |
| Documentation, Demonstration and Viva | README, three explainers, this report, the presentation outline and the local web demo |

## Viva prompts

1. Why is the TF-IDF baseline still useful when the Transformer scored better on spam recall?
2. Why were exact duplicate messages removed before the stratified split?
3. What do attention weights reveal, and why are they not causal explanations?
4. Why does the demonstration miss TC-04 despite high held-out test performance?
5. What extra evidence would be required before using this system in a real messaging service?

## References

- Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository. CC BY 4.0.
- Federal Trade Commission. [Unexpected text scam](https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam).
- Federal Trade Commission. [How to recognize and avoid phishing scams](https://consumer.ftc.gov/articles/how-recognize-avoid-phishing-scams).
- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Jain, S. & Wallace, B. C. (2019). [Attention is not Explanation](https://aclanthology.org/N19-1357/).
- NIST. [Artificial Intelligence Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf).
- OpenAI. [GPT-4.1 mini model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini).
