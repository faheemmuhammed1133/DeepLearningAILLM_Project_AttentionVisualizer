# Real-world deliverables

## What this project delivers today

The project is a runnable, local demonstration rather than a production service:

- A TensorFlow/Keras attention classifier trained on a public SMS dataset.
- A Flask page for message triage, attention-head inspection and token replacement probes.
- A validation-tuned decision threshold and a TF-IDF comparison baseline.
- A held-out evaluation report, confusion matrix, learning curves and five hand-written demonstration cases.
- An architecture diagram, source code, setup guide and three explanations.
- An optional LLM summary workflow that is disabled unless configured.

## How a controlled pilot could use it

A security-awareness or messaging-support team could begin with a local sandbox and synthetic examples. Analysts could compare the score with their own assessment, record false positives and misses, and identify language or scam types absent from the current corpus.

A pilot should not auto-block or auto-clear messages. The operator should inspect the sender and URL independently, retain a way to override the score, and document how feedback will be used.

## What is needed before deployment

1. Obtain recent, representative SMS samples with lawful collection, consent and retention controls.
2. Label scam and legitimate categories consistently, including impersonation, delivery-fee, credential theft and benign promotions.
3. Separate training and evaluation by time, source and sender patterns to measure drift and leakage.
4. Test across languages, dialects, accessibility needs and devices; publish subgroup and error analyses.
5. Calibrate probabilities and agree with users on a false-negative/false-positive operating threshold.
6. Add secure URL reputation and sender-authentication features only through reviewed, privacy-preserving services.
7. Threat-model prompt injection, model misuse, secret storage, logging, data access and provider outages.
8. Monitor false positives, missed campaigns, distribution drift and analyst override rates; set rollback criteria.
9. Conduct security, privacy, human-factors and legal review before processing real user messages.

## Responsible-use commitments

- Score locally and keep the optional remote note off by default.
- Do not send a raw message body to the LLM integration.
- Do not describe attention heatmaps as explanations or proof.
- Keep a human responsible for blocking, clearing or escalating a message.
- State that the model predicts corpus-like spam, not verified fraud.
- Stop using the model if current data or monitored performance no longer match the intended purpose.

## Expected real-world benefit

If a future evaluation demonstrates reliable performance on current, representative data, a similar tool could help analysts sort incoming reports, compare model signals with message content and spot weak areas for retraining. The present metrics show promise on one research corpus but do not establish that benefit in a live service.

## Sources

- [FTC: Text scam guidance](https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam)
- [NIST AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)
