# Business explanation

## The business problem

People receive unexpected texts that impersonate familiar companies, claim an account is at risk, promise a prize or request a small delivery fee. These messages are designed to make a person act before checking who sent them. The FTC lists fake account alerts, free-gift links and delivery-fee requests among common text-scam patterns.

An analyst, support agent or security-awareness team may review a large number of reports. A quick triage signal can help prioritize which messages need attention first. A machine learning score can reduce repetitive first-pass work, but it cannot establish that a sender is genuine or that a link is malicious.

## What Attention Visualizer does

The prototype classifies a message as resembling spam or legitimate messages from a public SMS research dataset. It shows a score and a threshold. It also shows which tokens receive attention inside the Transformer and how the score changes when a token is replaced with an unknown token.

The intended use is a human review aid:

1. Paste or select a sample SMS.
2. Review the spam-like score and the classification threshold.
3. Inspect the selected token's attention and the score-change probes.
4. Verify sender identity and any destination through a trusted channel.
5. Make the final decision outside the model.

The optional LLM note summarizes derived model signals. It cannot revise the classifier result, and the original message stays local.

## Why this is useful

- Makes an AI triage result easier to inspect during an educational demonstration.
- Shows the trade-off between missing spam and flagging legitimate messages.
- Creates a repeatable starting point for a future, consent-based review workflow.
- Produces comparable model and baseline metrics instead of relying on a few examples.

## How success is measured

The project reports spam precision, spam recall, spam F1, ham specificity, ROC AUC and average precision. Recall matters because missed spam is a concern; precision matters because unnecessary warnings waste analyst time and may reduce trust. On the held-out UCI split, the Transformer raised spam recall to 97.92% and spam F1 to 95.43%, while the TF-IDF baseline had higher spam precision and ham specificity.

The five demonstration cases are separate from the held-out test evaluation. Four matched the expected scenario labels; the model missed a delivery-fee lure. That miss shows why a prototype should not be used to automatically clear messages.

## Business limits

The UCI dataset labels general spam, not confirmed fraud. It is older, English-only and does not cover all current scams. The project does not inspect senders, URLs, attachments, phone carriers or account context. A real service would need current and independently labeled data, evaluation across regions and languages, monitoring, user feedback, privacy safeguards and human override.

## Sources

- [FTC: Unexpected text scam](https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam)
- [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84)
