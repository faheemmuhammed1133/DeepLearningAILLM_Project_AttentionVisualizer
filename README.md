# Attention Visualizer

**Case Study 12 · SMS spam-risk triage and Transformer attention inspection**

Attention Visualizer is a standalone prototype for reviewing suspicious SMS messages. A small Transformer encoder predicts whether a message resembles the spam messages in a public SMS research corpus. The local web app lets an analyst inspect self-attention heads and a token replacement sensitivity check beside the score.

The prototype is designed to help a person decide what to inspect next. Its score is not a finding that a message is fraudulent or safe, and attention weights are not presented as causal explanations.

## What is included

- A trained TensorFlow Transformer encoder and its vocabulary in the artifacts folder.
- A local Flask interface in app.py, with interactive query-token and attention-head views.
- Optional, opt-in OpenAI-compatible LLM analyst notes. The full message body is not sent; the request includes a score and selected token-level signals.
- Public UCI SMS Spam Collection data in data/raw, with source and license details in data/README.md.
- Training, evaluation, download and chart-generation scripts in scripts.
- Held-out metrics, confusion matrix, learning curves and five demonstration cases in reports.
- Architecture diagram and study report in case_study.
- Business, technology and real-world delivery explanations in explanations.
- A presentation outline in case_study/presentation_outline.md.

## Run it with the parent AI_DS environment

This project uses the Python environment one folder above the project, as requested.

    PYTHON=../.venv/bin/python
    $PYTHON scripts/download_dataset.py
    $PYTHON scripts/train.py
    $PYTHON scripts/generate_report_plots.py
    $PYTHON scripts/evaluate_cases.py
    $PYTHON app.py

Open http://127.0.0.1:5000. The checked-in weights allow the app to start without retraining. Run the dataset download command only if data/raw/SMSSpamCollection is absent.

For a clean Python environment, install requirements.txt with Python 3.10–3.12. The project itself has no dependency on any other coursework or repository.

## Optional LLM analyst note

The classifier works offline. To enable the separate note-writing step, configure an OpenAI-compatible API key in the server environment before starting the app:

    export OPENAI_API_KEY="your-key"
    export OPENAI_MODEL="gpt-4.1-mini"
    export OPENAI_BASE_URL="https://api.openai.com/v1"
    ../.venv/bin/python app.py

The LLM checkbox stays off by default. When a user turns it on, the app sends the classification score, threshold and selected token signals. It does not send the original SMS text. The LLM note is schema-checked, capped at 500 characters and kept out of the classifier decision path.

## Evaluation summary

The 5,574-row source was normalized and deduplicated to 5,160 unique messages before a stratified train/validation/test split (3,612 / 774 / 774). On the held-out set, the Transformer reached 98.84% accuracy, 93.07% spam precision, 97.92% spam recall and 95.43% spam F1 at a 0.46 threshold selected on validation data. A TF-IDF plus logistic-regression baseline reached 94.68% spam F1. The five separate demonstration messages produced four expected classifications; the delivery-fee lure was missed.

See the full report in case_study/report.md for the confusion matrix, comparison, scope, limitations, test cases and responsible-AI practices.

## Project map

    app.py                         Local Flask prototype
    src/attention_visualizer/      Model, inference, data and LLM logic
    scripts/                       Download, train, evaluate and report commands
    data/raw/                      UCI corpus, archive and readme
    artifacts/                     Trained model weights, vocabulary and threshold
    reports/                       Metrics, figures and demonstration outputs
    case_study/                    Report, architecture and presentation outline
    explanations/                  Three plain-language explainers

## Research and attribution

- Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection, UCI Machine Learning Repository](https://doi.org/10.24432/C5CC84), CC BY 4.0.
- The Federal Trade Commission describes common text scams involving impersonation, fake account alerts, prize lures and delivery or toll fees: [Unexpected text scam](https://consumer.ftc.gov/consumer-alerts/2025/04/unexpected-text-scam) and [Phishing scams](https://consumer.ftc.gov/articles/how-recognize-avoid-phishing-scams).
- Vaswani et al. introduced the Transformer architecture: [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Jain and Wallace discuss why attention weights should not automatically be treated as explanations: [Attention is not Explanation](https://aclanthology.org/N19-1357/).
- The optional analyst-note model is selected from OpenAI's documented GPT-4.1 mini API model family: [model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini).

Dataset and model scope are limited to English SMS spam-vs-ham classification. This is not a production anti-phishing service.
