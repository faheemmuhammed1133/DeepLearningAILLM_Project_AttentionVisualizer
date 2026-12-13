# Dataset source and use

SMSSpamCollection and readme are extracted from the UCI SMS Spam Collection archive. The original ZIP is kept alongside them so the project can be rebuilt from the downloaded source.

- Source: [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection)
- Dataset DOI: [10.24432/C5CC84](https://doi.org/10.24432/C5CC84)
- Citation: Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Accessed and downloaded: 11 December 2026
- Raw file: 5,574 labeled English SMS rows; ham and spam

The training pipeline strips surrounding whitespace, rejects malformed rows and removes exact normalized duplicate message text before splitting. It found 414 duplicate rows, leaving 5,160 unique messages (4,518 ham and 642 spam). This avoids an identical message appearing in both train and test splits. The prepared split is deterministic with seed 42.

This corpus is a general SMS spam corpus, not a modern, phishing-only or smishing-only corpus. Its labels cannot support a claim that the model detects all fraud, current tactics, sender spoofing or malicious links. The evaluation report keeps those limits explicit.
