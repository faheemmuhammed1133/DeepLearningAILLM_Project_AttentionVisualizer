"""Download and extract the UCI SMS Spam Collection using only the standard library."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading UCI SMS Spam Collection to {DATA_DIR}")
    with urlopen(DATA_URL, timeout=30) as response:
        payload = response.read()
    archive_path = DATA_DIR / "sms+spam+collection.zip"
    archive_path.write_bytes(payload)
    with ZipFile(BytesIO(payload)) as archive:
        for filename in ("SMSSpamCollection", "readme"):
            (DATA_DIR / filename).write_bytes(archive.read(filename))
    print(f"Downloaded {len(payload):,} bytes and extracted the corpus and readme.")
    print("Dataset: UCI Machine Learning Repository, DOI 10.24432/C5CC84, CC BY 4.0.")


if __name__ == "__main__":
    main()
