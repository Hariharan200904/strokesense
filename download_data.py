"""Download the Stroke Prediction Dataset to data/stroke.csv.

The dataset is published at
https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
Kaggle needs an account, so this script uses a public copy on GitHub and checks
that it is the expected file.
"""

import hashlib
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/IFCA-Advanced-Computing/pycanon/"
    "main/data/raw/healthcare-dataset-stroke-data.csv"
)
SHA256 = "644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420"


def main():
    with urllib.request.urlopen(URL) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("The downloaded file is not the expected one. Get it from Kaggle instead.")
    path = Path("data/stroke.csv")
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
