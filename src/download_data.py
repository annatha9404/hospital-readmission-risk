"""Download and extract the UCI Diabetes 130-US Hospitals dataset (1999-2008)."""

from __future__ import annotations

import pathlib
import urllib.request
import zipfile

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "diabetes_130_us_hospitals.zip"
DATA_CSV = RAW_DIR / "diabetic_data.csv"
IDS_CSV = RAW_DIR / "IDS_mapping.csv"


def download_dataset(force: bool = False) -> tuple[pathlib.Path, pathlib.Path]:
    """Download and extract the UCI dataset into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not force and DATA_CSV.exists() and IDS_CSV.exists():
        print(f"Dataset already present at {RAW_DIR}")
        return DATA_CSV, IDS_CSV

    print(f"Downloading UCI Diabetes 130-US Hospitals dataset from:\n  {UCI_ZIP_URL}")
    req = urllib.request.Request(
        UCI_ZIP_URL,
        headers={"User-Agent": "hospital-readmission-risk-portfolio/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, open(ZIP_PATH, "wb") as out:
        out.write(resp.read())

    print(f"Extracting {ZIP_PATH.name} to {RAW_DIR}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)

    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Expected {DATA_CSV} after extraction.")

    print(f"Ready: {DATA_CSV.name} ({DATA_CSV.stat().st_size / 1e6:.2f} MB)")
    return DATA_CSV, IDS_CSV


if __name__ == "__main__":
    download_dataset()
