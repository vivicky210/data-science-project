"""
Download the raw dataset used by analysis.py.

Source: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5BW33  (licensed CC BY 4.0)

The raw file is intentionally NOT committed to this repository:
  * it is ~23 MB of Excel, and
  * keeping it out makes the repository light and the data provenance explicit.

Usage:
    python download_data.py
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
TARGET_NAME = "Online Retail.xlsx"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    target = DATA_DIR / TARGET_NAME
    if target.exists():
        print(f"Already present: {target}")
        return

    print(f"Downloading {ZIP_URL} ...")
    with urllib.request.urlopen(ZIP_URL, timeout=120) as response:
        payload = response.read()
    print(f"  received {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith((".xlsx", ".csv"))]
        if not members:
            raise SystemExit("No spreadsheet found inside the archive.")
        member = members[0]
        print(f"  extracting {member}")
        (DATA_DIR / Path(member).name).write_bytes(archive.read(member))

    if not target.exists():
        extracted = DATA_DIR / Path(member).name
        if extracted.suffix.lower() == ".xlsx":
            extracted.rename(target)

    print(f"Done. Data available at {DATA_DIR}")


if __name__ == "__main__":
    main()
