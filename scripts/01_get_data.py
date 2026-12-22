"""Get the Open University Learning Analytics Dataset (OULAD) and save it as Parquet.

OULAD (Kuzilek, Hlosta & Zdrahal, 2017, Scientific Data 4:170171) is released under
CC BY 4.0. Two equivalent sources are supported:

1. Official zip from the Open University: https://analyse.kmi.open.ac.uk/open_dataset
   (python scripts/01_get_data.py --source official)
2. The dataset authors' R data package on GitHub, which holds the same seven tables
   converted from the official CSVs: https://github.com/jakubkuzilek/oulad
   (python scripts/01_get_data.py --source github)   <- used for the published results

Output: data/raw/<table>.parquet (git-ignored; about 60 MB).
"""
from __future__ import annotations

import argparse
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OFFICIAL_URL = "https://analyse.kmi.open.ac.uk/open_dataset/download"
GITHUB_REPO = "https://github.com/jakubkuzilek/oulad"
GITHUB_COMMIT = "b51016442e8987c47edd4fe0f8dac791cc1406da"
# official CSV name -> table name used in this project
TABLES = {
    "courses": "course", "assessments": "assessment", "studentInfo": "student",
    "studentRegistration": "student_registration", "studentAssessment": "student_assessment",
    "studentVle": "student_vle", "vle": "vle",
}


def from_official() -> dict[str, pd.DataFrame]:
    import requests
    r = requests.get(OFFICIAL_URL, timeout=600)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    out = {}
    for csv_name, table in TABLES.items():
        member = next(n for n in z.namelist() if n.endswith(f"{csv_name}.csv"))
        out[table] = pd.read_csv(z.open(member), na_values=["?"])
    out["student"]["disability"] = out["student"]["disability"].eq("Y")
    return out


def from_github() -> dict[str, pd.DataFrame]:
    import pyreadr
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["git", "clone", "--quiet", GITHUB_REPO, str(tmp / "oulad")], check=True)
    subprocess.run(["git", "-C", str(tmp / "oulad"), "checkout", "--quiet", GITHUB_COMMIT], check=True)
    out = {}
    for table in TABLES.values():
        out[table] = next(iter(pyreadr.read_r(str(tmp / "oulad" / "data" / f"{table}.rda")).values()))
    return out


def tidy(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Make numeric columns numeric (the R export stores some as text with NA)."""
    numeric = {
        "assessment": ["date", "weight"],
        "student_registration": ["date_registration", "date_unregistration"],
        "student_assessment": ["score"],
        "vle": ["week_from", "week_to"],
    }
    for table, cols in numeric.items():
        for c in cols:
            tables[table][c] = pd.to_numeric(tables[table][c], errors="coerce")
    return tables


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["official", "github"], default="github")
    args = p.parse_args()
    tables = tidy(from_official() if args.source == "official" else from_github())
    RAW.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(RAW / f"{name}.parquet", index=False)
        print(f"{name:22s} {len(df):>10,} rows")


if __name__ == "__main__":
    main()
