"""Build one row per student-module-presentation with what is known on day CUTOFF.

Early-warning setting: an adviser wants a risk list four weeks into the course
(day 28 after the official start). Only information available by that day is used:
  * registration and demographic data from enrolment,
  * virtual learning environment (VLE) clicks up to day CUTOFF - 1,
  * assessments due before CUTOFF: submitted on time, late, missing, and scores.
Students who had already unregistered before CUTOFF are excluded (they have left).

Target: at_risk = 1 if final_result is Fail or Withdrawn, 0 if Pass or Distinction.

Output: data/features_day28.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CUTOFF = 28
KEY = ["code_module", "code_presentation", "id_student"]


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"{name}.parquet")


def main() -> None:
    student = load("student")
    reg = load("student_registration")
    df = student.merge(reg, on=KEY, how="left")
    still_enrolled = df["date_unregistration"].isna() | (df["date_unregistration"] >= CUTOFF)
    print(f"students: {len(df):,}; unregistered before day {CUTOFF}: {(~still_enrolled).sum():,}")
    df = df[still_enrolled].copy()
    df["at_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    # --- VLE activity before the cutoff -------------------------------------------
    vle = load("student_vle")
    sites = load("vle")[["id_site", "activity_type"]]
    vle = vle[vle["date"] < CUTOFF].merge(sites, on="id_site", how="left")
    g = vle.groupby(KEY)
    act = pd.DataFrame({
        "clicks_total": g["sum_click"].sum(),
        "clicks_before_start": vle[vle["date"] < 0].groupby(KEY)["sum_click"].sum(),
        "active_days": g["date"].nunique(),
        "distinct_resources": g["id_site"].nunique(),
        "last_active_day": g["date"].max(),
    })
    vle["week"] = np.floor_divide(vle["date"].clip(lower=0), 7)
    weekly = (vle[vle["date"] >= 0].pivot_table(index=KEY, columns="week", values="sum_click",
                                                 aggfunc="sum", fill_value=0))
    weekly.columns = [f"clicks_week{int(w)}" for w in weekly.columns]
    top_types = ["homepage", "oucontent", "forumng", "subpage", "resource", "url", "quiz", "ouwiki"]
    by_type = (vle[vle["activity_type"].isin(top_types)]
               .pivot_table(index=KEY, columns="activity_type", values="sum_click",
                            aggfunc="sum", fill_value=0))
    by_type.columns = [f"clicks_{c}" for c in by_type.columns]
    act = act.join(weekly, how="outer").join(by_type, how="outer")

    # --- assessments due before the cutoff ---------------------------------------
    assess = load("assessment")
    due = assess[(assess["date"] < CUTOFF) & (assess["assessment_type"] != "Exam")]
    sa = load("student_assessment").merge(due, on="id_assessment", how="inner")
    sa = sa[sa["date_submitted"] < CUTOFF]
    sa["late"] = (sa["date_submitted"] > sa["date"]).astype(int)
    a = sa.groupby(KEY).agg(assess_submitted=("id_assessment", "nunique"),
                            assess_late=("late", "sum"),
                            assess_mean_score=("score", "mean"),
                            assess_min_score=("score", "min"))
    n_due = due.groupby(["code_module", "code_presentation"]).size().rename("assess_due")

    df = df.merge(act, left_on=KEY, right_index=True, how="left")
    df = df.merge(a, left_on=KEY, right_index=True, how="left")
    df = df.merge(n_due, left_on=["code_module", "code_presentation"], right_index=True, how="left")
    count_cols = [c for c in df.columns if c.startswith("clicks_")] + [
        "active_days", "distinct_resources", "assess_submitted", "assess_late", "assess_due"]
    df[count_cols] = df[count_cols].fillna(0)
    df["assess_missing"] = (df["assess_due"] - df["assess_submitted"]).clip(lower=0)
    df["no_vle_activity"] = (df["clicks_total"] == 0).astype(int)
    df["last_active_day"] = df["last_active_day"].fillna(-999)
    df["imd_band"] = df["imd_band"].fillna("Unknown").replace({"10-20": "10-20%"})
    df.to_parquet(ROOT / "data" / f"features_day{CUTOFF}.parquet", index=False)
    print(f"rows: {len(df):,}; at-risk share: {df['at_risk'].mean():.3f}; columns: {df.shape[1]}")


if __name__ == "__main__":
    main()
