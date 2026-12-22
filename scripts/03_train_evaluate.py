"""Train, evaluate, explain and audit the day-28 early-warning models.

Out-of-time design: train on the three earlier presentations (2013B, 2013J, 2014B)
and test on the latest one (2014J), the way a college would deploy a model trained
on past cohorts.

Models
  M0  Logistic regression, enrolment data only (no engagement data)  - baseline
  M1  Logistic regression, all day-28 features
  M2  LightGBM gradient boosting, all day-28 features                 - main model
  M3  LightGBM without protected attributes (gender, age, disability,
      deprivation band, region)                                       - fairness check

Writes results/*.json|csv and figures/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED = 42
FLAG_SHARE = 0.30  # advising capacity: contact the 30% of students with highest risk

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
})

PROTECTED = ["gender", "age_band", "disability", "imd_band", "region"]
ENROL_CAT = ["code_module", "highest_education"] + PROTECTED
ENROL_NUM = ["num_of_prev_attempts", "studied_credits", "date_registration"]
ACTIVITY = ["clicks_total", "clicks_before_start", "active_days", "distinct_resources",
            "last_active_day", "clicks_week0", "clicks_week1", "clicks_week2", "clicks_week3",
            "clicks_forumng", "clicks_homepage", "clicks_oucontent", "clicks_ouwiki",
            "clicks_quiz", "clicks_resource", "clicks_subpage", "clicks_url",
            "no_vle_activity"]
ASSESS = ["assess_due", "assess_submitted", "assess_late", "assess_missing",
          "assess_mean_score", "assess_min_score"]


def logistic(cat: list[str], num: list[str]):
    log_cols = [c for c in num if c.startswith("clicks") or c in ("active_days", "distinct_resources")]
    other = [c for c in num if c not in log_cols]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), log_cols),
        ("num", make_pipeline(FunctionTransformer(lambda x: np.nan_to_num(x, nan=-1.0)),
                              StandardScaler()), other),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))


def lgbm_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].copy()
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]) or x[c].dtype == bool:
            x[c] = pd.Categorical(x[c].astype(str))
    return x


def fit_lgbm(train: pd.DataFrame, valid: pd.DataFrame, cols: list[str]):
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, verbose=-1)
    # pick the number of trees on the most recent training cohort, then refit on all
    early = lgb.LGBMClassifier(n_estimators=3000, **params)
    early.fit(lgbm_frame(train, cols), train["at_risk"],
              eval_set=[(lgbm_frame(valid, cols), valid["at_risk"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = early.best_iteration_
    full = pd.concat([train, valid])
    model = lgb.LGBMClassifier(n_estimators=best, **params)
    model.fit(lgbm_frame(full, cols), full["at_risk"])
    return model, best


def at_flag_share(y: np.ndarray, p: np.ndarray, share: float = FLAG_SHARE) -> dict:
    thr = np.quantile(p, 1 - share)
    flag = p >= thr
    tp = int((flag & (y == 1)).sum())
    return {"threshold": float(thr), "flagged": int(flag.sum()),
            "precision": tp / max(flag.sum(), 1), "recall": tp / max((y == 1).sum(), 1)}


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), **{f"top30_{k}": v for k, v in at_flag_share(y, p).items()}}


def group_table(df: pd.DataFrame, p: np.ndarray, thr: float, attrs: list[str]) -> pd.DataFrame:
    rows = []
    for attr in attrs:
        for g, sub in df.assign(p=p).groupby(attr, observed=True):
            y, s = sub["at_risk"].to_numpy(), sub["p"].to_numpy()
            flag = s >= thr
            pos, neg = (y == 1).sum(), (y == 0).sum()
            rows.append({
                "attribute": attr, "group": str(g), "n": len(sub), "base_rate": y.mean(),
                "auc": roc_auc_score(y, s) if 0 < pos < len(y) else np.nan,
                "flag_rate": flag.mean(),
                "tpr": (flag & (y == 1)).sum() / pos if pos else np.nan,
                "fpr": (flag & (y == 0)).sum() / neg if neg else np.nan,
                "precision": (flag & (y == 1)).sum() / flag.sum() if flag.sum() else np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "features_day28.parquet")
    df["disability"] = df["disability"].map({True: "Disability declared", False: "No disability declared"})
    df["imd_group"] = df["imd_band"].map(lambda b: "Unknown" if b == "Unknown" else
                                         ("Most deprived 0-30%" if b in ("0-10%", "10-20%", "20-30%") else
                                          ("Least deprived 70-100%" if b in ("70-80%", "80-90%", "90-100%")
                                           else "Middle 30-70%")))
    train = df[df["code_presentation"].isin(["2013B", "2013J"])]
    valid = df[df["code_presentation"] == "2014B"]
    test = df[df["code_presentation"] == "2014J"]
    trainval = pd.concat([train, valid])
    y_test = test["at_risk"].to_numpy()

    results, preds = {}, {}
    m0 = logistic(ENROL_CAT, ENROL_NUM).fit(trainval, trainval["at_risk"])
    preds["M0 Logistic, enrolment data only"] = m0.predict_proba(test)[:, 1]
    m1 = logistic(ENROL_CAT, ENROL_NUM + ACTIVITY + ASSESS).fit(trainval, trainval["at_risk"])
    preds["M1 Logistic, all day-28 features"] = m1.predict_proba(test)[:, 1]
    all_cols = ENROL_CAT + ENROL_NUM + ACTIVITY + ASSESS
    m2, best2 = fit_lgbm(train, valid, all_cols)
    preds["M2 LightGBM, all day-28 features"] = m2.predict_proba(lgbm_frame(test, all_cols))[:, 1]
    unaware = [c for c in all_cols if c not in PROTECTED]
    m3, best3 = fit_lgbm(train, valid, unaware)
    preds["M3 LightGBM, no protected attributes"] = m3.predict_proba(lgbm_frame(test, unaware))[:, 1]
    for name, p in preds.items():
        results[name] = metrics(y_test, p)
    summary = {
        "cutoff_day": 28,
        "n_train": int(len(trainval)), "n_test": int(len(test)),
        "train_presentations": ["2013B", "2013J", "2014B"], "test_presentation": "2014J",
        "test_at_risk_rate": float(y_test.mean()),
        "lightgbm_trees": {"M2": int(best2), "M3": int(best3)},
        "models": results,
    }
    (RES / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(results).T.round(4).to_csv(RES / "metrics.csv")
    print(json.dumps(summary, indent=2))

    # ---------------- figures ----------------
    colors = [INK2, BLUE, ORANGE, AQUA]
    # 1. outcomes by module
    out = (df.groupby(["code_module", "final_result"]).size().unstack(fill_value=0)
           [["Distinction", "Pass", "Fail", "Withdrawn"]])
    out = out.div(out.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(out))
    for col, c in zip(out.columns, [GREEN, AQUA, ORANGE, MAGENTA]):
        ax.barh(out.index, out[col], left=left, color=c, label=col, height=0.6,
                edgecolor="white", linewidth=2)
        left += out[col].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of students still enrolled on day 28 (%)")
    ax.set_title("Final results by module")
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.15))
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "01_outcomes_by_module.png")
    plt.close(fig)

    # 2. engagement by outcome
    fig, ax = plt.subplots(figsize=(8, 4))
    order = ["Distinction", "Pass", "Fail", "Withdrawn"]
    weeks = ["clicks_week0", "clicks_week1", "clicks_week2", "clicks_week3"]
    for res, c in zip(order, [GREEN, AQUA, ORANGE, MAGENTA]):
        med = df[df["final_result"] == res][weeks].median()
        ax.plot(range(1, 5), med.to_numpy(), marker="o", color=c, linewidth=2, markersize=8)
        ax.annotate(res, (4, med.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK)
    ax.set_xticks(range(1, 5), [f"Week {w}" for w in range(1, 5)])
    ax.set_xlim(0.8, 4.7)
    ax.set_ylabel("Median VLE clicks per student")
    ax.set_title("Students who later fail or withdraw are less active from week 1")
    fig.savefig(FIG / "02_weekly_clicks_by_outcome.png")
    plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for (name, p), c in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, color=c, linewidth=2, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, linestyle="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the 2014J test cohort")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / "03_roc_curves.png")
    plt.close(fig)

    # 4. gain: share of at-risk students reached vs share contacted
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for (name, p), c in zip(preds.items(), colors):
        order_idx = np.argsort(-p)
        reached = np.cumsum(y_test[order_idx]) / y_test.sum()
        share = np.arange(1, len(p) + 1) / len(p)
        ax.plot(share * 100, reached * 100, color=c, linewidth=2, label=name)
    ax.plot([0, 100], [0, 100], color=GRID, linestyle="--", label="Random list")
    ax.axvline(FLAG_SHARE * 100, color=INK2, linewidth=1)
    ax.text(FLAG_SHARE * 100 + 1, 96, "Advising capacity: 30% of students", color=INK2, fontsize=8)
    ax.set_xlabel("Students contacted, highest risk first (%)")
    ax.set_ylabel("At-risk students reached (%)")
    ax.set_title("How many at-risk students an adviser reaches")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / "04_gain_curve.png")
    plt.close(fig)

    # 5. calibration of the main model
    p2 = preds["M2 LightGBM, all day-28 features"]
    frac, mean_pred = calibration_curve(y_test, p2, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=GRID, linestyle="--")
    ax.plot(mean_pred, frac, marker="o", color=ORANGE, linewidth=2, markersize=8)
    ax.set_xlabel("Predicted risk (decile mean)")
    ax.set_ylabel("Observed share at risk")
    ax.set_title("Calibration, LightGBM (M2)")
    fig.savefig(FIG / "05_calibration.png")
    plt.close(fig)

    # 6. SHAP explanation
    xs = lgbm_frame(test, all_cols).sample(3000, random_state=SEED)
    sv = shap.TreeExplainer(m2).shap_values(xs)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=all_cols).sort_values(ascending=False)
    imp.round(4).to_csv(RES / "shap_mean_abs.csv", header=["mean_abs_shap"])
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What drives the risk score (M2, 3,000 test students)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "06_shap_importance.png")
    plt.close(fig)
    plt.figure()
    shap.summary_plot(sv, xs, max_display=15, show=False, plot_size=(8, 6))
    plt.title("SHAP values per student (M2)", loc="left", fontweight="bold")
    plt.savefig(FIG / "07_shap_beeswarm.png", bbox_inches="tight", dpi=150)
    plt.close("all")

    # 7. fairness audit at the 30% flagging threshold
    attrs = ["gender", "age_band", "disability", "imd_group"]
    tables = []
    for name in ["M2 LightGBM, all day-28 features", "M3 LightGBM, no protected attributes"]:
        p = preds[name]
        thr = at_flag_share(y_test, p)["threshold"]
        t = group_table(test, p, thr, attrs)
        t.insert(0, "model", name)
        tables.append(t)
    fair = pd.concat(tables)
    fair.round(4).to_csv(RES / "fairness_by_group.csv", index=False)
    print(fair.round(3).to_string())

    # gender gaps can come from course mix (e.g. most women in 2014J take module BBB),
    # so repeat the gender audit inside each module with the same global threshold
    p2_thr = at_flag_share(y_test, p2)["threshold"]
    within = []
    for mod, part in test.assign(p=p2).groupby("code_module"):
        t = group_table(part, part["p"].to_numpy(), p2_thr, ["gender"])
        t.insert(0, "code_module", mod)
        within.append(t)
    pd.concat(within).round(4).to_csv(RES / "fairness_gender_within_module.csv", index=False)
    print(pd.concat(within).round(3).to_string())

    sub = fair[fair["model"].str.startswith("M2")].reset_index(drop=True)
    pretty = {"F": "Female", "M": "Male", "0-35": "Age 0-35", "35-55": "Age 35-55",
              "55<=": "Age 55+", "Unknown": "Deprivation band unknown"}
    labels = [f"{pretty.get(r.group, r.group)} (n={r.n:,})" for r in sub.itertuples()]
    y = np.arange(len(sub))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    for ax, col, title, c in zip(axes, ["base_rate", "tpr", "fpr"],
                                 ["Actual at-risk rate", "Recall (true positive rate)",
                                  "False positive rate"], [INK2, BLUE, ORANGE]):
        ax.barh(y, sub[col] * 100, color=c, height=0.6)
        for yi, v in zip(y, sub[col] * 100):
            ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 105)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    # separators between attributes
    bounds = sub.groupby("attribute", sort=False).size().cumsum().to_numpy()[:-1]
    for ax in axes:
        for b in bounds:
            ax.axhline(len(sub) - b - 0.5, color=GRID, linewidth=1)
    fig.suptitle("Fairness audit: flagging the riskiest 30% of the 2014J cohort (M2)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "08_fairness_by_group.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
