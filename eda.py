"""
eda.py
------
Reads tourism_complete from SQLite and produces:
- 15 visuals (5 univariate, 5 bivariate, 5 multivariate)
- 3 hypothesis tests
- A markdown report with: why each chart + key insights

Outputs:
- exports/eda/fig_*.png
- exports/eda/eda_report.md
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


@dataclass
class Config:
    db_path: str = os.environ.get("TOURISM_DB_PATH", os.path.join(os.path.dirname(__file__), "tourism.db"))
    table: str = "tourism_complete"
    out_dir: str = os.environ.get("TOURISM_EDA_DIR", os.path.join(os.path.dirname(__file__), "exports", "eda"))


def load_data(cfg: Config) -> pd.DataFrame:
    conn = sqlite3.connect(cfg.db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {cfg.table};", conn)
    finally:
        conn.close()

    df["VisitYear"] = pd.to_numeric(df["VisitYear"], errors="coerce")
    df["VisitMonth"] = pd.to_numeric(df["VisitMonth"], errors="coerce")
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    return df


def _save_fig(cfg: Config, fig_id: str) -> str:
    path = os.path.join(cfg.out_dir, f"{fig_id}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def _top_n(series: pd.Series, n: int = 10) -> pd.Series:
    return series.value_counts(dropna=False).head(n)


def run_eda(cfg: Config) -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)
    df = load_data(cfg)

    report_lines: List[str] = []
    report_lines.append("# Tourism Dataset EDA Report\n")
    report_lines.append(f"- Rows: **{df.shape[0]}**\n- Columns: **{df.shape[1]}**\n")
    report_lines.append("## Data Quality Quick Check\n")
    miss = df.isna().sum().sort_values(ascending=False).head(15)
    report_lines.append("Top missing columns (count):\n")
    report_lines.append("```\n" + miss.to_string() + "\n```\n")

    # ==========================
    # 5 UNIVARIATE VISUALS
    # ==========================
    report_lines.append("## Univariate Analysis (5 visuals)\n")

    # U1 Rating distribution
    plt.figure()
    df["Rating"].dropna().plot(kind="hist", bins=10)
    plt.title("U1 - Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    p = _save_fig(cfg, "fig_u1_rating_hist")
    report_lines += [
        "### U1. Rating distribution (Histogram)\n",
        "**Why chosen:** Ratings are the core outcome variable; histogram shows skew, modes, and data quality.\n",
        "**Why this chart:** Histogram is best for numeric frequency patterns.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Mean={df['Rating'].mean():.3f}, Median={df['Rating'].median():.3f}, Missing={df['Rating'].isna().mean():.2%}\n\n"
    ]

    # U2 Year counts
    plt.figure()
    df["VisitYear"].dropna().astype(int).value_counts().sort_index().plot(kind="bar")
    plt.title("U2 - Transactions by VisitYear")
    plt.xlabel("VisitYear")
    plt.ylabel("Transactions")
    p = _save_fig(cfg, "fig_u2_year_count")
    year_counts = df["VisitYear"].dropna().astype(int).value_counts().sort_index()
    report_lines += [
        "### U2. Transactions by year (Bar)\n",
        "**Why chosen:** High-level trend and data coverage.\n",
        "**Why this chart:** Bar chart compares discrete year totals clearly.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Highest year={int(year_counts.idxmax())} ({int(year_counts.max())} txns). Lowest year={int(year_counts.idxmin())} ({int(year_counts.min())} txns).\n\n"
    ]

    # U3 Month counts
    plt.figure()
    df["VisitMonth"].dropna().astype(int).value_counts().sort_index().plot(kind="bar")
    plt.title("U3 - Transactions by VisitMonth")
    plt.xlabel("VisitMonth")
    plt.ylabel("Transactions")
    p = _save_fig(cfg, "fig_u3_month_count")
    month_counts = df["VisitMonth"].dropna().astype(int).value_counts().sort_index()
    report_lines += [
        "### U3. Transactions by month (Bar)\n",
        "**Why chosen:** Tourism is seasonal; month distribution matters.\n",
        "**Why this chart:** Bar chart makes month-to-month comparison direct.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Peak month={int(month_counts.idxmax())} ({int(month_counts.max())} txns). Lowest month={int(month_counts.idxmin())} ({int(month_counts.min())} txns).\n\n"
    ]

    # U4 VisitMode distribution
    plt.figure()
    _top_n(df["VisitMode"], n=10).plot(kind="bar")
    plt.title("U4 - VisitMode Distribution (Top 10)")
    plt.xlabel("VisitMode")
    plt.ylabel("Count")
    p = _save_fig(cfg, "fig_u4_visitmode_count")
    report_lines += [
        "### U4. Visit mode distribution (Bar)\n",
        "**Why chosen:** Mode strongly explains behavior & satisfaction.\n",
        "**Why this chart:** Bar chart compares category frequency.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Most common mode = {df['VisitMode'].value_counts(dropna=False).idxmax()}.\n\n"
    ]

    # U5 AttractionType distribution
    plt.figure()
    _top_n(df["AttractionType"], n=15).plot(kind="bar")
    plt.title("U5 - AttractionType Distribution (Top 15)")
    plt.xlabel("AttractionType")
    plt.ylabel("Count")
    p = _save_fig(cfg, "fig_u5_attractiontype_count")
    report_lines += [
        "### U5. Attraction type distribution (Bar)\n",
        "**Why chosen:** Shows what types dominate the catalog.\n",
        "**Why this chart:** Bar chart gives ranking + concentration.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** #Unique types = {df['AttractionType'].nunique(dropna=True)}. Top type = {df['AttractionType'].value_counts().idxmax()}.\n\n"
    ]

    # ==========================
    # 5 BIVARIATE VISUALS
    # ==========================
    report_lines.append("## Bivariate Analysis (5 visuals)\n")

    # B1 Rating by VisitMode boxplot
    b1 = df[df["Rating"].notna() & df["VisitMode"].notna()].copy()
    top_modes = b1["VisitMode"].value_counts().head(6).index.tolist()
    b1 = b1[b1["VisitMode"].isin(top_modes)]
    plt.figure()
    b1.boxplot(column="Rating", by="VisitMode", rot=45)
    plt.title("B1 - Rating by VisitMode (Top 6)")
    plt.suptitle("")
    plt.xlabel("VisitMode")
    plt.ylabel("Rating")
    p = _save_fig(cfg, "fig_b1_rating_by_visitmode_box")
    report_lines += [
        "### B1. Rating vs VisitMode (Boxplot)\n",
        "**Why chosen:** Checks if satisfaction differs across travel modes.\n",
        "**Why this chart:** Boxplot shows median, spread, and outliers.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Highest median mode (top 6) = {b1.groupby('VisitMode')['Rating'].median().idxmax()}.\n\n"
    ]

    # B2 Avg rating by top types
    b2 = df[df["Rating"].notna() & df["AttractionType"].notna()].copy()
    top_types = b2["AttractionType"].value_counts().head(10).index
    avg_by_type = b2[b2["AttractionType"].isin(top_types)].groupby("AttractionType")["Rating"].mean().sort_values(ascending=False)
    plt.figure()
    avg_by_type.plot(kind="bar")
    plt.title("B2 - Average Rating by AttractionType (Top 10 by frequency)")
    plt.xlabel("AttractionType")
    plt.ylabel("Avg Rating")
    p = _save_fig(cfg, "fig_b2_avg_rating_by_type")
    report_lines += [
        "### B2. Rating vs AttractionType (Bar)\n",
        "**Why chosen:** Finds categories that consistently score higher.\n",
        "**Why this chart:** Best for comparing group averages.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Best avg-rated type (top 10 freq) = {avg_by_type.index[0]} (avg={avg_by_type.iloc[0]:.3f}).\n\n"
    ]

    # B3 Avg rating over years
    b3 = df[df["Rating"].notna() & df["VisitYear"].notna()].copy()
    yr_mean = b3.groupby(b3["VisitYear"].astype(int))["Rating"].mean().sort_index()
    plt.figure()
    yr_mean.plot(kind="line", marker="o")
    plt.title("B3 - Average Rating Over Years")
    plt.xlabel("VisitYear")
    plt.ylabel("Avg Rating")
    p = _save_fig(cfg, "fig_b3_avg_rating_over_years")
    report_lines += [
        "### B3. Rating vs Year (Line)\n",
        "**Why chosen:** Detects experience quality trend over time.\n",
        "**Why this chart:** Line chart communicates trend best.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Best year avg rating = {int(yr_mean.idxmax())} (avg={yr_mean.max():.3f}).\n\n"
    ]

    # B4 Avg rating by UserContinent
    b4 = df[df["Rating"].notna() & df["UserContinent"].notna()].copy()
    ucont = b4.groupby("UserContinent")["Rating"].mean().sort_values(ascending=False)
    plt.figure()
    ucont.plot(kind="bar")
    plt.title("B4 - Average Rating by UserContinent")
    plt.xlabel("UserContinent")
    plt.ylabel("Avg Rating")
    p = _save_fig(cfg, "fig_b4_avg_rating_by_usercontinent")
    report_lines += [
        "### B4. Rating vs UserContinent (Bar)\n",
        "**Why chosen:** Tests expectation/culture effect on ratings.\n",
        "**Why this chart:** Easy comparison of means.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Highest avg user continent = {ucont.index[0]} (avg={ucont.iloc[0]:.3f}).\n\n"
    ]

    # B5 Transactions by AttractionContinent
    b5 = df["AttractionContinent"].value_counts(dropna=False)
    plt.figure()
    b5.plot(kind="bar")
    plt.title("B5 - Transactions by AttractionContinent")
    plt.xlabel("AttractionContinent")
    plt.ylabel("Transactions")
    p = _save_fig(cfg, "fig_b5_txn_by_attractioncontinent")
    report_lines += [
        "### B5. Transactions vs AttractionContinent (Bar)\n",
        "**Why chosen:** Shows demand concentration by geography.\n",
        "**Why this chart:** Best for count comparison.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Most visited continent = {b5.idxmax()} (txns={int(b5.max())}).\n\n"
    ]

    # ==========================
    # 5 MULTIVARIATE VISUALS
    # ==========================
    report_lines.append("## Multivariate Analysis (5 visuals)\n")

    # M1 Heatmap avg rating month x mode
    d = df[df["Rating"].notna() & df["VisitMode"].notna() & df["VisitMonth"].notna()].copy()
    top_modes = d["VisitMode"].value_counts().head(6).index
    pivot = d[d["VisitMode"].isin(top_modes)].pivot_table(index="VisitMonth", columns="VisitMode", values="Rating", aggfunc="mean").sort_index()
    plt.figure()
    plt.imshow(pivot.values, aspect="auto")
    plt.title("M1 - Avg Rating Heatmap (Month x VisitMode)")
    plt.xlabel("VisitMode")
    plt.ylabel("VisitMonth")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index.astype(int))
    plt.colorbar(label="Avg Rating")
    p = _save_fig(cfg, "fig_m1_heatmap_month_mode_avg_rating")
    report_lines += [
        "### M1. Avg Rating by Month and VisitMode (Heatmap)\n",
        "**Why chosen:** Finds seasonal *interaction* patterns by mode.\n",
        "**Why this chart:** Heatmap is best for matrix patterns.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Max avg cell ≈ {np.nanmax(pivot.values):.3f}.\n\n"
    ]

    # M2 Heatmap counts user continent vs attraction continent
    d = df[df["UserContinent"].notna() & df["AttractionContinent"].notna()].copy()
    pivot2 = pd.crosstab(d["UserContinent"], d["AttractionContinent"])
    plt.figure()
    plt.imshow(pivot2.values, aspect="auto")
    plt.title("M2 - UserContinent vs AttractionContinent (Counts)")
    plt.xlabel("AttractionContinent")
    plt.ylabel("UserContinent")
    plt.xticks(range(len(pivot2.columns)), pivot2.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot2.index)), pivot2.index)
    plt.colorbar(label="Count")
    p = _save_fig(cfg, "fig_m2_heatmap_usercontinent_attractioncontinent_counts")
    report_lines += [
        "### M2. Origin vs Destination continents (Heatmap)\n",
        "**Why chosen:** Shows travel corridors (who travels where).\n",
        "**Why this chart:** Heatmap for cross-count matrix.\n",
        f"**Output:** {os.path.basename(p)}\n",
        f"**Key insights:** Largest corridor = {pivot2.stack().idxmax()} with {int(pivot2.stack().max())} txns.\n\n"
    ]

    # M3 Multi-line avg rating by month for top 4 modes
    d = df[df["Rating"].notna() & df["VisitMonth"].notna() & df["VisitMode"].notna()].copy()
    top4 = d["VisitMode"].value_counts().head(4).index.tolist()
    plt.figure()
    for mode in top4:
        s = d[d["VisitMode"] == mode].groupby(d["VisitMonth"].astype(int))["Rating"].mean().sort_index()
        plt.plot(s.index, s.values, marker="o", label=mode)
    plt.title("M3 - Avg Rating by Month (Top 4 VisitModes)")
    plt.xlabel("VisitMonth")
    plt.ylabel("Avg Rating")
    plt.legend()
    p = _save_fig(cfg, "fig_m3_lines_month_avg_rating_by_mode")
    report_lines += [
        "### M3. Seasonality by mode (Multi-line)\n",
        "**Why chosen:** Makes mode-wise monthly trends readable.\n",
        "**Why this chart:** Multi-line trend comparison on same scale.\n",
        f"**Output:** {os.path.basename(p)}\n\n"
    ]

    # M4 Stacked bar mode mix by attraction continent
    d = df[df["VisitMode"].notna() & df["AttractionContinent"].notna()].copy()
    top_cont = d["AttractionContinent"].value_counts().head(4).index.tolist()
    d = d[d["AttractionContinent"].isin(top_cont)]
    ct = pd.crosstab(d["AttractionContinent"], d["VisitMode"])
    ct = ct[ct.sum(axis=0).sort_values(ascending=False).head(6).index]
    plt.figure()
    bottom = np.zeros(len(ct.index))
    for col in ct.columns:
        plt.bar(ct.index, ct[col].values, bottom=bottom, label=col)
        bottom += ct[col].values
    plt.title("M4 - VisitMode Mix by AttractionContinent (Stacked)")
    plt.xlabel("AttractionContinent")
    plt.ylabel("Transactions")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    p = _save_fig(cfg, "fig_m4_stacked_visitmode_by_attractioncontinent")
    report_lines += [
        "### M4. VisitMode mix by destination continent (Stacked bar)\n",
        "**Why chosen:** Shows composition differences across continents.\n",
        "**Why this chart:** Stacked bars show mix + totals.\n",
        f"**Output:** {os.path.basename(p)}\n\n"
    ]

    # M5 Scatter year vs rating colored by mode
    d = df[df["Rating"].notna() & df["VisitYear"].notna() & df["VisitMode"].notna()].copy()
    top4 = d["VisitMode"].value_counts().head(4).index.tolist()
    d = d[d["VisitMode"].isin(top4)]
    plt.figure()
    for mode in top4:
        sub = d[d["VisitMode"] == mode]
        plt.scatter(sub["VisitYear"], sub["Rating"], s=8, alpha=0.35, label=mode)
    plt.title("M5 - Rating vs Year (Colored by VisitMode)")
    plt.xlabel("VisitYear")
    plt.ylabel("Rating")
    plt.legend()
    p = _save_fig(cfg, "fig_m5_scatter_year_rating_by_mode")
    report_lines += [
        "### M5. Rating over time by mode (Scatter)\n",
        "**Why chosen:** Shows dispersion & drift not visible in averages.\n",
        "**Why this chart:** Scatter highlights variability patterns.\n",
        f"**Output:** {os.path.basename(p)}\n\n"
    ]

    # ==========================
    # HYPOTHESIS TESTS (3)
    # ==========================
    report_lines.append("## Hypothesis Testing (3 tests)\n")
    report_lines.append("**Note:** Tests use non-missing ratings only.\n\n")

    # H1 Welch t-test (top 2 VisitModes)
    d = df[df["Rating"].notna() & df["VisitMode"].notna()].copy()
    top2 = d["VisitMode"].value_counts().head(2).index.tolist()
    if len(top2) == 2:
        g1 = d[d["VisitMode"] == top2[0]]["Rating"].values
        g2 = d[d["VisitMode"] == top2[1]]["Rating"].values
        t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False, nan_policy="omit")
        report_lines += [
            "### H1. Do top two VisitModes have different mean ratings? (Welch t-test)\n",
            f"- Groups: {top2[0]} vs {top2[1]}\n",
            "- Why: VisitMode is a key driver; mean difference is business-relevant.\n",
            f"- Result: t={t_stat:.4f}, p={p_val:.6f}\n",
            "- Interpretation: p < 0.05 ⇒ significant mean difference.\n\n"
        ]

    # H2 ANOVA (top 3 AttractionTypes)
    d = df[df["Rating"].notna() & df["AttractionType"].notna()].copy()
    top3 = d["AttractionType"].value_counts().head(3).index.tolist()
    if len(top3) == 3:
        groups = [d[d["AttractionType"] == t]["Rating"].values for t in top3]
        f_stat, p_val = stats.f_oneway(*groups)
        report_lines += [
            "### H2. Are mean ratings different across top 3 AttractionTypes? (One-way ANOVA)\n",
            f"- Groups: {top3}\n",
            "- Why: tests multiple category means in one test.\n",
            f"- Result: F={f_stat:.4f}, p={p_val:.6f}\n",
            "- Interpretation: p < 0.05 ⇒ at least one type differs.\n\n"
        ]

    # H3 Chi-square VisitMode vs HighRating
    d = df[df["Rating"].notna() & df["VisitMode"].notna()].copy()
    d["HighRating"] = (d["Rating"] >= 4.0).astype(int)
    tab = pd.crosstab(d["VisitMode"], d["HighRating"])
    if tab.shape[0] >= 2 and tab.shape[1] == 2:
        chi2, p_val, dof, _ = stats.chi2_contingency(tab.values)
        report_lines += [
            "### H3. Is HighRating independent of VisitMode? (Chi-square)\n",
            "- Why: checks association of a KPI label with travel mode.\n",
            f"- Result: chi2={chi2:.4f}, dof={dof}, p={p_val:.6f}\n",
            "- Interpretation: p < 0.05 ⇒ association exists.\n\n"
        ]

    report_path = os.path.join(cfg.out_dir, "eda_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"✅ EDA complete. Report: {report_path}")
    return report_path


def main():
    cfg = Config()
    run_eda(cfg)


if __name__ == "__main__":
    main()