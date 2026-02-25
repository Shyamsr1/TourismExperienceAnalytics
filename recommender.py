"""
recommender.py
--------------
Models compared:
1) Popularity baseline
2) Item-based CF (cosine)
3) User-based CF (cosine)

Evaluation:
- Leave-one-out per user (hold out 1 positive interaction), Precision@K and Recall@K
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Config:
    db_path: str = os.environ.get("TOURISM_DB_PATH", os.path.join(os.path.dirname(__file__), "tourism.db"))
    table: str = "tourism_complete"
    out_dir: str = os.environ.get("TOURISM_RECO_DIR", os.path.join(os.path.dirname(__file__), "exports", "recommender"))
    rating_threshold: float = 4.0
    k: int = 5
    min_user_interactions: int = 3
    random_state: int = 42


def load_data(cfg: Config) -> pd.DataFrame:
    conn = sqlite3.connect(cfg.db_path)
    try:
        df = pd.read_sql_query(f"SELECT UserId, AttractionId, Rating, Attraction FROM {cfg.table};", conn)
    finally:
        conn.close()
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    return df[df["UserId"].notna() & df["AttractionId"].notna() & df["Rating"].notna()].copy()


def make_positive(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    pos = df[df["Rating"] >= threshold].drop_duplicates(subset=["UserId", "AttractionId"]).copy()
    return pos


def leave_one_out(pos: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(cfg.random_state)
    counts = pos["UserId"].value_counts()
    keep = counts[counts >= cfg.min_user_interactions].index
    pos = pos[pos["UserId"].isin(keep)].copy()

    test_rows = []
    train_parts = []

    for uid, g in pos.groupby("UserId"):
        hold = rng.choice(g["AttractionId"].values, size=1)[0]
        test_rows.append({"UserId": uid, "AttractionId": hold})
        train_parts.append(g[g["AttractionId"] != hold])

    return pd.concat(train_parts, ignore_index=True), pd.DataFrame(test_rows)


def precision_recall_at_k(recs: Dict[int, List[int]], test: pd.DataFrame, k: int) -> Tuple[float, float]:
    test_map = dict(zip(test["UserId"], test["AttractionId"]))
    hits = 0
    total = 0
    for uid, true_item in test_map.items():
        if uid not in recs:
            continue
        total += 1
        if true_item in recs[uid][:k]:
            hits += 1
    precision = hits / (total * k) if total else 0.0
    recall = hits / total if total else 0.0  # hit-rate@k
    return precision, recall


def popularity(train: pd.DataFrame, k: int) -> Dict[int, List[int]]:
    popular = train["AttractionId"].value_counts().head(500).index.tolist()
    return {uid: popular[:k] for uid in train["UserId"].unique()}


def ui_matrix(train: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(train["UserId"], train["AttractionId"])


def item_based(train: pd.DataFrame, k: int) -> Dict[int, List[int]]:
    ui = ui_matrix(train)
    item_sim = cosine_similarity(ui.T)
    sim = pd.DataFrame(item_sim, index=ui.columns, columns=ui.columns)

    recs = {}
    user_items = {uid: set(ui.columns[ui.loc[uid] > 0]) for uid in ui.index}

    for uid in ui.index:
        owned = user_items[uid]
        scores = pd.Series(0.0, index=sim.index)
        for itm in owned:
            scores += sim[itm]
        scores = scores.drop(list(owned), errors="ignore")
        recs[uid] = scores.sort_values(ascending=False).head(k).index.tolist()
    return recs


def user_based(train: pd.DataFrame, k: int) -> Dict[int, List[int]]:
    ui = ui_matrix(train)
    user_sim = cosine_similarity(ui)
    sim = pd.DataFrame(user_sim, index=ui.index, columns=ui.index)

    recs = {}
    for uid in ui.index:
        neigh = sim[uid].sort_values(ascending=False).index.tolist()
        neigh = [u for u in neigh if u != uid][:50]

        scores = pd.Series(0.0, index=ui.columns)
        for u in neigh:
            scores += ui.loc[u] * sim.loc[u, uid]

        owned = set(ui.columns[ui.loc[uid] > 0])
        scores = scores.drop(list(owned), errors="ignore")
        recs[uid] = scores.sort_values(ascending=False).head(k).index.tolist()
    return recs


def run(cfg: Config) -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)

    df = load_data(cfg)
    pos = make_positive(df, cfg.rating_threshold)
    train, test = leave_one_out(pos, cfg)

    results = []
    pop = popularity(train, cfg.k)
    p, r = precision_recall_at_k(pop, test, cfg.k)
    results.append({"Model": "Popularity", "Precision@K": p, "Recall@K": r})

    ib = item_based(train, cfg.k)
    p, r = precision_recall_at_k(ib, test, cfg.k)
    results.append({"Model": "ItemBasedCosine", "Precision@K": p, "Recall@K": r})

    ub = user_based(train, cfg.k)
    p, r = precision_recall_at_k(ub, test, cfg.k)
    results.append({"Model": "UserBasedCosine", "Precision@K": p, "Recall@K": r})

    res_df = pd.DataFrame(results).sort_values(by=["Recall@K", "Precision@K"], ascending=False)
    best = res_df.iloc[0]["Model"]

    metrics_path = os.path.join(cfg.out_dir, "model_metrics.csv")
    res_df.to_csv(metrics_path, index=False)

    name_map = df.drop_duplicates("AttractionId")[["AttractionId", "Attraction"]].set_index("AttractionId")["Attraction"].to_dict()
    model_map = {"Popularity": pop, "ItemBasedCosine": ib, "UserBasedCosine": ub}

    sample_users = train["UserId"].drop_duplicates().head(10).tolist()
    rows = []
    for uid in sample_users:
        for rank, aid in enumerate(model_map[best].get(uid, []), start=1):
            rows.append({"UserId": uid, "Rank": rank, "AttractionId": aid, "Attraction": name_map.get(aid, ""), "Model": best})

    sample_path = os.path.join(cfg.out_dir, "sample_recommendations.csv")
    pd.DataFrame(rows).to_csv(sample_path, index=False)

    report_path = os.path.join(cfg.out_dir, "recommender_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Recommender System Report\n\n")
        f.write(f"- Positive interaction: Rating >= {cfg.rating_threshold}\n")
        f.write(f"- Evaluation: Leave-one-out per user, Precision@{cfg.k} and Recall@{cfg.k}\n\n")
        f.write("## Model Comparison\n\n")
        f.write(res_df.to_markdown(index=False))
        f.write("\n\n")
        f.write(f"## Best Model\n- **{best}** (highest Recall@K)\n\n")
        f.write("## Insights\n")
        f.write("- If recall is low: dataset is sparse → consider hybrid (type/city/continent features).\n")
        f.write("- Cold-start users: fallback to popularity + filters by region.\n")
        f.write(f"- Sample recommendations: {os.path.basename(sample_path)}\n")

    print("✅ Recommender complete:", report_path)
    return report_path


def main():
    cfg = Config()
    run(cfg)


if __name__ == "__main__":
    main()