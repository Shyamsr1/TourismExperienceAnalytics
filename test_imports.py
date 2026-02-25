"""
test_imports.py
---------------
Sanity checks:
1) SQLite pipeline runs and creates tourism_complete
2) Expected columns exist
3) Regression, classification, recommender run (smoke tests)
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import shutil

import sqlite as sqlite_pipeline
import train_regression as reg_mod
import train_classification as clf_mod
import recommender as reco_mod

EXPECTED_COLS = {
    "TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitModeId", "VisitMode",
    "AttractionId", "Rating",
    "UserContinentId", "UserRegionId", "UserCountryId", "UserCityId",
    "UserCityName", "UserCountry", "UserRegion", "UserContinent",
    "Attraction", "AttractionAddress", "AttractionCityId",
    "AttractionCityName", "AttractionCountry", "AttractionRegion", "AttractionContinent",
    "AttractionTypeId", "AttractionType"
}


def assert_table_exists(db_path: str, table: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?;",
            (table,)
        ).fetchone()
        assert row is not None, f"Missing table: {table}"
    finally:
        conn.close()


def read_table_columns(db_path: str, table: str) -> set:
    conn = sqlite3.connect(db_path)
    try:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table});").fetchall()]
        return set(cols)
    finally:
        conn.close()


def main():
    tmp = tempfile.mkdtemp(prefix="tourism_tests_")
    try:
        db_path = os.path.join(tmp, "tourism.db")
        export_dir = os.path.join(tmp, "exports")

        cfg = sqlite_pipeline.Config(
            
            excel_dir=os.environ.get(
                
                "TOURISM_EXCEL_DIR",
                os.path.join(os.path.dirname(__file__), "data", "raw")
            ),
            db_path=db_path,
            export_dir=export_dir
        )

        print("1) Running SQLite pipeline...")
        sqlite_pipeline.ensure_pipeline(cfg)

        print("2) Checking final table exists...")
        assert_table_exists(db_path, cfg.final_table)

        print("3) Checking expected columns exist...")
        cols = read_table_columns(db_path, cfg.final_table)
        missing = EXPECTED_COLS - cols
        assert not missing, f"Missing columns: {missing}"

        print("4) Smoke test regression...")
        reg_cfg = reg_mod.Config(db_path=db_path, out_dir=os.path.join(tmp, "reg"))
        reg_mod.train_and_compare(reg_cfg)

        print("5) Smoke test classification...")
        clf_cfg = clf_mod.Config(db_path=db_path, out_dir=os.path.join(tmp, "clf"))
        clf_mod.train_and_compare(clf_cfg)

        print("6) Smoke test recommender...")
        reco_cfg = reco_mod.Config(db_path=db_path, out_dir=os.path.join(tmp, "reco"))
        reco_mod.run(reco_cfg)

        print("\n✅ All sanity checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()