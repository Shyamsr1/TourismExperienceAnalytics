"""
sqlite.py
---------
Pipeline:
Excel files -> SQLite raw tables -> SQLite JOIN (tourism_complete) -> export CSVs

Files expected (default: /mnt/data):
- City.xlsx, Continent.xlsx, Country.xlsx, Mode.xlsx, Region.xlsx
- Transaction.xlsx, Type.xlsx, Updated_Item.xlsx, User.xlsx
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd


@dataclass
class Config:
    excel_dir: str = os.path.join(os.path.dirname(__file__), "data", "raw")
    db_path: str = os.path.join(os.path.dirname(__file__), "tourism.db")
    raw_prefix: str = "raw_"
    final_table: str = "tourism_complete"
    export_dir: str = os.path.join(os.path.dirname(__file__), "exports")


EXCEL_TABLES: Dict[str, str] = {
    "city": "City.xlsx",
    "continent": "Continent.xlsx",
    "country": "Country.xlsx",
    "mode": "Mode.xlsx",
    "region": "Region.xlsx",
    "transaction": "Transaction.xlsx",
    "type": "Type.xlsx",
    "item": "Updated_Item.xlsx",
    "user": "User.xlsx",
}


def _read_excel(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_excels_to_sqlite(cfg: Config) -> None:
    os.makedirs(os.path.dirname(cfg.db_path), exist_ok=True)
    conn = sqlite3.connect(cfg.db_path)
    try:
        for logical_name, filename in EXCEL_TABLES.items():
            file_path = os.path.join(cfg.excel_dir, filename)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Missing Excel: {file_path}")

            df = _read_excel(file_path)
            table_name = f"{cfg.raw_prefix}{logical_name}"
            df.to_sql(table_name, conn, if_exists="replace", index=False)

            print(f"✅ Loaded {filename} -> {table_name} | rows={len(df)} cols={df.shape[1]}")
    finally:
        conn.close()


def create_indexes(cfg: Config) -> None:
    conn = sqlite3.connect(cfg.db_path)
    cur = conn.cursor()
    try:
        cur.executescript(f"""
        CREATE INDEX IF NOT EXISTS idx_tx_user ON {cfg.raw_prefix}transaction(UserId);
        CREATE INDEX IF NOT EXISTS idx_tx_attr ON {cfg.raw_prefix}transaction(AttractionId);
        CREATE INDEX IF NOT EXISTS idx_user_user ON {cfg.raw_prefix}user(UserId);
        CREATE INDEX IF NOT EXISTS idx_item_attr ON {cfg.raw_prefix}item(AttractionId);

        CREATE INDEX IF NOT EXISTS idx_city_city ON {cfg.raw_prefix}city(CityId);
        CREATE INDEX IF NOT EXISTS idx_city_country ON {cfg.raw_prefix}city(CountryId);

        CREATE INDEX IF NOT EXISTS idx_country_country ON {cfg.raw_prefix}country(CountryId);
        CREATE INDEX IF NOT EXISTS idx_country_region ON {cfg.raw_prefix}country(RegionId);

        CREATE INDEX IF NOT EXISTS idx_region_region ON {cfg.raw_prefix}region(RegionId);
        CREATE INDEX IF NOT EXISTS idx_region_continent ON {cfg.raw_prefix}region(ContinentId);

        CREATE INDEX IF NOT EXISTS idx_continent_continent ON {cfg.raw_prefix}continent(ContinentId);

        CREATE INDEX IF NOT EXISTS idx_mode_id ON {cfg.raw_prefix}mode(VisitModeId);
        CREATE INDEX IF NOT EXISTS idx_type_id ON {cfg.raw_prefix}type(AttractionTypeId);
        """)
        conn.commit()
        print("✅ Indexes created")
    finally:
        conn.close()


def build_final_table(cfg: Config) -> None:
    conn = sqlite3.connect(cfg.db_path)
    cur = conn.cursor()
    try:
        cur.executescript(f"""
        DROP TABLE IF EXISTS {cfg.final_table};

        CREATE TABLE {cfg.final_table} AS
        SELECT
            t.TransactionId,
            t.UserId,
            t.VisitYear,
            t.VisitMonth,
            t.VisitMode AS VisitModeId,
            m.VisitMode,
            t.AttractionId,
            t.Rating,

            u.ContinentId AS UserContinentId,
            u.RegionId    AS UserRegionId,
            u.CountryId   AS UserCountryId,
            u.CityId      AS UserCityId,
            uc.CityName   AS UserCityName,
            uco.Country   AS UserCountry,
            ur.Region     AS UserRegion,
            uct.Continent AS UserContinent,

            it.Attraction,
            it.AttractionAddress,
            it.AttractionCityId,
            ac.CityName   AS AttractionCityName,
            aco.Country   AS AttractionCountry,
            ar.Region     AS AttractionRegion,
            act.Continent AS AttractionContinent,

            it.AttractionTypeId,
            ty.AttractionType

        FROM {cfg.raw_prefix}transaction t
        LEFT JOIN {cfg.raw_prefix}mode m
            ON m.VisitModeId = t.VisitMode
        LEFT JOIN {cfg.raw_prefix}user u
            ON u.UserId = t.UserId
        LEFT JOIN {cfg.raw_prefix}item it
            ON it.AttractionId = t.AttractionId
        LEFT JOIN {cfg.raw_prefix}type ty
            ON ty.AttractionTypeId = it.AttractionTypeId

        LEFT JOIN {cfg.raw_prefix}city uc
            ON uc.CityId = u.CityId
        LEFT JOIN {cfg.raw_prefix}country uco
            ON uco.CountryId = u.CountryId
        LEFT JOIN {cfg.raw_prefix}region ur
            ON ur.RegionId = u.RegionId
        LEFT JOIN {cfg.raw_prefix}continent uct
            ON uct.ContinentId = u.ContinentId

        LEFT JOIN {cfg.raw_prefix}city ac
            ON ac.CityId = it.AttractionCityId
        LEFT JOIN {cfg.raw_prefix}country aco
            ON aco.CountryId = ac.CountryId
        LEFT JOIN {cfg.raw_prefix}region ar
            ON ar.RegionId = aco.RegionId
        LEFT JOIN {cfg.raw_prefix}continent act
            ON act.ContinentId = ar.ContinentId
        ;
        """)
        conn.commit()
        rows = cur.execute(f"SELECT COUNT(*) FROM {cfg.final_table};").fetchone()[0]
        print(f"✅ Built {cfg.final_table} | rows={rows}")
    finally:
        conn.close()


def read_final_df(cfg: Config, limit: Optional[int] = None) -> pd.DataFrame:
    conn = sqlite3.connect(cfg.db_path)
    try:
        q = f"SELECT * FROM {cfg.final_table}"
        if limit is not None:
            q += f" LIMIT {int(limit)}"
        return pd.read_sql_query(q + ";", conn)
    finally:
        conn.close()


def export_datasets(cfg: Config) -> Dict[str, str]:
    os.makedirs(cfg.export_dir, exist_ok=True)

    df = read_final_df(cfg)

    out_full = os.path.join(cfg.export_dir, "tourism_complete.csv")
    df.to_csv(out_full, index=False)

    reg = df[df["Rating"].notna()].copy()
    reg["Rating"] = pd.to_numeric(reg["Rating"], errors="coerce")
    reg = reg[reg["Rating"].notna()]
    out_reg = os.path.join(cfg.export_dir, "regression_dataset.csv")
    reg.to_csv(out_reg, index=False)

    clf = reg.copy()
    clf["HighRating"] = (clf["Rating"] >= 4.0).astype(int)
    out_clf = os.path.join(cfg.export_dir, "classification_dataset.csv")
    clf.to_csv(out_clf, index=False)

    paths = {"full": out_full, "regression": out_reg, "classification": out_clf}
    print("✅ Exported CSVs:", paths)
    return paths


def ensure_pipeline(cfg: Optional[Config] = None) -> Config:
    cfg = cfg or Config()
    load_excels_to_sqlite(cfg)
    create_indexes(cfg)
    build_final_table(cfg)
    export_datasets(cfg)
    return cfg


if __name__ == "__main__":
    ensure_pipeline()