"""
app.py (Streamlit)
------------------
Tabs:
- Data Overview
- EDA
- Regression
- Classification
- Recommender
- Downloads
"""

from __future__ import annotations

import os
import sqlite3
import pandas as pd
import streamlit as st

import sqlite as sqlite_pipeline
import eda as eda_mod
import train_regression as reg_mod
import train_classification as clf_mod
import recommender as reco_mod
import report_pdf as pdf_mod

from pathlib import Path

APP_DIR = os.path.dirname(__file__)


def _file(path: str) -> str:
    return os.path.join(APP_DIR, path)


@st.cache_data(show_spinner=False)
def load_df(db_path: str, table: str = "tourism_complete") -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {table};", conn)
    finally:
        conn.close()
    return df


def main():
    st.set_page_config(page_title="Tourism Analytics Suite", layout="wide")
    st.title("Tourism Analytics Suite (SQLite → EDA → ML → Recommender)")

    # =========================================================
    # SESSION STATE INITIALIZATION
    # =========================================================
    for key, default in {
        "pipeline_built": False,
        "last_excel_dir": None,
        "last_pipeline_run_ts": None,
        "eda_done": False,
        "eda_last_run_ts": None,
        "eda_last_db_path": None,
        "reg_done": False,
        "reg_last_run_ts": None,
        "reg_last_db_path": None,
        "clf_done": False,
        "clf_last_run_ts": None,
        "clf_last_db_path": None,
        "clf_last_threshold": None,
        "reco_done": False,
        "reco_last_run_ts": None,
        "reco_last_db_path": None,
        "reco_last_k": None,
        "reco_last_rating_threshold": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    # =========================================================
    # EXCEL DIRECTORY RESOLUTION
    # =========================================================
    default_excel_dir = os.environ.get("TOURISM_EXCEL_DIR", "")

    if not default_excel_dir:
        candidate_dirs = [
            Path(APP_DIR) / "data" / "raw",
            Path(APP_DIR).parent / "data" / "raw",
            Path.cwd() / "data" / "raw",
            Path(APP_DIR) / "data",
            Path(APP_DIR).parent / "data",
            Path.cwd() / "data",
        ]
        for d in candidate_dirs:
            if d.exists():
                default_excel_dir = str(d.resolve())
                break

    st.sidebar.header("Controls")

    excel_dir_ui = st.sidebar.text_input(
        "Excel folder (TOURISM_EXCEL_DIR)",
        value=default_excel_dir,
        help="Folder containing Transaction.xlsx, User.xlsx, City.xlsx, etc."
    )

    # If Excel folder changed → allow rebuild
    if st.session_state.last_excel_dir is None:
        st.session_state.last_excel_dir = excel_dir_ui
    elif excel_dir_ui != st.session_state.last_excel_dir:
        st.session_state.pipeline_built = False
        st.session_state.last_excel_dir = excel_dir_ui

    os.environ["TOURISM_EXCEL_DIR"] = excel_dir_ui

    cfg_sqlite = sqlite_pipeline.Config(
        excel_dir=excel_dir_ui,
        db_path=os.environ.get("TOURISM_DB_PATH", _file("tourism.db")),
        export_dir=os.environ.get("TOURISM_EXPORT_DIR", _file("exports")),
    )

    # =========================================================
    # PIPELINE BUTTON
    # =========================================================
    if st.session_state.pipeline_built and os.path.exists(cfg_sqlite.db_path):
        st.sidebar.info("Pipeline already built. Change Excel path to re-enable.")

    build_clicked = st.sidebar.button(
        "Build / Refresh SQLite + Exports",
        width="stretch",
        disabled=st.session_state.pipeline_built and os.path.exists(cfg_sqlite.db_path),
    )

    if build_clicked:
        with st.spinner("Building SQLite pipeline..."):
            sqlite_pipeline.ensure_pipeline(cfg_sqlite)
            load_df.clear()

        st.session_state.pipeline_built = True
        st.session_state.last_pipeline_run_ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        st.success("Pipeline completed.")
        st.sidebar.caption(f"Last refresh: {st.session_state.last_pipeline_run_ts}")

    if not os.path.exists(cfg_sqlite.db_path):
        st.info("Click **Build / Refresh SQLite + Exports** to create dataset.")
        st.stop()

    df = load_df(cfg_sqlite.db_path)

    tabs = st.tabs([
        "Data Overview",
        "EDA",
        "Regression",
        "Classification",
        "Recommender",
        "Downloads"
    ])

    # =========================================================
    # DATA OVERVIEW
    # =========================================================
    with tabs[0]:
        st.subheader("Merged Dataset Preview")
        st.write(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]:,}")
        st.dataframe(df.head(50), width="stretch")

    # =========================================================
    # EDA
    # =========================================================
    with tabs[1]:
        st.subheader("EDA (15 visuals + 3 hypothesis tests)")
        eda_cfg = eda_mod.Config(
            db_path=cfg_sqlite.db_path,
            out_dir=_file("exports/eda")
        )

        if st.session_state.eda_last_db_path != cfg_sqlite.db_path:
            st.session_state.eda_done = False
            st.session_state.eda_last_db_path = cfg_sqlite.db_path

        run_eda = st.button(
            "Run EDA",
            width="stretch",
            disabled=st.session_state.eda_done
        )

        if run_eda:
            with st.spinner("Running EDA..."):
                eda_mod.run_eda(eda_cfg)

            st.session_state.eda_done = True
            st.session_state.eda_last_run_ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            st.success("EDA complete.")
            st.caption(f"Last run: {st.session_state.eda_last_run_ts}")

    # =========================================================
    # REGRESSION
    # =========================================================
    with tabs[2]:
        st.subheader("Regression (Predict Rating)")
        reg_cfg = reg_mod.Config(
            db_path=cfg_sqlite.db_path,
            out_dir=_file("exports/regression")
        )

        if st.session_state.reg_last_db_path != cfg_sqlite.db_path:
            st.session_state.reg_done = False
            st.session_state.reg_last_db_path = cfg_sqlite.db_path

        train_reg = st.button(
            "Train Regression Models",
            width="stretch",
            disabled=st.session_state.reg_done
        )

        if train_reg:
            with st.spinner("Training regression models..."):
                reg_mod.train_and_compare(reg_cfg)

            st.session_state.reg_done = True
            st.success("Regression complete.")

    # =========================================================
    # CLASSIFICATION
    # =========================================================
    with tabs[3]:
        st.subheader("Classification (HighRating)")
        clf_cfg = clf_mod.Config(
            db_path=cfg_sqlite.db_path,
            out_dir=_file("exports/classification")
        )

        clf_cfg.threshold = st.slider("HighRating threshold", 1.0, 5.0, float(clf_cfg.threshold), 0.5)

        train_clf = st.button(
            "Train Classification Models",
            width="stretch"
        )

        if train_clf:
            with st.spinner("Training classification models..."):
                clf_mod.train_and_compare(clf_cfg)
            st.success("Classification complete.")

    # =========================================================
    # RECOMMENDER
    # =========================================================
    with tabs[4]:
        st.subheader("Recommender System")

        reco_cfg = reco_mod.Config(
            db_path=cfg_sqlite.db_path,
            out_dir=_file("exports/recommender")
        )

        reco_cfg.k = st.slider("K (Top-N)", 3, 20, int(reco_cfg.k))
        reco_cfg.rating_threshold = st.slider("Positive rating threshold", 1.0, 5.0, float(reco_cfg.rating_threshold), 0.5)

        run_reco = st.button("Run Recommender Evaluation", width="stretch")

        if run_reco:
            with st.spinner("Evaluating recommenders..."):
                reco_mod.run(reco_cfg)
            st.success("Recommender complete.")

    # =========================================================
    # DOWNLOADS + FULL PDF REPORT
    # =========================================================
    with tabs[5]:
        st.subheader("Download Artifacts")

        pdf_path = _file("exports/tourism_full_report.pdf")

        summary = {
            "excel_dir": excel_dir_ui,
            "db_path": cfg_sqlite.db_path,
            "rows": f"{df.shape[0]:,}",
            "cols": f"{df.shape[1]:,}",
        }

        if st.button("Generate Full PDF Report", width="stretch"):
            with st.spinner("Generating PDF report..."):
                cfg_pdf = pdf_mod.PDFReportConfig(
                    export_root=_file("exports"),
                    out_pdf_path=pdf_path,
                )
                pdf_mod.generate_full_report_pdf(cfg_pdf, dataset_summary=summary)
            st.success("PDF report generated.")

        if os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="Download Full PDF Report",
                    data=f,
                    file_name="tourism_full_report.pdf",
                    mime="application/pdf",
                    width="stretch",
                )


if __name__ == "__main__":
    main()