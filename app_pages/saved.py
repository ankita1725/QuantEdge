"""Saved portfolios and runs."""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from app_pages.common import database, storage_description
from database.db import RUN_KINDS, to_jsonable
from visualization import dashboard as D


def render() -> None:
    st.header("Saved results")
    try:
        db = database()
        portfolios, runs_all = db.list_portfolios(), db.list_runs(limit=1000)
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        st.error(f"The database could not be opened: {exc}")
        return
    st.caption(f"Stored in {storage_description()}. Only results and settings are stored, never credentials. "
               "Nothing is encrypted.")

    st.subheader("Portfolios")
    if not portfolios:
        st.info("Nothing saved yet. Use Save this result on any analysis page.")
    else:
        D.render_table(D.portfolio_display_table(portfolios))

    st.subheader("Runs")
    kind = st.selectbox("Show", ("all",) + RUN_KINDS, format_func=lambda k: k.replace("_", " "), key="saved_kind")
    runs = runs_all if kind == "all" else [r for r in runs_all if r["kind"] == kind]
    if not runs:
        st.info("No runs to show.")
        return
    D.render_table(D.runs_display_table(runs))

    ids = [int(r["id"]) for r in runs]
    chosen = st.selectbox("Open run", ids, key="saved_run_id")
    run = db.get_run(int(chosen))
    if run is None:
        st.warning("That run no longer exists.")
        return
    st.markdown(f"**Run #{run['id']}**, {run['kind'].replace('_', ' ')}, saved {run['created_at'][:19].replace('T', ' ')} UTC"
                + (f", label: {run['label']}" if run["label"] else ""))
    if run["disclaimer"]:
        D.render_disclaimer(run["disclaimer"])
    st.caption("Settings")
    st.json(to_jsonable(run["params"]))
    scalars: dict = {}
    for name, value in run["results"].items():
        if isinstance(value, (pd.DataFrame, pd.Series)):
            st.caption(name.replace("_", " "))
            st.dataframe(value.to_frame() if isinstance(value, pd.Series) else value)
        else:
            scalars[name] = value
    if scalars:
        st.caption("Numbers and notes (shown to 4 significant digits; stored values are exact)")
        D.render_table(D.scalar_display_table(to_jsonable(scalars)))

    with st.expander("Delete this run"):
        confirm = st.checkbox(f"I understand run #{run['id']} will be permanently deleted", key=f"del_ok_{run['id']}")
        if st.button("Delete run", key=f"del_{run['id']}", disabled=not confirm):
            db.delete_run(int(run["id"]))
            st.success(f"Run #{run['id']} deleted.")
            st.rerun()
