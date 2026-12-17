"""Shared Streamlit controls and chart styling."""
from datetime import date
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .transactions import CATEGORIES, INCOME_CATEGORIES, KINDS, format_amount, today

PALETTE = ("#a92d39", "#db6745", "#d08625", "#75374a", "#c35369", "#8f5950", "#e6a765")


def money(paise):
    whole, fraction = format_amount(abs(int(paise))).split(".")
    leading, tail = whole[:-3], whole[-3:]
    groups = []
    while leading:
        groups.insert(0, leading[-2:])
        leading = leading[:-2]
    sign = "−" if paise < 0 else ""
    return f"{sign}₹{','.join([*groups, tail])}.{fraction}"


def brand():
    st.html('<div class="ft-brand"><span class="ft-mark" aria-hidden="true">↗</span>FinTrack AI</div>')


def hero(title, detail, *, label=None, landing=False, summary=None):
    label_html = f'<span class="ft-kicker">{escape(label)}</span>' if label else ""
    aside = ""
    if summary:
        aside = f'<div class="ft-hero-balance"><span>{escape(summary[0])}</span><strong>{escape(summary[1])}</strong></div>'
    css = "ft-hero ft-landing" if landing else "ft-hero"
    st.html(f'<section class="{css}"><div>{label_html}<h1>{escape(title)}</h1>'
            f'<p>{escape(detail)}</p></div>{aside}</section>')


def header(title, detail):
    st.title(title)
    st.caption(detail)


def notice(message):
    st.session_state["notice"] = message
    st.rerun()


def chart(figure, *, height=300, currency_axis="y"):
    figure.update_layout(height=height, margin=dict(l=6, r=14, t=8, b=8),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         legend=dict(orientation="h", y=1, yanchor="bottom", x=0),
                         hoverlabel=dict(namelength=-1))
    if currency_axis == "y":
        figure.update_yaxes(tickprefix="₹", tickformat=",.0f", nticks=5, rangemode="tozero")
    elif currency_axis == "x":
        figure.update_xaxes(tickprefix="₹", tickformat=",.0f", nticks=4)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def trend(frame, *, include_savings=False):
    if frame.empty:
        st.info("Add transactions to see a monthly trend.")
        return
    recent = frame.loc[frame["month"] >= frame["month"].max() - 11]
    monthly = recent.groupby(["month", "kind"])["paise"].sum().unstack(fill_value=0)
    monthly = monthly.reindex(columns=KINDS, fill_value=0)
    grid = pd.period_range(monthly.index[0], monthly.index[-1], freq="M")
    figure = go.Figure()
    line_colors = {"Income": "#b26739", "Expenses": "#bd344c"}
    monthly = monthly.rename(columns={"Expense": "Expenses"})
    if include_savings:
        monthly["Net savings"] = monthly["Income"] - monthly["Expenses"]
        line_colors["Net savings"] = "#537f6b"
    for name, color in line_colors.items():
        series = monthly[name]
        figure.add_scatter(x=grid.to_timestamp(), y=series.reindex(grid) / 100, mode="lines+markers",
                           name=name,
                           line=dict(color=color, width=3), marker=dict(size=7),
                           hovertemplate="%{x|%b %Y}<br>₹%{y:,.2f}")
    figure.update_xaxes(tickformat="%b %y", nticks=6, showgrid=False)
    chart(figure)


def category_chart(frame):
    expenses = frame.loc[frame["kind"] == "Expense"]
    if expenses.empty:
        st.info("No expenses in this selection.")
        return
    spending = expenses.groupby("category")["paise"].sum().sort_values(ascending=False)
    figure = go.Figure(go.Pie(labels=spending.index, values=spending / 100, hole=.72, sort=False,
                              textinfo="none", marker_colors=PALETTE,
                              hovertemplate="%{label}<br>₹%{value:,.2f} (%{percent})<extra></extra>"))
    chart(figure, currency_axis=None)


def show_table(frame, *, height=360):
    shown = frame.loc[:, ["date", "description", "kind", "category", "paise", "anomaly"]].copy()
    shown["paise"] = shown["paise"].map(money)
    st.dataframe(shown, hide_index=True, height=height, width="stretch", column_config={
        "date": "Date", "description": "Description", "kind": "Type", "category": "Category",
        "paise": "Amount (INR)", "anomaly": "Unusual",
    })


def filters(frame, key, *, search=False, default_start=None):
    left, middle, right = st.columns([1, 1.25, 1.1])
    dates = left.date_input("Date range", value=(default_start, today()) if default_start else (),
                            min_value=date(2000, 1, 1), max_value=today(), key=f"{key}_dates")
    categories = middle.multiselect("Categories", list(dict.fromkeys((*CATEGORIES, *INCOME_CATEGORIES))),
                                    placeholder="All categories", key=f"{key}_categories")
    if search:
        term = right.text_input("Search descriptions", max_chars=120, key=f"{key}_search").strip()
    else:
        term = ""
    kind = st.selectbox("Transaction type", ("All", *KINDS), key=f"{key}_kind") if search else "All"
    if len(dates) == 1:
        st.caption("Choose an end date to apply the date range.")
    category_view = frame.loc[frame["category"].isin(categories)] if categories else frame
    result = category_view
    if len(dates) == 2:
        result = result.loc[result["date"].between(*(day.isoformat() for day in dates))]
    if term:
        result = result.loc[result["description"].str.contains(term, case=False, regex=False)]
    if kind != "All":
        result = result.loc[result["kind"] == kind]
    return result, category_view


