"""What-if planning and import/export screens."""
import hashlib
import time
from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .files import IMPORT_FIELDS, export_pdf, export_xlsx, preview_import, read_upload, suggested_mapping
from .planning import scenario_baseline, simulate, totals
from .transactions import ValidationError, export_csv, today
from .ui import chart, filters, header, money, notice, show_table

TEMPLATE = Path(__file__).resolve().parent.parent / "data" / "template.csv"


def _paise(value):
    return int((Decimal(str(value)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def simulator(frame):
    st.subheader("What-if spending and savings")
    st.caption("Project monthly cash flow from your completed months. Adjust the inputs to compare scenarios.")
    current = pd.Period(today(), freq="M")
    history, horizon_widget = st.columns(2)
    history_months = history.selectbox("Look back over", [1, 3, 6, 12], index=1, format_func=lambda n: f"{n} months")
    months = horizon_widget.slider("Months to project", 1, 24, 6)
    count, income, categories = scenario_baseline(frame, current, history_months)
    if not count:
        st.info("Record transactions in a completed month to calculate a baseline.")
        return
    st.caption(f"Baseline uses {count} of {history_months} completed months with activity. "
               "Months with no entries are omitted. A recorded opening balance is inferred from ledger cash flow.")
    starting = totals(frame)[2]
    left, middle, right = st.columns(3)
    base_balance = left.number_input("Starting balance (INR)", value=starting / 100.0, step=100.0, format="%.2f",
                                     min_value=-25_000_000_000.0, max_value=25_000_000_000.0)
    income_change = middle.slider("Change monthly income (%)", -100, 100, 0)
    extra = right.number_input("Extra monthly expense (INR)", min_value=0.0, max_value=1_000_000.0, step=100.0,
                               format="%.2f")
    cuts = {}
    with st.expander("Reduce spending by category", expanded=True):
        for category in sorted(categories):
            cuts[category] = st.slider(f"{category} spending cut (%)", 0, 100, 0, key=f"scenario_{category}",
                                       help=f"Baseline {money(categories[category])} per month.")
    starting_paise = _paise(base_balance)
    result = simulate(income, categories, starting_paise, months, income_change, cuts, _paise(extra))
    fields = (("Monthly income", result.income, income), ("Monthly expenses", result.expenses, sum(categories.values())),
              ("Monthly savings", result.savings, result.baseline_savings),
              ("Ending balance", result.balance, result.baseline_balance))
    for column, (label, value, baseline) in zip(st.columns(4), fields):
        column.metric(label, money(value), delta=money(value - baseline), border=True,
                      delta_color="inverse" if label == "Monthly expenses" else "normal")
    periods = list(range(months + 1))
    figure = go.Figure()
    for label, savings, color in (("Baseline", result.baseline_savings, "#a46a44"),
                                  ("What-if scenario", result.savings, "#ba364f")):
        figure.add_scatter(x=periods, y=[(starting_paise + savings * i) / 100 for i in periods],
                           name=label, mode="lines+markers", line=dict(color=color, width=3),
                           hovertemplate="Month %{x}<br>₹%{y:,.2f}")
    figure.update_xaxes(title_text="Months from starting balance", dtick=max(1, months // 6))
    chart(figure)
    st.caption("The projection carries the same income and expenses forward each month. Scenario changes are temporary.")


def _import_view(db, user_id, classifier):
    st.subheader("Import CSV or Excel")
    st.caption("Upload one worksheet or a UTF-8 CSV up to 2 MiB and 10,000 rows. Use positive INR amounts and ISO dates.")
    st.download_button("Download CSV template", TEMPLATE.read_bytes(), "fintrack-template.csv",
                       mime="text/csv", on_click="ignore")
    upload = st.file_uploader("Transaction file", type=["csv", "xlsx"], max_upload_size=2)
    if upload is None:
        st.session_state.pop("import_parsed", None)
        st.session_state.pop("import_preview", None)
        return
    content = upload.getvalue()
    identity = (upload.name, hashlib.sha256(content).hexdigest())
    cached = st.session_state.get("import_parsed")
    try:
        if cached is None or cached[0] != identity:
            headers, rows = read_upload(upload.name, content)
            cached = (identity, headers, rows)
            st.session_state["import_parsed"] = cached
            st.session_state.pop("import_preview", None)
    except ValidationError as error:
        st.error(str(error))
        return
    _, headers, rows = cached
    defaults = suggested_mapping(headers)
    with st.form(f"map_{identity[1]}", border=True):
        st.subheader("Map file columns")
        mapping = {}
        for field in IMPORT_FIELDS:
            options = [None, *range(len(headers))]
            mapping[field] = st.selectbox(field.title(), options, index=options.index(defaults[field]),
                                          format_func=lambda i: "Unmapped" if i is None else headers[i])
        if st.form_submit_button("Build import preview", type="primary"):
            try:
                batch, errors = preview_import(headers, rows, mapping, classifier)
            except ValidationError as error:
                st.session_state.pop("import_preview", None)
                st.error(str(error))
            else:
                st.session_state["import_preview"] = (identity, batch, errors)
    preview = st.session_state.get("import_preview")
    if preview is None or preview[0] != identity:
        return
    _, batch, errors = preview
    if errors:
        st.error(f"{len(errors):,} invalid rows. Correct the source file before importing.")
        st.dataframe(pd.DataFrame(errors[:100], columns=["Row", "Issue"]), hide_index=True)
        return
    duplicates = db.import_duplicates(user_id, batch)
    st.write(f"{len(batch):,} valid rows · {duplicates:,} already recorded")
    sample = [{**asdict(item), "amount": money(item.paise)} for item, _ in batch[:20]]
    st.dataframe(pd.DataFrame(sample)[["date", "description", "kind", "category", "amount"]], hide_index=True)
    if st.button("Import valid rows", disabled=duplicates == len(batch), type="primary"):
        try:
            inserted, skipped = db.import_expenses(user_id, batch)
        except ValidationError as error:
            st.error(str(error))
        else:
            st.session_state.pop("import_preview", None)
            notice(f"Imported {inserted:,} transactions. Skipped {skipped:,} matching records.")


def _export_view(frame, demo, auth):
    st.subheader("Export a report")
    st.caption("Each report uses the transactions matching these filters.")
    selected, _ = filters(frame, "export", search=True)
    if selected.empty:
        st.info("No transactions are available for this selection.")
        return
    st.caption(f"{len(selected):,} transactions selected")
    show_table(selected.head(15), height=260)
    scope = "Fictional demo data" if demo else "Selected transactions"
    report = st.radio("Report format", ("CSV", "Excel", "PDF summary"), horizontal=True)
    if report == "CSV":
        args = (lambda: export_csv(selected.to_dict("records")), "fintrack-report.csv", "text/csv")
    elif report == "Excel":
        args = (lambda: export_xlsx(selected.to_dict("records")), "fintrack-report.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        args = (lambda: export_pdf(selected, scope), "fintrack-summary.pdf", "application/pdf")
    generate, filename, mime = args

    def authorized_report():
        if auth and not auth.permits_access(time.monotonic()):
            raise PermissionError("Your session expired. Sign in again to download a report.")
        return generate()

    st.download_button(f"Download {report}", authorized_report, filename, mime,
                       on_click="ignore", icon=":material/download:")


def transfer(db, user_id, frame, *, classifier, demo, auth, **_):
    header("Import & export", "Bring in a bank statement or download a filtered financial report.")
    view = st.segmented_control("File action", ("Import", "Export"), default="Import", label_visibility="collapsed")
    if view == "Export":
        _export_view(frame, demo, auth)
    else:
        _import_view(db, user_id, classifier)

