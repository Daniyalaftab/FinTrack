"""Streamlit dashboard, ledger editor, and monthly budgets."""
from datetime import date


import pandas as pd

import streamlit as st

from .planning import budget_rows, recurring_expenses, totals
from .transactions import (
    CATEGORIES, INCOME_CATEGORIES, KINDS, ValidationError, format_amount, parse_amount, today, validate_expense,
)
from .insights_view import insights
from .tools_view import simulator, transfer

from .ui import category_chart, filters, header, hero, money, notice, show_table, trend

def overview(db, user_id, frame, *, demo, **_):
    current = pd.Period(today(), freq="M")
    balance = totals(frame)[2]
    hero("Spending overview", "Follow the money coming in, going out, and available for your goals.",
         label="Demo · fictional activity" if demo else "Your workspace",
         summary=("Recorded balance · all time", money(balance)))
    filtered, comparable = filters(frame, "overview", default_start=(current - 5).start_time.date())
    income, spent, net = totals(filtered)
    fields = [("Total income", money(income)), ("Total expenses", money(spent)), ("Net savings", money(net)),
              ("Savings rate", f"{net / income:.1%}" if income else "—")]
    with st.container(key="overview_metrics"):
        for column, (label, value) in zip(st.columns(4), fields):
            column.metric(label, value, border=True)
    left, right = st.columns([1.65, 1])
    with left, st.container(border=True):
        st.subheader("Cash flow")
        trend(filtered)
        st.caption("Up to 12 months. The current month is in progress.")
    with right, st.container(border=True):
        st.subheader("Spending by category")
        category_chart(filtered)
    prior = comparable.loc[comparable["month"] == current - 2]
    latest = comparable.loc[comparable["month"] == current - 1]
    budget_data = budget_rows(frame, current, db.budgets(user_id, str(current)))
    first, second = st.columns(2)
    with first, st.container(border=True):
        st.subheader("Completed-month comparison")
        if prior.empty or latest.empty:
            st.caption("Record transactions in the two latest completed months to compare spending.")
        else:
            newest, older = totals(latest)[1], totals(prior)[1]
            st.metric((current - 1).strftime("%B spending"), money(newest),
                      delta=money(newest - older), delta_color="inverse")
            st.caption(f"Compared with {(current - 2).strftime('%B %Y')} · {money(older)} · category filter applied.")
    with second, st.container(border=True):
        st.subheader("This month’s budgets")
        if budget_data:
            allocated = sum(row[1] for row in budget_data)
            used = sum(row[2] for row in budget_data)
            st.progress(min(1.0, used / allocated), text=f"{money(used)} used of {money(allocated)}")
            st.caption(f"{sum(row[2] >= row[1] for row in budget_data)} categories at or over budget.")
        else:
            st.caption("Set monthly category limits in Budgets.")
    st.subheader("Recent transactions")
    if filtered.empty:
        st.info("No transactions in this selection.")
    else:
        show_table(filtered.head(7), height=min(295, 45 + len(filtered.head(7)) * 35))


def _record_fields(prefix, kind, record=None):
    chosen_date = st.date_input("Date", value=date.fromisoformat(record["date"]) if record else today(),
                                min_value=date(2000, 1, 1), max_value=today(), key=f"{prefix}_date")
    description = st.text_input("Description", value=record["description"] if record else "", max_chars=120,
                                key=f"{prefix}_description")
    amount = st.text_input("Amount (INR)", value=format_amount(record["paise"]) if record else "",
                           placeholder="249.50", max_chars=15, key=f"{prefix}_amount")
    choices = ("Auto", *(CATEGORIES if kind == "Expense" else INCOME_CATEGORIES))
    default = record["category"] if record and record["category"] in choices else "Auto"
    category = st.selectbox("Category", choices, index=choices.index(default), key=f"{prefix}_{kind}_category")
    reviewed = False
    if record and kind == "Expense":
        reviewed = st.checkbox("Use this category as reviewed training feedback", key=f"{prefix}_review")
    return (chosen_date.isoformat() if chosen_date else "", description, amount, category, kind), reviewed


def _add_transaction(db, user_id, classifier):
    with st.expander("Add a transaction"):
        kind = st.radio("Type for new transaction", KINDS, horizontal=True, key="add_kind")
        with st.form("add", clear_on_submit=True, border=False):
            fields, _ = _record_fields("add", kind)
            if st.form_submit_button("Save transaction", type="primary", icon=":material/add:"):
                try:
                    expense = validate_expense(*fields, predictor=classifier)
                    db.add_transaction(user_id, expense)
                except ValidationError as error:
                    st.error(str(error))
                else:
                    extra = ""
                    if expense.prediction:
                        prediction = expense.prediction
                        confidence = f", {prediction.confidence:.0%} model confidence" if prediction.confidence else ""
                        extra = f" Suggested category {prediction.category} ({prediction.source}{confidence})."
                    notice(f"Transaction added.{extra}")


def _edit_transaction(db, user_id, shown, classifier):
    with st.expander("Edit, review, or delete a transaction"):
        options = shown.set_index("id").to_dict("index")
        choice = st.selectbox(
            "Choose a transaction from this page", options, index=None, key="edit_choice",
            format_func=lambda key: f"{options[key]['date']} · {options[key]['description']} · #{key}",
        )
        if choice is None:
            return
        record = options[choice]
        if record["predicted_category"]:
            score = record["confidence"]
            confidence = f" · {score:.0%} model confidence" if pd.notna(score) else ""
            st.caption(f"Suggested {record['predicted_category']} · {record['prediction_source']}{confidence}"
                       f" · {record['model_version']}")
        if record["reviewed"]:
            st.caption("The current category is marked as reviewed.")
        kind = st.radio("Type for this transaction", KINDS, index=KINDS.index(record["kind"]),
                        horizontal=True, key=f"edit_kind_{choice}")
        with st.form(f"edit_{choice}", border=False):
            fields, reviewed = _record_fields(f"edit_{choice}", kind, record)
            if st.form_submit_button("Save changes", type="primary"):
                try:
                    if reviewed and fields[3] == "Auto":
                        raise ValidationError("Select a category to submit reviewed feedback.")
                    expense = validate_expense(*fields, predictor=classifier, reviewed=reviewed)
                    saved = db.edit_expense(user_id, choice, expense)
                except ValidationError as error:
                    st.error(str(error))
                else:
                    notice("Transaction saved." if saved else "This transaction is no longer available.")
        with st.form(f"delete_{choice}", clear_on_submit=True, border=False):
            confirmed = st.checkbox("Permanently delete this transaction")
            if st.form_submit_button("Delete transaction"):
                if confirmed:
                    removed = db.delete_expense(user_id, choice)
                    notice("Transaction deleted." if removed else "This transaction is no longer available.")
                else:
                    st.error("Confirm deletion before continuing.")


def transactions(db, user_id, frame, *, classifier, **_):
    header("Transactions", "Add income or expenses, review categories, and update your ledger.")
    _add_transaction(db, user_id, classifier)
    filtered, _ = filters(frame, "ledger", search=True)
    sort, unusual = st.columns(2)
    order = sort.selectbox("Sort by", ("Newest first", "Oldest first", "Highest amount", "Lowest amount"))
    if unusual.checkbox("Only unusual expenses"):
        filtered = filtered.loc[filtered["anomaly"]]
    if filtered.empty:
        st.info("No transactions match. Add a transaction or adjust the filters.")
        return
    sort_field = "paise" if "amount" in order else "date"
    ascending = order in ("Oldest first", "Lowest amount")
    filtered = filtered.sort_values([sort_field, "id"], ascending=ascending)
    page_count = (len(filtered) - 1) // 50 + 1
    page = st.selectbox("Page", range(1, page_count + 1)) if page_count > 1 else 1
    shown = filtered.iloc[(page - 1) * 50:page * 50]
    st.caption(f"{len(filtered):,} matching transactions")
    show_table(shown)
    _edit_transaction(db, user_id, shown, classifier)


def budgets(db, user_id, frame, **_):
    header("Budgets", "Set category limits and compare your progress against last month.")
    current = pd.Period(today(), freq="M")
    month = st.selectbox("Budget month", [current + 1 - offset for offset in range(26)], index=1,
                         format_func=lambda value: value.strftime("%B %Y"))
    saved = db.budgets(user_id, str(month))
    rows = budget_rows(frame, month, saved)
    total = sum(row[1] for row in rows)
    spent = sum(row[2] for row in rows)
    for column, (label, value) in zip(st.columns(3), [("Total budget", total), ("Spent in budgeted categories", spent),
                                                      ("Remaining", total - spent)]):
        column.metric(label, money(value), border=True)
    with st.expander("Set or change a budget", expanded=not bool(rows)):
        category = st.selectbox("Budget category", CATEGORIES)
        with st.form(f"budget_{month}_{category}", border=False):
            amount = st.text_input("Monthly limit (INR)", value=format_amount(saved[category]) if category in saved else "",
                                   max_chars=15)
            if st.form_submit_button("Save budget", type="primary"):
                try:
                    db.save_budget(user_id, str(month), category, parse_amount(amount))
                except ValidationError as error:
                    st.error(str(error))
                else:
                    notice("Budget saved.")
    for category, limit, used, previous in rows:
        with st.container(border=True):
            st.subheader(category)
            ratio = used / limit
            st.progress(min(1.0, ratio), text=f"{money(used)} of {money(limit)} · {ratio:.0%} used")
            st.caption(f"Remaining {money(limit - used)} · previous calendar month {money(previous)}")
            if ratio >= 1:
                st.warning("Over budget." if ratio > 1 else "Budget reached.")
            elif ratio >= .8:
                st.info("Approaching your budget limit.")
    if rows:
        with st.expander("Remove a budget"), st.form("remove_budget", border=False, clear_on_submit=True):
            category = st.selectbox("Budget to remove", list(saved))
            confirmed = st.checkbox("Confirm removal")
            if st.form_submit_button("Remove budget"):
                if confirmed:
                    db.delete_budget(user_id, str(month), category)
                    notice("Budget removed.")
                else:
                    st.error("Confirm removal before continuing.")


def analytics(db, user_id, frame, **_):
    header("Analytics & simulator", "Explore recurring expenses and compare hypothetical spending and savings.")
    view = st.segmented_control("Analytics view", ("Spending patterns", "What-if simulator"),
                                default="Spending patterns", label_visibility="collapsed")
    if view == "What-if simulator":
        simulator(frame)
        return
    selected, _ = filters(frame, "analytics")
    left, right = st.columns([1.5, 1])
    with left, st.container(border=True):
        st.subheader("Income, expenses, and savings")
        trend(selected, include_savings=True)
    with right, st.container(border=True):
        st.subheader("Highest spending categories")
        category_chart(selected)
    st.subheader("Recurring expenses")
    recurring = recurring_expenses(frame)
    st.caption("Possible monthly subscriptions and bills based on the last six completed months of your full ledger.")
    if recurring:
        values = [(name, money(amount), months) for name, amount, months in recurring[:30]]
        st.dataframe(pd.DataFrame(values, columns=["Description", "Typical amount", "Months seen"]), hide_index=True)
    else:
        st.info("No recurring expenses detected. A pattern needs at least three completed months.")


def settings(db, user_id, frame, *, demo, email, **_):
    header("Account settings", "Review your workspace, storage, and display preferences.")
    if demo:
        st.info("This demo uses fictional data in a private, temporary guest workspace. Reset it from the sidebar.")
    else:
        st.text(f"Signed in as {email}")
        st.write("Persistent PostgreSQL storage" if db.url else "Local SQLite storage")
        st.caption("Sessions expire after 30 minutes of inactivity or eight hours from sign-in.")
    st.subheader("Appearance")
    st.write("Choose Light, Dark, or System in the Streamlit menu at the top right.")

