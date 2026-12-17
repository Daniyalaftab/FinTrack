"""Streamlit entry point for FinTrack AI."""
import logging
import os
import sqlite3
import time
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from fintrack.auth import AuthenticatedSession, RateLimited, login, register
from fintrack.categorization import Classifier, starter_model
from fintrack.database import Database, DatabaseUnavailable
from fintrack.demo import create_demo
from fintrack.planning import ledger_frame
from fintrack.transactions import ValidationError
from fintrack.ui import brand, hero
from fintrack.views import (
    overview, transactions, budgets, analytics, insights, transfer, settings,
)

ROOT = Path(__file__).resolve().parent
PAGES = {
    "Overview": overview,
    "Transactions": transactions,
    "Budgets": budgets,
    "Analytics & simulator": analytics,
    "AI insights": insights,
    "Import & export": transfer,
    "Account settings": settings,
}
NAV_SYMBOLS = ("◫", "↔", "◎", "◩", "✧", "⇅", "⚙")

st.set_page_config(page_title="FinTrack AI", page_icon="📈", layout="wide", initial_sidebar_state="auto")
st.html(ROOT / "fintrack" / "styles.css")


@st.cache_resource
def database(url):
    db = Database(url=url)
    db.initialize()
    return db


def cache_profile(db, user_id):
    snapshot = tuple(tuple(row) for row in db.transactions(user_id))
    ledger = st.session_state.get("ledger")
    if ledger is None or ledger[0] != snapshot:
        ledger = (snapshot, ledger_frame(snapshot))
        st.session_state["ledger"] = ledger
    return ledger[1]


def current_classifier(db, user_id):
    cached = st.session_state.get("personal_classifier")
    row = db.active_model(user_id, cached.version if cached else None)
    if row:
        try:
            cached = Classifier.restore(*row)
        except (KeyError, TypeError, ValueError):
            st.warning("The personal categorizer could not be loaded. The starter model is available.")
            cached = None
        st.session_state["personal_classifier"] = cached
    return cached or starter_model()[0]


def deployment_settings():
    try:
        secrets = st.secrets.to_dict()
    except StreamlitSecretNotFoundError:
        secrets = {}
    host = st.context.headers.get("Host", "").partition(":")[0].lower()
    cloud = (str(os.getenv("FINTRACK_CLOUD", secrets.get("FINTRACK_CLOUD", ""))) == "1"
             or host.endswith(".streamlit.app"))
    url = os.getenv("FINTRACK_DATABASE_URL") or secrets.get("FINTRACK_DATABASE_URL")
    return cloud, url


def authenticate(cloud, url):
    brand()
    left, right = st.columns([1.35, 1], gap="large", vertical_alignment="center")
    with left:
        hero("See where your money goes.",
             "Track income and spending, plan your budgets, and explore what changes could mean for your savings.",
             label="Personal finance", landing=True)
        if st.button("Explore Demo", icon=":material/arrow_outward:", type="primary"):
            demo = create_demo()
            st.session_state.clear()
            st.session_state["demo"] = demo
            st.rerun()
        st.caption("Explore 24 completed months of fictional activity without creating an account.")
    with right, st.container(border=True):
        st.subheader("Sign In or Create Account")
        if notice := st.session_state.pop("auth_notice", ""):
            st.info(notice)
        if cloud and not url:
            st.info("Permanent account storage is unavailable on this deployment. Explore the demo to try FinTrack AI.")
            return
        action = st.segmented_control("Account action", ["Sign in", "Create account"], default="Sign in",
                                      selection_mode="single", label_visibility="collapsed")
        create = action == "Create account"
        with st.form("register" if create else "login", clear_on_submit=True, border=False):
            email = st.text_input("Email address", max_chars=254, autocomplete="email")
            password = st.text_input("Password", type="password", max_chars=128,
                                     autocomplete="new-password" if create else "current-password")
            if create:
                confirmation = st.text_input("Confirm password", type="password", max_chars=128,
                                             autocomplete="new-password")
                st.caption("Use a password with at least 12 characters.")
            if st.form_submit_button("Create account" if create else "Sign in", type="primary", width="stretch"):
                db = database(url)
                try:
                    account = register(db, email, password, confirmation) if create else login(db, email, password)
                except (ValidationError, RateLimited) as error:
                    st.error(str(error))
                else:
                    if account is None:
                        st.error("Email or password is incorrect.")
                    else:
                        now = time.monotonic()
                        st.session_state.clear()
                        st.session_state["auth"] = AuthenticatedSession(account, now, now)
                        st.rerun()


def leave(demo=None):
    if auth := st.session_state.get("auth"):
        auth.revoked = True
    if demo:
        demo.close()
    st.session_state.clear()
    st.rerun()


def main():
    cloud, url = deployment_settings()
    auth = st.session_state.get("auth")
    demo = st.session_state.get("demo")
    now = time.monotonic()
    if auth is not None and (not auth.permits_access(now) or cloud and not url):
        auth.revoked = True
        st.session_state.clear()
        st.session_state["auth_notice"] = "Your session expired. Sign in again."
        auth = None
    if auth is None and demo is None:
        authenticate(cloud, url)
        return
    if demo:
        db, user_id, email = demo, 1, None
    else:
        auth.last_active = now
        db, user_id, email = database(url), auth.account.id, auth.account.email
    with st.sidebar:
        brand()
        st.caption("Fictional guest workspace" if demo else "Private workspace")
        icons = dict(zip(PAGES, NAV_SYMBOLS))
        page = st.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed",
                        format_func=lambda name: f"{icons[name]}  {name}")
        st.divider()
        if demo:
            st.caption("Changes stay in this browser session.")
            if st.button("Reset demo", icon=":material/restart_alt:", width="stretch"):
                replacement = create_demo()
                demo.close()
                st.session_state.clear()
                st.session_state["demo"] = replacement
                st.rerun()
        if st.button("Exit demo" if demo else "Sign out", icon=":material/logout:", width="stretch"):
            leave(demo)
    if notice := st.session_state.pop("notice", ""):
        st.success(notice)
    frame = cache_profile(db, user_id)
    classifier = current_classifier(db, user_id) if page in ("Transactions", "AI insights", "Import & export") else None
    PAGES[page](db, user_id, frame, classifier=classifier, demo=bool(demo), email=email, auth=auth)


try:
    main()
except (DatabaseUnavailable, sqlite3.OperationalError, sqlite3.IntegrityError, OSError) as error:
    logging.error("FinTrack storage operation failed (%s)", type(error).__name__)
    st.error("Storage is temporarily unavailable. Try the action again.")

