"""Account-scoped SQLite and PostgreSQL storage with additive migrations."""
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from .transactions import CATEGORIES, MAX_TRANSACTIONS, Expense, ValidationError, normalized_identity

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "fintrack.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    salt BLOB NOT NULL,
    password_hash BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS auth_attempts (
    scope TEXT NOT NULL,
    attempted_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS auth_attempt_scope ON auth_attempts (scope, attempted_at);
CREATE INDEX IF NOT EXISTS auth_attempt_time ON auth_attempts (attempted_at);
CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    spent_on TEXT NOT NULL,
    description TEXT NOT NULL,
    paise INTEGER NOT NULL CHECK (paise BETWEEN 1 AND 100000000),
    category TEXT NOT NULL,
    import_key TEXT,
    UNIQUE(user_id, import_key)
);
CREATE INDEX IF NOT EXISTS expenses_user_date ON expenses (user_id, spent_on DESC, id DESC);
CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY);
"""

MIGRATION_1 = """
ALTER TABLE expenses ADD COLUMN kind TEXT NOT NULL DEFAULT 'Expense' CHECK (kind IN ('Income', 'Expense'));
ALTER TABLE expenses ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 0 CHECK (reviewed IN (0, 1));
ALTER TABLE expenses ADD COLUMN predicted_category TEXT;
ALTER TABLE expenses ADD COLUMN prediction_source TEXT;
ALTER TABLE expenses ADD COLUMN confidence REAL CHECK (confidence BETWEEN 0 AND 1);
ALTER TABLE expenses ADD COLUMN model_version TEXT;
ALTER TABLE expenses ADD COLUMN predicted_at BIGINT;
CREATE INDEX IF NOT EXISTS prediction_window ON expenses (user_id, model_version, predicted_at, id);
CREATE TABLE budgets (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    month TEXT NOT NULL,
    category TEXT NOT NULL,
    paise INTEGER NOT NULL CHECK (paise BETWEEN 1 AND 100000000),
    PRIMARY KEY (user_id, month, category)
);
CREATE TABLE category_models (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    version TEXT NOT NULL,
    trained_at BIGINT NOT NULL,
    active INTEGER NOT NULL CHECK (active IN (0, 1)),
    report TEXT NOT NULL,
    model TEXT,
    PRIMARY KEY (user_id, version)
);
CREATE UNIQUE INDEX category_model_active ON category_models (user_id) WHERE active=1;
"""

INSERT = """
INSERT INTO expenses (user_id, spent_on, description, paise, category, kind,
    reviewed, predicted_category, prediction_source, confidence, model_version, predicted_at, import_key)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


class DatabaseUnavailable(RuntimeError):
    """The application cannot connect to or use its configured database."""


class _Row(tuple):
    def __getitem__(self, key):
        return super().__getitem__(self.columns[key] if isinstance(key, str) else key)


def _postgres_row(cursor):
    columns = {column.name: index for index, column in enumerate(cursor.description or ())}

    def make_row(values):
        row = _Row(values)
        row.columns = columns
        return row

    return make_row


class _PostgresQueries:
    """Translate the shared SQL parameter style for psycopg."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, statement, params=()):
        return self.connection.execute(statement.replace("?", "%s"), params)

    def executemany(self, statement, params):
        with self.connection.cursor() as cursor:
            cursor.executemany(statement.replace("?", "%s"), params)


def _values(expense):
    prediction = expense.prediction
    return (expense.date, expense.description, expense.paise, expense.category, expense.kind,
            int(expense.reviewed), prediction.category if prediction else None,
            prediction.source if prediction else None, prediction.confidence if prediction else None,
            prediction.version if prediction else None, time.time_ns() if prediction else None)


def _import_key(expense, occurrence):
    identity = (*normalized_identity(expense), occurrence)
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


class Database:
    def __init__(self, path: Path | str | None = None, *, url=None):
        self.url = url or (os.getenv("FINTRACK_DATABASE_URL") if path is None else None)
        self.path = None if self.url else Path(path or os.getenv("FINTRACK_DB") or DEFAULT_DB).resolve()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self, write=False):
        if self.url:
            try:
                import psycopg
            except ImportError:
                raise DatabaseUnavailable("PostgreSQL driver is missing.") from None
            try:
                with psycopg.connect(self.url, connect_timeout=5, row_factory=_postgres_row) as connection:
                    connection.execute("SET LOCAL statement_timeout = '10s'")
                    yield _PostgresQueries(connection)
            except psycopg.IntegrityError:
                raise sqlite3.IntegrityError("Database constraint violation.") from None
            except (psycopg.OperationalError, psycopg.ProgrammingError, psycopg.errors.QueryCanceled):
                raise DatabaseUnavailable("PostgreSQL operation failed.") from None
            return

        with self._sqlite(write) as connection:
            yield connection

    def _open_sqlite(self):
        return sqlite3.connect(self.path, timeout=10)

    @contextmanager
    def _sqlite(self, write):
        connection = self._open_sqlite()
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        schema = SCHEMA
        if self.url:
            schema = (schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
                      .replace("id INTEGER PRIMARY KEY", "id BIGSERIAL PRIMARY KEY")
                      .replace("user_id INTEGER", "user_id BIGINT").replace("BLOB", "BYTEA"))
        else:
            with self.connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
        with self.connect(write=True) as connection:
            if self.url:
                connection.execute("SELECT pg_advisory_xact_lock(81048213)")
            for statement in schema.split(";"):
                if statement.strip():
                    connection.execute(statement)
            applied = connection.execute("SELECT version FROM schema_migrations WHERE version=1").fetchone()
            if not applied:
                migration = MIGRATION_1.replace("user_id INTEGER", "user_id BIGINT") if self.url else MIGRATION_1
                for statement in migration.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute("INSERT INTO schema_migrations VALUES (1)")

    def lock_auth(self, connection):
        if self.url:
            connection.execute("SELECT pg_advisory_xact_lock(81048214)")

    def _lock_user(self, connection, user_id):
        if self.url:
            connection.execute("SELECT id FROM users WHERE id=? FOR UPDATE", (user_id,))

    def expenses(self, user_id: int):
        """Legacy expense view retained for existing callers."""
        with self.connect() as connection:
            return connection.execute(
                """SELECT id, spent_on AS date, description, paise, category
                   FROM expenses WHERE user_id=? AND kind='Expense' ORDER BY spent_on DESC, id DESC""",
                (user_id,),
            ).fetchall()

    def transactions(self, user_id):
        with self.connect() as connection:
            return connection.execute(
                """SELECT id, spent_on AS date, description, paise, category, kind, reviewed,
                          predicted_category, prediction_source, confidence, model_version
                   FROM expenses WHERE user_id=? ORDER BY spent_on DESC, id DESC""", (user_id,),
            ).fetchall()

    @staticmethod
    def _check_capacity(connection, user_id: int, added: int):
        count = connection.execute("SELECT COUNT(*) FROM expenses WHERE user_id=?", (user_id,)).fetchone()[0]
        if count + added > MAX_TRANSACTIONS:
            raise ValidationError(f"An account can store up to {MAX_TRANSACTIONS:,} transactions.")

    @staticmethod
    def _check_duplicate(connection, user_id, expense, exclude_id=0):
        match = connection.execute(
            """SELECT description FROM expenses
               WHERE user_id=? AND spent_on=? AND paise=? AND kind=? AND id<>?""",
            (user_id, expense.date, expense.paise, expense.kind, exclude_id),
        )
        if any(row[0].casefold() == expense.description.casefold() for row in match):
            raise ValidationError("A matching transaction already exists.")

    def add_expense(self, user_id: int, expense: Expense):
        # Existing API permits separate manual occurrences. The transaction UI uses add_transaction.
        self._add(user_id, expense, prevent_duplicate=False)

    def add_transaction(self, user_id: int, expense: Expense):
        self._add(user_id, expense, prevent_duplicate=True)

    def _add(self, user_id, expense, prevent_duplicate):
        with self.connect(write=True) as connection:
            self._lock_user(connection, user_id)
            self._check_capacity(connection, user_id, 1)
            if prevent_duplicate:
                self._check_duplicate(connection, user_id, expense)
            connection.execute(INSERT, (user_id, *_values(expense), None))

    def edit_expense(self, user_id: int, expense_id: int, expense: Expense) -> bool:
        with self.connect(write=True) as connection:
            self._lock_user(connection, user_id)
            row = connection.execute(
                """SELECT spent_on, description, paise, category, kind, reviewed, predicted_category,
                          prediction_source, confidence, model_version, predicted_at
                   FROM expenses WHERE user_id=? AND id=?""", (user_id, expense_id),
            ).fetchone()
            if row is None:
                return False
            old_identity = (row[0], row[1].casefold(), row[2], row[4])
            if old_identity != (expense.date, expense.description.casefold(), expense.paise, expense.kind):
                self._check_duplicate(connection, user_id, expense, expense_id)
            values = _values(expense)
            same_input = row[1] == expense.description and row[4] == expense.kind
            if same_input and expense.prediction is None:
                keep_review = row[5] if row[3] == expense.category else 0
                values = (*values[:5], values[5] or keep_review, *row[6:])
            connection.execute(
                """UPDATE expenses SET spent_on=?, description=?, paise=?, category=?, kind=?,
                   reviewed=?, predicted_category=?, prediction_source=?, confidence=?, model_version=?,
                   predicted_at=? WHERE user_id=? AND id=?""", (*values, user_id, expense_id),
            )
            return True

    def delete_expense(self, user_id: int, expense_id: int) -> bool:
        with self.connect(write=True) as connection:
            self._lock_user(connection, user_id)
            result = connection.execute("DELETE FROM expenses WHERE user_id=? AND id=?", (user_id, expense_id))
            return result.rowcount == 1

    @staticmethod
    def _import_candidates(connection, user_id, batch):
        known = set()
        manual = Counter()
        for key, spent_on, description, paise, kind in connection.execute(
            "SELECT import_key, spent_on, description, paise, kind FROM expenses WHERE user_id=?", (user_id,),
        ):
            if key:
                known.add(key)
            else:
                identity = (spent_on, description.casefold(), paise)
                manual[identity if kind == "Expense" else (*identity, kind)] += 1
        new_rows = []
        for expense, occurrence in batch:
            key = _import_key(expense, occurrence)
            if key not in known and occurrence > manual[normalized_identity(expense)]:
                new_rows.append((expense, key))
                known.add(key)
        return new_rows

    def import_duplicates(self, user_id, batch):
        with self.connect() as connection:
            return len(batch) - len(self._import_candidates(connection, user_id, batch))

    def import_expenses(self, user_id: int, batch: list[tuple[Expense, int]]) -> tuple[int, int]:
        with self.connect(write=True) as connection:
            self._lock_user(connection, user_id)
            new_rows = self._import_candidates(connection, user_id, batch)
            self._check_capacity(connection, user_id, len(new_rows))
            if new_rows:
                connection.executemany(INSERT, [(user_id, *_values(expense), key) for expense, key in new_rows])
        return len(new_rows), len(batch) - len(new_rows)

    def budgets(self, user_id, month):
        with self.connect() as connection:
            return dict(connection.execute(
                "SELECT category, paise FROM budgets WHERE user_id=? AND month=?", (user_id, month),
            ).fetchall())

    def save_budget(self, user_id, month, category, paise):
        if not re.fullmatch(r"(?:20[0-9]{2})-(?:0[1-9]|1[0-2])", month) or category not in CATEGORIES:
            raise ValidationError("Choose a valid budget month and expense category.")
        if type(paise) is not int or not 1 <= paise <= 100_000_000:
            raise ValidationError("Enter a monthly limit between ₹0.01 and ₹10,00,000.")
        with self.connect(write=True) as connection:
            connection.execute(
                """INSERT INTO budgets (user_id, month, category, paise) VALUES (?, ?, ?, ?)
                   ON CONFLICT (user_id, month, category) DO UPDATE SET paise=excluded.paise""",
                (user_id, month, category, paise),
            )

    def delete_budget(self, user_id, month, category):
        with self.connect(write=True) as connection:
            return connection.execute(
                "DELETE FROM budgets WHERE user_id=? AND month=? AND category=?", (user_id, month, category),
            ).rowcount == 1

    def reviewed_labels(self, user_id):
        with self.connect() as connection:
            return connection.execute(
                """SELECT description, category FROM expenses
                   WHERE user_id=? AND kind='Expense' AND reviewed=1 ORDER BY id DESC LIMIT 1000""", (user_id,),
            ).fetchall()

    def model_history(self, user_id):
        with self.connect() as connection:
            return connection.execute(
                """SELECT version, trained_at, active, report FROM category_models
                   WHERE user_id=? AND (active=1 OR version IN (
                       SELECT version FROM category_models WHERE user_id=?
                       ORDER BY trained_at DESC, version DESC LIMIT 12))
                   ORDER BY trained_at DESC, version DESC""", (user_id, user_id),
            ).fetchall()

    def active_model(self, user_id, version=None):
        with self.connect() as connection:
            active = connection.execute(
                "SELECT version FROM category_models WHERE user_id=? AND active=1", (user_id,),
            ).fetchone()
            if not active or active[0] == version:
                return None
            return connection.execute(
                "SELECT version, model FROM category_models WHERE user_id=? AND version=?", (user_id, active[0]),
            ).fetchone()

    def save_model_run(self, user_id, version, trained_at, report, model, expected_latest):
        with self.connect(write=True) as connection:
            self._lock_user(connection, user_id)
            latest = connection.execute(
                """SELECT version FROM category_models WHERE user_id=?
                   ORDER BY trained_at DESC, version DESC LIMIT 1""", (user_id,),
            ).fetchone()
            if (latest[0] if latest else None) != expected_latest:
                return False
            if model:
                connection.execute("UPDATE category_models SET active=0, model=NULL WHERE user_id=? AND active=1",
                                   (user_id,))
            connection.execute("INSERT INTO category_models VALUES (?, ?, ?, ?, ?, ?)",
                               (user_id, version, trained_at, int(bool(model)), json.dumps(report), model))
            connection.execute(
                """DELETE FROM category_models WHERE user_id=? AND active=0 AND version NOT IN
                   (SELECT version FROM category_models WHERE user_id=?
                    ORDER BY trained_at DESC, version DESC LIMIT 12)""", (user_id, user_id),
            )
            return True

    def prediction_log(self, user_id, version):
        with self.connect() as connection:
            return connection.execute(
                """SELECT predicted_category, prediction_source, confidence, reviewed, category
                   FROM expenses WHERE user_id=? AND model_version=?
                   ORDER BY predicted_at DESC, id DESC LIMIT 100""", (user_id, version),
            ).fetchall()


class GuestDatabase(Database):
    """One private in-memory SQLite database per Streamlit session."""
    def __init__(self):
        self.url = None
        self.path = None
        self._anchor = sqlite3.connect(":memory:", check_same_thread=False)
        self._lock = RLock()

    @contextmanager
    def _sqlite(self, write):
        with self._lock:
            connection = self._anchor
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            try:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def close(self):
        with self._lock:
            self._anchor.close()

