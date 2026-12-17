"""Regression coverage for deployment, file, planning, and model workflows."""
import io
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pandas as pd
from openpyxl import Workbook, load_workbook

from fintrack.auth import Account, AuthenticatedSession, login, password_hash, register
from fintrack.categorization import Classifier, STARTER_VERSION, monitor, retrain, starter_model
from fintrack.database import SCHEMA, Database, GuestDatabase
from fintrack.demo import create_demo
from fintrack.files import export_pdf, export_xlsx, preview_import, read_upload, suggested_mapping
from fintrack.planning import budget_rows, forecast_report, ledger_frame, scenario_baseline, simulate, totals
from fintrack.transactions import Expense, ValidationError, export_csv, parse_csv, validate_expense

PASSWORD = "Fictional test password 467"
DATE = "2025-01-01"


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sandbox.sqlite3"

    def test_additive_migration_preserves_login_and_import_keys(self):
        salt = b"example_salt_123"
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executescript(SCHEMA.split("CREATE TABLE IF NOT EXISTS schema_migrations")[0])
            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?)",
                         (7, "legacy@example.com", salt, password_hash(PASSWORD, salt)))
        batch = parse_csv(b"date,description,amount\n2025-01-01,Metro ticket,36.50\n")
        db = Database(self.path)
        db.initialize()
        self.assertEqual(db.import_expenses(7, batch), (1, 0))
        db.initialize()
        self.assertEqual(login(db, "legacy@example.com", PASSWORD).id, 7)
        self.assertEqual(db.import_expenses(7, batch), (0, 1))
        self.assertEqual(db.transactions(7)[0]["kind"], "Expense")
        self.assertEqual(db.transactions(7)[0]["paise"], 3650)

    def test_existing_rows_receive_additive_defaults(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executescript(SCHEMA.split("CREATE TABLE IF NOT EXISTS schema_migrations")[0])
            conn.execute("INSERT INTO users VALUES (1, 'legacy', X'00', X'00')")
            conn.execute("INSERT INTO expenses VALUES (9, 1, '2025-01-01', 'Existing', 123, 'Other', 'old-key')")
        db = Database(self.path)
        db.initialize()
        row = db.transactions(1)[0]
        self.assertEqual((row["id"], row["kind"], row["reviewed"], row["model_version"]), (9, "Expense", 0, None))
        with db.connect() as conn:
            self.assertEqual(conn.execute("SELECT import_key FROM expenses WHERE id=9").fetchone()[0], "old-key")

    def test_budget_and_transaction_ownership_and_duplicate_concurrency(self):
        db = Database(self.path)
        db.initialize()
        with db.connect(write=True) as conn:
            conn.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", [(1, "first", b"", b""), (2, "second", b"", b"")])
        expense = validate_expense(DATE, "Metro ticket", "36.75")
        def add(_):
            try:
                db.add_transaction(1, expense)
                return True
            except ValidationError:
                return False
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sum(pool.map(add, range(4))), 1)
        db.add_transaction(1, validate_expense(DATE, "Design contract", "5000.00", "Freelance", "Income"))
        self.assertEqual(db.import_expenses(1, [(expense, 1)]), (0, 1))
        row = db.transactions(1)[0]
        self.assertFalse(db.edit_expense(2, row["id"], expense))
        self.assertFalse(db.delete_expense(2, row["id"]))
        db.save_budget(1, "2025-01", "Transport", 10000)
        self.assertFalse(db.delete_budget(2, "2025-01", "Transport"))
        self.assertEqual(db.budgets(2, "2025-01"), {})
        frame = ledger_frame([tuple(item) for item in db.transactions(1)])
        self.assertEqual(totals(frame), (500_000, 3_675, 496_325))
        self.assertEqual(budget_rows(frame, pd.Period("2025-01"), db.budgets(1, "2025-01")),
                         [("Transport", 10_000, 3_675, 0)])


class FilesAndPlanningTests(unittest.TestCase):
    @staticmethod
    def workbook(rows):
        output = io.BytesIO()
        workbook = Workbook()
        for row in rows:
            workbook.active.append(row)
        workbook.save(output)
        return output.getvalue()

    def test_excel_mapping_preview_and_exports(self):
        data = self.workbook([["Narration", "INR", "Date", "Type"], ["Metro ticket", 15.1, DATE, "Expense"],
                              ["Salary", 4000.0, DATE, "Income"]])
        headers, rows = read_upload("statement.xlsx", data)
        batch, errors = preview_import(headers, rows, suggested_mapping(headers), starter_model()[0])
        self.assertFalse(errors)
        self.assertEqual([(row.kind, row.paise) for row, _ in batch], [("Expense", 1510), ("Income", 400000)])
        self.assertIsNotNone(batch[0][0].prediction)
        frame = ledger_frame([(1, DATE, "=1+1", 1234, "Other", "Expense", 0, None, None, None, None)])
        records = frame.to_dict("records")
        workbook = load_workbook(io.BytesIO(export_xlsx(records)))
        self.assertEqual(workbook.active["B2"].value, "'=1+1")
        self.assertEqual(workbook.active["B2"].data_type, "s")
        workbook.close()
        self.assertIn(b"'=1+1", export_csv(records))
        self.assertTrue(export_pdf(frame).startswith(b"%PDF-"))

    def test_upload_limits_and_invalid_rows(self):
        bad = self.workbook([["date", "description", "amount"], [DATE, "Coffee", "=2+3"]])
        for name, content in (("bad.xlsx", bad), ("bad.xlsx", b"not a zip"), ("bad.csv", b"x" * (2**21 + 1)),
                              ("bad.xls", b"x"), ("../bad.csv", b"x"), ("bad.csv", b"date,date,amount\n")):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                read_upload(name, content)
        headers, rows = read_upload("sample.csv", f"date,description,amount\n{DATE},Coffee,NaN\n".encode())
        batch, errors = preview_import(headers, rows, suggested_mapping(headers), None)
        self.assertFalse(batch)
        self.assertEqual(errors[0][0], 2)

    def test_scenario_rounding_and_forecast_backtest(self):
        months = pd.period_range("2025-01", periods=12, freq="M")
        frame = ledger_frame([(n, str(month) + "-01", "Food", 12345 + n * 100, "Food", "Expense",
                               0, None, None, None, None) for n, month in enumerate(months)])
        count, income, categories = scenario_baseline(frame, months[-1], 3)
        self.assertEqual((count, income, categories), (3, 0, {"Food": 13245}))
        scenario = simulate(80_001, {"Food": 1_005, "Bills": 10_000}, 50_000, 3, -10, {"Food": 50}, 500)
        self.assertEqual((scenario.income, scenario.expenses, scenario.balance), (72_001, 11_003, 232_994))
        _, prediction, comparison, metrics = forecast_report(frame, months[-1])
        self.assertEqual(prediction.month, months[-1] + 1)
        self.assertEqual(metrics["Linear regression"], (0.0, 0.0))
        self.assertEqual(metrics["Last completed month"], (200.0, 200.0))
        self.assertTrue((comparison["Month"] < months[-1].start_time).all())

    def test_report_session_lease_expires_and_revokes(self):
        session = AuthenticatedSession(Account(1, "test@example.com"), 0, 10)
        self.assertTrue(session.permits_access(100))
        self.assertFalse(session.permits_access(1810))
        session.revoked = True
        self.assertFalse(session.permits_access(100))


class CategorizationTests(unittest.TestCase):
    def test_starter_fallback_and_monitor_thresholds(self):
        classifier, evaluation = starter_model()
        self.assertEqual(evaluation["count"], 14)
        unknown = classifier("xyzzy 439832")
        self.assertEqual((unknown.category, unknown.source, unknown.confidence), ("Other", "Unclassified", None))
        data = [("Food", "ML", .8, 1, "Food")] * 50 + [("Bills", "Rule", None, 0, "Bills")] * 50
        self.assertIsNone(monitor(data[:99])["shift"])
        result = monitor(data)
        self.assertEqual((result["coverage"], result["agreement"], result["shift"]), (.5, 1, 1))

    def test_personal_model_review_activation_cooldown_and_isolation(self):
        db, other = GuestDatabase(), GuestDatabase()
        self.addCleanup(db.close)
        self.addCleanup(other.close)
        for database in (db, other):
            database.initialize()
            with database.connect(write=True) as conn:
                conn.execute("INSERT INTO users VALUES (1, 'guest', X'00', X'00')")
        with self.assertRaises(ValidationError):
            retrain(other, 1, now=1000)
        starter = starter_model()[0]
        for index in range(60):
            category = "Food" if index % 2 == 0 else "Bills"
            desc = f"{'cafe lunch' if category == 'Food' else 'apartment rent'} item {100 + index}"
            expense = validate_expense(DATE, desc, "100", predictor=starter)
            db.add_transaction(1, expense)
            item = db.transactions(1)[0]
            db.edit_expense(1, item["id"], validate_expense(DATE, desc, "100", category, reviewed=True))
        self.assertTrue(retrain(db, 1, now=1000))
        model = Classifier.restore(*db.active_model(1))
        self.assertEqual(model("cafe lunch item 990").category, "Food")
        self.assertEqual(model("apartment rent item 990").category, "Bills")
        self.assertEqual(len(db.prediction_log(1, STARTER_VERSION)), 60)
        self.assertIsNone(other.active_model(1))
        with self.assertRaisesRegex(ValidationError, "24 hours"):
            retrain(db, 1, now=1001)
        with self.assertRaisesRegex(ValidationError, "10 new"):
            retrain(db, 1, now=1000 + 86400)
        self.assertEqual(len(db.model_history(1)), 1)

    def test_demo_isolation_and_reset(self):
        first, second = create_demo(), create_demo()
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        rows = first.transactions(1)
        self.assertGreater(len(rows), 250)
        self.assertTrue(first.delete_expense(1, rows[0]["id"]))
        self.assertEqual(len(second.transactions(1)), len(rows))
        self.assertGreater(len(second.budgets(1, str(pd.Timestamp.now().to_period("M")))), 0)


@unittest.skipUnless(os.getenv("FINTRACK_TEST_POSTGRES_URL"), "PostgreSQL test URL unavailable")
class PostgresIntegration(unittest.TestCase):
    def test_postgres_login_isolation_and_persistence(self):
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo

        url = os.environ["FINTRACK_TEST_POSTGRES_URL"]
        schema = "ft_test_" + uuid4().hex
        identifier = sql.Identifier(schema)
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
            try:
                db = Database(url=make_conninfo(url, options=f"-csearch_path={schema}"))
                db.initialize()
                first = register(db, "pg-first@example.com", PASSWORD, PASSWORD)
                second = register(db, "pg-second@example.com", PASSWORD, PASSWORD)
                self.assertEqual(login(db, first.email, PASSWORD), first)
                db.add_transaction(first.id, Expense(DATE, "Transit", 342, "Transport"))
                item = db.transactions(first.id)[0]
                self.assertFalse(db.delete_expense(second.id, item["id"]))
                db.save_budget(first.id, "2025-01", "Transport", 1000)
                db.initialize()
                self.assertEqual(db.budgets(first.id, "2025-01"), {"Transport": 1000})
                batch = []
                for index in range(60):
                    category, merchant = ("Food", "cafe lunch") if index % 2 == 0 else ("Bills", "apartment rent")
                    batch.append((Expense(DATE, f"{merchant} item {100 + index}", 1000, category, reviewed=True), 1))
                self.assertEqual(db.import_expenses(first.id, batch), (60, 0))
                self.assertEqual(db.import_expenses(first.id, batch), (0, 60))
                self.assertTrue(retrain(db, first.id, now=1000))
                self.assertEqual(Classifier.restore(*db.active_model(first.id))("cafe lunch").category, "Food")
                self.assertIsNone(db.active_model(second.id))
            finally:
                conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))

